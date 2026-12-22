use llm_adapter::{
  backend::{BackendError, BackendHttpClient, RequestTransmission},
  core::{CoreUsage, ImageUsage, StreamEvent, apply_endpoint_reasoning_gating},
  router::{
    ExecutablePreparedRoute, ExecutableProtocol, ExecutableRequest, ExecutableResponse, dispatch_prepared_route,
    dispatch_prepared_stream,
  },
};
use thiserror::Error;

use crate::{
  RoundOutcome, StepError,
  round::StepCollector,
  step::{ReplayError, ReplayKey, StepHistory, prepare_projected},
};

pub struct CompiledRoute {
  route_id: String,
  /// Stable non-secret backend identity from the host, if it gave one.
  provider: Option<String>,
  route: ExecutablePreparedRoute,
}

impl CompiledRoute {
  /// A candidate without a backend identity: it only ever receives public
  /// history.
  #[must_use]
  pub fn new(route_id: String, route: ExecutablePreparedRoute) -> Self {
    Self {
      route_id,
      provider: None,
      route,
    }
  }

  /// A candidate the host identified with a stable, non-secret backend
  /// identity. Private continuation state
  /// produced by this exact provider, protocol and wire model is replayed to
  /// it.
  #[must_use]
  pub fn with_provider(route_id: String, provider: String, route: ExecutablePreparedRoute) -> Self {
    Self {
      route_id,
      provider: Some(provider),
      route,
    }
  }

  /// The target this candidate really sends to.
  pub(crate) fn replay_key(&self) -> Option<ReplayKey> {
    let (ExecutableProtocol::Chat(protocol), ExecutableRequest::Chat(request)) =
      (&self.route.protocol, &self.route.request)
    else {
      return None;
    };
    Some(ReplayKey {
      provider: self.provider.clone()?,
      protocol: *protocol,
      model: request.model.clone(),
    })
  }

  #[must_use]
  pub fn route_id(&self) -> &str {
    &self.route_id
  }
}

pub struct CompiledPlan {
  candidates: Vec<CompiledRoute>,
}

#[derive(Debug, Error)]
pub enum CompiledPlanError {
  #[error("compiled plan requires at least one route")]
  NoCandidates,
  #[error(transparent)]
  Backend(#[from] BackendError),
  #[error("{source}")]
  Dispatch {
    #[source]
    source: BackendError,
    transmission: RequestTransmission,
  },
}

#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeRouteEvent {
  Selected {
    route_id: String,
    prior_transmission: RequestTransmission,
  },
  Failed {
    route_id: String,
    error_kind: String,
    transmission: RequestTransmission,
  },
  Usage {
    route_id: String,
    usage: RuntimeUsage,
  },
}

#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeUsage {
  Tokens(CoreUsage),
  Image(ImageUsage),
}

impl CompiledPlan {
  pub fn new(candidates: Vec<CompiledRoute>) -> Result<Self, CompiledPlanError> {
    if candidates.is_empty() {
      Err(CompiledPlanError::NoCandidates)
    } else {
      Ok(Self { candidates })
    }
  }

  pub fn route_ids(&self) -> impl Iterator<Item = &str> {
    self.candidates.iter().map(|candidate| candidate.route_id.as_str())
  }
}

/// Rewrites the candidate's request messages with the history projected for
/// its real target. Every candidate is projected from the history itself, so
/// an earlier candidate never leaks into a later one.
fn project_route(
  candidate: &mut CompiledRoute,
  history: &StepHistory,
  target: Option<&ReplayKey>,
) -> Result<(), ReplayError> {
  let protocol = match candidate.route.protocol {
    ExecutableProtocol::Chat(protocol) => Some(protocol),
    _ => None,
  };
  if let ExecutableRequest::Chat(request) = &mut candidate.route.request {
    // Check the replay against the request this endpoint really receives:
    // dispatch drops reasoning the endpoint does not take.
    if apply_endpoint_reasoning_gating(&candidate.route.config.base_url, request.reasoning.as_ref()).is_none() {
      request.reasoning = None;
    }
    *request = prepare_projected(request, history, target, protocol)?;
    request.stream = true;
  }
  Ok(())
}

/// Runs one step over the plan's candidates. Each candidate gets its own
/// projection of `history`, built from the original before it is sent: its
/// own private continuation state for the exact target that produced it,
/// public content for everyone else.
pub fn dispatch_compiled_round<Abort, EmitEvent, EmitRoute>(
  client: &dyn BackendHttpClient,
  plan: &mut CompiledPlan,
  history: &StepHistory,
  mut should_abort: Abort,
  mut emit_event: EmitEvent,
  mut emit_route: EmitRoute,
) -> Result<RoundOutcome, CompiledPlanError>
where
  Abort: FnMut() -> bool,
  EmitEvent: FnMut(&crate::ToolLoopEvent) -> Result<(), BackendError>,
  EmitRoute: FnMut(RuntimeRouteEvent),
{
  if plan
    .candidates
    .iter()
    .any(|candidate| !matches!(candidate.route.request, ExecutableRequest::Chat(_)))
  {
    return Err(
      BackendError::InvalidRequest {
        field: "request",
        message: "tool loop requires chat routes".to_string(),
      }
      .into(),
    );
  }
  let mut last_error = None;
  let mut transmission = RequestTransmission::NotSent;
  for candidate in &mut plan.candidates {
    if should_abort() {
      return Err(CompiledPlanError::Dispatch {
        source: BackendError::Transport {
          message: "stream aborted".into(),
          context: None,
        },
        transmission,
      });
    }
    let target = candidate.replay_key();
    match project_route(candidate, history, target.as_ref()) {
      Ok(()) => {}
      Err(error) => {
        // Nothing was sent: the next candidate may still be tried.
        emit_route(RuntimeRouteEvent::Failed {
          route_id: candidate.route_id.clone(),
          error_kind: "replay".to_string(),
          transmission: RequestTransmission::NotSent,
        });
        last_error = Some(BackendError::InvalidRequest {
          field: "messages",
          message: error.to_string(),
        });
        continue;
      }
    }
    let mut collector = StepCollector::new(target.clone());
    let mut emitted_content = false;
    let streamed = dispatch_prepared_stream(client, &candidate.route, |event| {
      if should_abort() {
        return Err(BackendError::Transport {
          message: "stream aborted".to_string(),
          context: None,
        });
      }
      collector.feed(event, round_error, |event| {
        emitted_content = true;
        emit_event(&event)
      })
    });
    // Usage events are cumulative progress: the attempt is billed once, with
    // its last report, however it ends.
    if let Some(usage) = collector.usage() {
      emit_route(RuntimeRouteEvent::Usage {
        route_id: candidate.route_id.clone(),
        usage: RuntimeUsage::Tokens(usage.clone()),
      });
    }
    let result = streamed.and_then(|()| {
      // A cancel that lands after the last event still stops the round: its
      // tool calls must not reach the caller.
      if should_abort() {
        return Err(BackendError::Transport {
          message: "stream aborted".to_string(),
          context: None,
        });
      }
      collector.finish().map_err(round_error)
    });
    match result {
      Ok(outcome) => {
        emit_route(RuntimeRouteEvent::Selected {
          route_id: candidate.route_id.clone(),
          prior_transmission: transmission,
        });
        return Ok(outcome);
      }
      Err(error) => {
        let candidate_transmission = if emitted_content {
          RequestTransmission::PossiblySent
        } else {
          error.transmission()
        };
        if candidate_transmission == RequestTransmission::PossiblySent {
          transmission = RequestTransmission::PossiblySent;
        }
        emit_route(RuntimeRouteEvent::Failed {
          route_id: candidate.route_id.clone(),
          error_kind: error_kind(&error).to_string(),
          transmission: candidate_transmission,
        });
        if emitted_content {
          transmission = RequestTransmission::PossiblySent;
          return Err(CompiledPlanError::Dispatch {
            source: error,
            transmission,
          });
        }
        last_error = Some(error);
      }
    }
  }
  Err(CompiledPlanError::Dispatch {
    source: last_error.unwrap_or(BackendError::NoBackendAvailable),
    transmission,
  })
}

pub fn dispatch_compiled_plan<Emit>(
  client: &dyn BackendHttpClient,
  plan: &CompiledPlan,
  mut emit: Emit,
) -> Result<ExecutableResponse, CompiledPlanError>
where
  Emit: FnMut(RuntimeRouteEvent),
{
  let mut last_error = None;
  let mut transmission = RequestTransmission::NotSent;
  for candidate in &plan.candidates {
    match dispatch_prepared_route(client, &candidate.route) {
      Ok(response) => {
        emit(RuntimeRouteEvent::Selected {
          route_id: candidate.route_id.clone(),
          prior_transmission: transmission,
        });
        if let Some(usage) = response_usage(&response) {
          emit(RuntimeRouteEvent::Usage {
            route_id: candidate.route_id.clone(),
            usage,
          });
        }
        return Ok(response);
      }
      Err(error) => {
        if error.transmission() == RequestTransmission::PossiblySent {
          transmission = RequestTransmission::PossiblySent;
        }
        emit(RuntimeRouteEvent::Failed {
          route_id: candidate.route_id.clone(),
          error_kind: error_kind(&error).to_string(),
          transmission: error.transmission(),
        });
        last_error = Some(error);
      }
    }
  }
  Err(CompiledPlanError::Dispatch {
    source: last_error.unwrap_or(BackendError::NoBackendAvailable),
    transmission,
  })
}

pub fn dispatch_compiled_stream<EmitEvent, EmitRoute>(
  client: &dyn BackendHttpClient,
  plan: &CompiledPlan,
  mut emit_event: EmitEvent,
  mut emit_route: EmitRoute,
) -> Result<(), CompiledPlanError>
where
  EmitEvent: FnMut(StreamEvent) -> Result<(), BackendError>,
  EmitRoute: FnMut(RuntimeRouteEvent),
{
  let mut last_error = None;
  let mut transmission = RequestTransmission::NotSent;
  for candidate in &plan.candidates {
    let mut emitted_content = false;
    let mut reported = None;
    let result = dispatch_prepared_stream(client, &candidate.route, |event| {
      emitted_content = true;
      match &event {
        StreamEvent::Usage { usage } | StreamEvent::Done { usage: Some(usage), .. } if usage.reported => {
          reported = Some(usage.clone())
        }
        _ => {}
      }
      emit_event(event)
    });
    // One settlement per attempt, with its last cumulative report.
    if let Some(usage) = reported {
      emit_route(RuntimeRouteEvent::Usage {
        route_id: candidate.route_id.clone(),
        usage: RuntimeUsage::Tokens(usage),
      });
    }
    match result {
      Ok(()) => {
        emit_route(RuntimeRouteEvent::Selected {
          route_id: candidate.route_id.clone(),
          prior_transmission: transmission,
        });
        return Ok(());
      }
      Err(error) => {
        let candidate_transmission = if emitted_content {
          RequestTransmission::PossiblySent
        } else {
          error.transmission()
        };
        if candidate_transmission == RequestTransmission::PossiblySent {
          transmission = RequestTransmission::PossiblySent;
        }
        emit_route(RuntimeRouteEvent::Failed {
          route_id: candidate.route_id.clone(),
          error_kind: error_kind(&error).to_string(),
          transmission: candidate_transmission,
        });
        if emitted_content {
          transmission = RequestTransmission::PossiblySent;
          return Err(CompiledPlanError::Dispatch {
            source: error,
            transmission,
          });
        }
        last_error = Some(error);
      }
    }
  }
  Err(CompiledPlanError::Dispatch {
    source: last_error.unwrap_or(BackendError::NoBackendAvailable),
    transmission,
  })
}

fn round_error(error: StepError) -> BackendError {
  BackendError::Transport {
    message: error.to_string(),
    context: None,
  }
}

fn response_usage(response: &ExecutableResponse) -> Option<RuntimeUsage> {
  match response {
    ExecutableResponse::Chat(response) if response.usage.reported => Some(RuntimeUsage::Tokens(response.usage.clone())),
    ExecutableResponse::Structured(response) if response.usage.reported => {
      Some(RuntimeUsage::Tokens(response.usage.clone()))
    }
    ExecutableResponse::Image(response) => response.usage.clone().map(RuntimeUsage::Image),
    ExecutableResponse::Chat(_)
    | ExecutableResponse::Structured(_)
    | ExecutableResponse::Embedding(_)
    | ExecutableResponse::Rerank(_) => None,
  }
}

fn error_kind(error: &BackendError) -> &'static str {
  match error {
    BackendError::NoBackendAvailable => "no_backend_available",
    BackendError::InvalidConfig { .. } => "invalid_config",
    BackendError::InvalidRequest { .. } => "invalid_request",
    BackendError::Transport { .. } => "transport",
    BackendError::Timeout { .. } => "timeout",
    BackendError::UpstreamStatus { .. } => "upstream_status",
    BackendError::InvalidResponse { .. } => "invalid_response",
    BackendError::InvalidStructuredOutput { .. } => "invalid_structured_output",
    BackendError::Json(_) => "json",
    BackendError::Stream(_) => "stream",
  }
}

#[cfg(test)]
mod tests {
  use std::collections::BTreeMap;

  use llm_adapter::{
    backend::{BackendConfig, BackendHttpClient, BackendRequestLayer, ChatProtocol, HttpRequest, HttpResponse},
    core::{CoreMessage, CoreRequest, CoreRole},
    router::{ExecutablePreparedRoute, ExecutableProtocol, ExecutableRequest},
    target::EgressPolicy,
  };
  use serde_json::json;

  use super::*;

  struct Client;

  impl BackendHttpClient for Client {
    fn post_json(&self, request: HttpRequest) -> Result<HttpResponse, BackendError> {
      if request.url.contains("dns.example") {
        return Err(BackendError::Transport {
          message: "DNS fixture".into(),
          context: Some(llm_adapter::backend::HttpFailureContext {
            stage: llm_adapter::backend::HttpFailureStage::Resolve,
            kind: llm_adapter::backend::HttpFailureKind::Dns,
            received_bytes: None,
          }),
        });
      }
      if request.url.contains("failed.example") {
        return Err(BackendError::Transport {
          message: "failed".to_string(),
          context: None,
        });
      }
      Ok(HttpResponse {
        status: 200,
        body: if request.url.contains("reported-zero.example") {
          json!({
            "id": "ok",
            "model": "m",
            "choices": [{"message":{"role":"assistant","content":"ok"}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
          })
        } else {
          json!({"id":"ok","model":"m","choices":[{"message":{"role":"assistant","content":"ok"}}]})
        },
      })
    }

    fn post_sse(
      &self,
      request: HttpRequest,
      _on_chunk: &mut dyn FnMut(&str) -> Result<(), BackendError>,
    ) -> Result<(), BackendError> {
      if request.url.contains("failed.example") {
        return Err(BackendError::Transport {
          message: "failed stream".into(),
          context: None,
        });
      }
      Ok(())
    }
  }

  fn route(base_url: &str) -> ExecutablePreparedRoute {
    ExecutablePreparedRoute::new(
      ExecutableProtocol::Chat(ChatProtocol::OpenaiChatCompletions),
      "m".to_string(),
      BackendConfig {
        base_url: base_url.to_string(),
        auth_token: "secret".into(),
        request_layer: Some(BackendRequestLayer::ChatCompletions),
        headers: BTreeMap::new(),
        no_streaming: false,
        timeout_ms: None,
        egress_policy: EgressPolicy::PublicOnly,
      },
      ExecutableRequest::Chat(CoreRequest {
        model: "m".to_string(),
        messages: vec![CoreMessage {
          role: CoreRole::User,
          content: Vec::new(),
        }],
        stream: false,
        max_tokens: None,
        temperature: None,
        tools: Vec::new(),
        tool_choice: None,
        include: None,
        reasoning: None,
        response_schema: None,
        prompt_cache: None,
        parallel_tool_calls: None,
      }),
    )
    .unwrap()
  }

  #[test]
  fn owns_candidate_fallback_and_emits_only_route_ids() {
    let plan = CompiledPlan::new(vec![
      CompiledRoute::new("route-a".to_string(), route("https://failed.example/v1")),
      CompiledRoute::new("route-b".to_string(), route("https://ok.example/v1")),
    ])
    .unwrap();
    let mut events = Vec::new();
    dispatch_compiled_plan(&Client, &plan, |event| events.push(event)).unwrap();
    assert!(matches!(events[0], RuntimeRouteEvent::Failed { ref route_id, .. } if route_id == "route-a"));
    assert!(matches!(events[1], RuntimeRouteEvent::Selected { ref route_id, .. } if route_id == "route-b"));
    assert_eq!(events.len(), 2);

    let plan = CompiledPlan::new(vec![CompiledRoute::new(
      "route-zero".to_string(),
      route("https://reported-zero.example/v1"),
    )])
    .unwrap();
    let mut events = Vec::new();
    dispatch_compiled_plan(&Client, &plan, |event| events.push(event)).unwrap();
    assert!(matches!(events[0], RuntimeRouteEvent::Selected { ref route_id, .. } if route_id == "route-zero"));
    assert!(matches!(
      events[1],
      RuntimeRouteEvent::Usage {
        ref route_id,
        usage: RuntimeUsage::Tokens(CoreUsage { total_tokens: 0, .. })
      } if route_id == "route-zero"
    ));
  }
  #[test]
  fn prior_possible_send_survives_later_dns_failure_and_success() {
    for last in ["dns", "reported-zero"] {
      let plan = CompiledPlan::new(vec![
        CompiledRoute::new("first".into(), route("https://failed.example/v1")),
        CompiledRoute::new("last".into(), route(&format!("https://{last}.example/v1"))),
      ])
      .unwrap();
      let mut events = Vec::new();
      let result = dispatch_compiled_plan(&Client, &plan, |event| events.push(event));
      if last == "dns" {
        assert!(matches!(
          result,
          Err(CompiledPlanError::Dispatch {
            transmission: RequestTransmission::PossiblySent,
            ..
          })
        ));
        assert!(matches!(
          events[1],
          RuntimeRouteEvent::Failed {
            transmission: RequestTransmission::NotSent,
            ..
          }
        ));
      } else {
        result.unwrap();
        assert!(matches!(
          events[1],
          RuntimeRouteEvent::Selected {
            prior_transmission: RequestTransmission::PossiblySent,
            ..
          }
        ));
      }
    }
  }
  #[test]
  fn cancellation_preserves_already_attempted_send_evidence() {
    for abort_at in [1, 2] {
      let mut plan = CompiledPlan::new(vec![
        CompiledRoute::new("first".into(), route("https://failed.example/v1")),
        CompiledRoute::new("next".into(), route("https://ok.example/v1")),
      ])
      .unwrap();
      let mut checks = 0;
      let result = dispatch_compiled_round(
        &Client,
        &mut plan,
        &StepHistory::default(),
        || {
          checks += 1;
          checks == abort_at
        },
        |_| Ok(()),
        |_| {},
      );
      let Err(CompiledPlanError::Dispatch { transmission, .. }) = result else {
        panic!("cancellation expected")
      };
      assert_eq!(
        transmission,
        if abort_at == 1 {
          RequestTransmission::NotSent
        } else {
          RequestTransmission::PossiblySent
        }
      );
    }
  }

  /// Records every request body and fails it before any response.
  #[derive(Default)]
  struct Recorder {
    sent: std::sync::Mutex<Vec<(String, String)>>,
  }

  impl Recorder {
    fn sent(&self) -> Vec<(String, String)> {
      self.sent.lock().unwrap().clone()
    }
  }

  impl BackendHttpClient for Recorder {
    fn post_json(&self, _request: HttpRequest) -> Result<HttpResponse, BackendError> {
      unreachable!("steps always stream")
    }

    fn post_sse(
      &self,
      request: HttpRequest,
      _on_chunk: &mut dyn FnMut(&str) -> Result<(), BackendError>,
    ) -> Result<(), BackendError> {
      let body = request.body.as_json().map(ToString::to_string).unwrap_or_default();
      self.sent.lock().unwrap().push((request.url.clone(), body));
      Err(BackendError::Transport {
        message: "refused".into(),
        context: None,
      })
    }
  }

  fn target_route(
    name: &str,
    protocol: ChatProtocol,
    model: &str,
    reasoning: Option<serde_json::Value>,
  ) -> ExecutablePreparedRoute {
    let layer = match protocol {
      ChatProtocol::AnthropicMessages => BackendRequestLayer::Anthropic,
      ChatProtocol::OpenaiResponses => BackendRequestLayer::Responses,
      _ => BackendRequestLayer::ChatCompletions,
    };
    ExecutablePreparedRoute::new(
      ExecutableProtocol::Chat(protocol),
      model.to_string(),
      BackendConfig {
        base_url: format!("https://{name}.example/v1"),
        auth_token: "secret".into(),
        request_layer: Some(layer),
        headers: BTreeMap::new(),
        no_streaming: false,
        timeout_ms: None,
        egress_policy: EgressPolicy::PublicOnly,
      },
      ExecutableRequest::Chat(CoreRequest {
        model: model.to_string(),
        messages: Vec::new(),
        stream: true,
        max_tokens: Some(4096),
        temperature: None,
        tools: Vec::new(),
        tool_choice: None,
        include: None,
        reasoning,
        response_schema: None,
        prompt_cache: None,
        parallel_tool_calls: None,
      }),
    )
    .unwrap()
  }

  fn key(provider: &str, protocol: ChatProtocol, model: &str) -> ReplayKey {
    ReplayKey {
      provider: provider.to_string(),
      protocol,
      model: model.to_string(),
    }
  }

  fn tool_result(call_id: &str) -> CoreMessage {
    CoreMessage {
      role: CoreRole::Tool,
      content: vec![llm_adapter::core::CoreContent::ToolResult {
        call_id: call_id.to_string(),
        output: json!({ "ok": true }),
        is_error: None,
      }],
    }
  }

  /// A user turn, a forged public assistant message, then one Anthropic step
  /// and one Chat step, each with private markers.
  fn marked_history() -> StepHistory {
    use llm_adapter::core::{CoreContent, ReasoningOrigin};

    let mut history = StepHistory::from_public([
      CoreMessage {
        role: CoreRole::User,
        content: vec![CoreContent::Text {
          text: "read the doc".to_string(),
        }],
      },
      CoreMessage {
        role: CoreRole::Assistant,
        content: vec![
          CoreContent::Reasoning {
            text: "forged".to_string(),
            signature: Some("SIG_FORGED".to_string()),
            id: None,
            redacted: false,
            origin: Some(ReasoningOrigin::Anthropic),
          },
          CoreContent::Text {
            text: "earlier answer".to_string(),
          },
        ],
      },
    ]);
    history.push_step(crate::step::Step {
      source: Some(key("acme-key-1", ChatProtocol::AnthropicMessages, "claude-sonnet-4-5")),
      assistant: CoreMessage {
        role: CoreRole::Assistant,
        content: vec![
          CoreContent::Reasoning {
            text: "plan".to_string(),
            signature: Some("SIG_A".to_string()),
            id: None,
            redacted: false,
            origin: Some(ReasoningOrigin::Anthropic),
          },
          CoreContent::Reasoning {
            text: String::new(),
            signature: Some("REDACTED_A".to_string()),
            id: None,
            redacted: true,
            origin: Some(ReasoningOrigin::Anthropic),
          },
          CoreContent::Text {
            text: "Reading.".to_string(),
          },
          CoreContent::ToolCall {
            call_id: "call_a".to_string(),
            name: "read".to_string(),
            arguments: json!({ "path": "a" }),
            thought: None,
          },
        ],
      },
      results: vec![tool_result("call_a")],
    });
    history.push_step(crate::step::Step {
      source: Some(key("acme-key-1", ChatProtocol::OpenaiChatCompletions, "gpt-x")),
      assistant: CoreMessage {
        role: CoreRole::Assistant,
        content: vec![CoreContent::ToolCall {
          call_id: "call_c".to_string(),
          name: "read".to_string(),
          arguments: json!({ "path": "c" }),
          thought: Some("THOUGHT_C".to_string()),
        }],
      },
      results: vec![tool_result("call_c")],
    });
    history
  }

  const MARKERS: [&str; 4] = ["SIG_A", "REDACTED_A", "THOUGHT_C", "SIG_FORGED"];

  fn markers(body: &str) -> Vec<&'static str> {
    MARKERS.into_iter().filter(|marker| body.contains(marker)).collect()
  }

  #[test]
  fn replay_requires_exact_target() {
    let anthropic = ChatProtocol::AnthropicMessages;
    let chat = ChatProtocol::OpenaiChatCompletions;
    let cases: Vec<(&str, CompiledRoute, Vec<&str>)> = vec![
      (
        "same target",
        CompiledRoute::with_provider(
          "r1".into(),
          "acme-key-1".into(),
          target_route("same", anthropic, "claude-sonnet-4-5", None),
        ),
        vec!["SIG_A", "REDACTED_A"],
      ),
      (
        "same target under a new route id",
        CompiledRoute::with_provider(
          "r9".into(),
          "acme-key-1".into(),
          target_route("renamed", anthropic, "claude-sonnet-4-5", None),
        ),
        vec!["SIG_A", "REDACTED_A"],
      ),
      (
        "other provider",
        CompiledRoute::with_provider(
          "r2".into(),
          "acme-key-2".into(),
          target_route("provider", anthropic, "claude-sonnet-4-5", None),
        ),
        vec![],
      ),
      (
        "same brand, other endpoint",
        CompiledRoute::with_provider(
          "r3".into(),
          "acme-eu".into(),
          target_route("endpoint", anthropic, "claude-sonnet-4-5", None),
        ),
        vec![],
      ),
      (
        "same endpoint, other account",
        CompiledRoute::with_provider(
          "r4".into(),
          "acme-key-1:account-2".into(),
          target_route("account", anthropic, "claude-sonnet-4-5", None),
        ),
        vec![],
      ),
      (
        "other model",
        CompiledRoute::with_provider(
          "r5".into(),
          "acme-key-1".into(),
          target_route("model", anthropic, "claude-opus-4-5", None),
        ),
        vec![],
      ),
      (
        "other protocol, same model name",
        CompiledRoute::with_provider(
          "r6".into(),
          "acme-key-1".into(),
          target_route("protocol", chat, "claude-sonnet-4-5", None),
        ),
        vec![],
      ),
      (
        "unknown provider",
        CompiledRoute::new(
          "r7".into(),
          target_route("unknown", anthropic, "claude-sonnet-4-5", None),
        ),
        vec![],
      ),
      (
        "the Chat step's own target",
        CompiledRoute::with_provider(
          "r8".into(),
          "acme-key-1".into(),
          target_route("chat", chat, "gpt-x", None),
        ),
        vec!["THOUGHT_C"],
      ),
    ];
    let history = marked_history();
    for (name, candidate, expected) in cases {
      let client = Recorder::default();
      let mut plan = CompiledPlan::new(vec![candidate]).unwrap();
      let _ = dispatch_compiled_round(&client, &mut plan, &history, || false, |_| Ok(()), |_| {});
      let sent = client.sent();
      assert_eq!(sent.len(), 1, "{name}");
      assert_eq!(markers(&sent[0].1), expected, "{name}: {}", sent[0].1);
      // Tool call ids stay for pairing on every target.
      assert!(sent[0].1.contains("call_a") && sent[0].1.contains("call_c"), "{name}");
    }
  }

  #[test]
  fn fallback_projects_again_before_send() {
    let anthropic = ChatProtocol::AnthropicMessages;
    let history = marked_history();
    let mut plan = CompiledPlan::new(vec![
      CompiledRoute::with_provider(
        "a".into(),
        "acme-key-1".into(),
        target_route("first", anthropic, "claude-sonnet-4-5", None),
      ),
      CompiledRoute::with_provider(
        "b".into(),
        "other".into(),
        target_route("second", anthropic, "claude-sonnet-4-5", None),
      ),
      CompiledRoute::with_provider(
        "a-again".into(),
        "acme-key-1".into(),
        target_route("third", anthropic, "claude-sonnet-4-5", None),
      ),
      // Thinking on, but the last tool turn came from another target: it can
      // not be rebuilt, so this candidate is never sent.
      CompiledRoute::with_provider(
        "thinking".into(),
        "acme-key-1".into(),
        target_route(
          "thinking",
          anthropic,
          "claude-sonnet-4-5",
          Some(json!({ "budget_tokens": 2048 })),
        ),
      ),
      CompiledRoute::with_provider(
        "last".into(),
        "other".into(),
        target_route("last", anthropic, "claude-sonnet-4-5", None),
      ),
    ])
    .unwrap();
    let client = Recorder::default();
    let mut routes = Vec::new();
    let result = dispatch_compiled_round(
      &client,
      &mut plan,
      &history,
      || false,
      |_| Ok(()),
      |event| routes.push(event),
    );

    let sent = client.sent();
    let hosts: Vec<_> = sent
      .iter()
      .map(|(url, _)| {
        url
          .trim_start_matches("https://")
          .split('.')
          .next()
          .unwrap()
          .to_string()
      })
      .collect();
    assert_eq!(hosts, ["first", "second", "third", "last"]);
    assert_eq!(markers(&sent[0].1), ["SIG_A", "REDACTED_A"]);
    assert!(markers(&sent[1].1).is_empty());
    assert_eq!(
      markers(&sent[2].1),
      ["SIG_A", "REDACTED_A"],
      "the original history is untouched"
    );
    assert!(markers(&sent[3].1).is_empty());
    assert!(routes.iter().any(|event| matches!(
      event,
      RuntimeRouteEvent::Failed { route_id, error_kind, transmission: RequestTransmission::NotSent }
        if route_id == "thinking" && error_kind == "replay"
    )));
    assert!(result.is_err());
  }

  #[test]
  fn thinking_check_follows_the_endpoint_reasoning_gate() {
    let anthropic = ChatProtocol::AnthropicMessages;
    let history = marked_history();
    let default_only = json!({ "effort": "high", "policy": "default_only" });
    for (name, base_url, sent) in [
      // A custom endpoint drops `DefaultOnly` reasoning, so no thinking goes
      // out and the foreign tool turn needs no signed thinking.
      ("custom", "https://proxy.example/v1", true),
      // An official endpoint keeps it: the turn can not be rebuilt.
      ("official", "https://api.anthropic.com", false),
    ] {
      let mut route = target_route(name, anthropic, "claude-sonnet-5", Some(default_only.clone()));
      route.config.base_url = base_url.to_string();
      let mut plan = CompiledPlan::new(vec![CompiledRoute::with_provider(name.into(), "other".into(), route)]).unwrap();
      let client = Recorder::default();
      let mut routes = Vec::new();
      let _ = dispatch_compiled_round(
        &client,
        &mut plan,
        &history,
        || false,
        |_| Ok(()),
        |event| routes.push(event),
      );
      let requests = client.sent();
      if sent {
        assert_eq!(requests.len(), 1, "{name}");
        let body: serde_json::Value = serde_json::from_str(&requests[0].1).unwrap();
        assert!(body.get("thinking").is_none(), "{name}: {body}");
      } else {
        assert!(requests.is_empty(), "{name}");
        assert!(routes.iter().any(|event| matches!(
          event,
          RuntimeRouteEvent::Failed { error_kind, transmission: RequestTransmission::NotSent, .. }
            if error_kind == "replay"
        )));
      }
    }
  }

  #[test]
  fn gemini_tool_loop_should_replay_thought_signatures_across_rounds() {
    use std::sync::Mutex;

    use llm_adapter::core::CoreContent;

    use crate::{StepHistory, ToolExecutionResult, run_tool_loop};

    struct GeminiLoopClient {
      requests: Mutex<Vec<serde_json::Value>>,
      streams: Mutex<Vec<String>>,
    }

    impl BackendHttpClient for GeminiLoopClient {
      fn post_json(&self, _request: HttpRequest) -> Result<HttpResponse, BackendError> {
        unreachable!("tool loop uses streaming")
      }

      fn post_sse(
        &self,
        request: HttpRequest,
        on_chunk: &mut dyn FnMut(&str) -> Result<(), BackendError>,
      ) -> Result<(), BackendError> {
        let body = request.body.as_json().cloned().unwrap_or(serde_json::Value::Null);
        self.requests.lock().unwrap().push(body);
        let stream = self.streams.lock().unwrap().remove(0);
        on_chunk(&stream)?;
        Ok(())
      }
    }

    let sse = |payload: serde_json::Value| format!("data: {payload}\n\ndata: [DONE]\n\n");
    let client = GeminiLoopClient {
      requests: Mutex::new(Vec::new()),
      streams: Mutex::new(vec![
        sse(json!({
          "responseId": "gem_1",
          "modelVersion": "gemini-4-neon",
          "candidates": [{
            "content": {
              "role": "model",
              "parts": [{
                "functionCall": { "name": "doc_search", "args": { "query": "first" } },
                "thoughtSignature": "sig_round_1"
              }]
            },
            "finishReason": "STOP"
          }]
        })),
        sse(json!({
          "responseId": "gem_2",
          "modelVersion": "gemini-4-neon",
          "candidates": [{
            "content": {
              "role": "model",
              "parts": [{
                "functionCall": { "name": "doc_read", "args": { "docId": "doc_1" } },
                "thoughtSignature": "sig_round_2"
              }]
            },
            "finishReason": "STOP"
          }]
        })),
        sse(json!({
          "responseId": "gem_3",
          "modelVersion": "gemini-4-neon",
          "candidates": [{
            "content": {
              "role": "model",
              "parts": [{ "text": "Done." }]
            },
            "finishReason": "STOP"
          }]
        })),
      ]),
    };

    let gemini_route = ExecutablePreparedRoute::new(
      ExecutableProtocol::Chat(ChatProtocol::GeminiGenerateContent),
      "gemini-4-neon".to_string(),
      BackendConfig {
        base_url: "https://generativelanguage.googleapis.com/v1beta".to_string(),
        auth_token: "secret".into(),
        request_layer: Some(BackendRequestLayer::GeminiApi),
        headers: BTreeMap::new(),
        no_streaming: false,
        timeout_ms: None,
        egress_policy: EgressPolicy::PublicOnly,
      },
      ExecutableRequest::Chat(CoreRequest {
        model: "gemini-4-neon".to_string(),
        messages: vec![],
        stream: true,
        max_tokens: None,
        temperature: None,
        tools: Vec::new(),
        tool_choice: None,
        include: None,
        reasoning: None,
        response_schema: None,
        prompt_cache: None,
        parallel_tool_calls: None,
      }),
    )
    .unwrap();

    let mut plan = CompiledPlan::new(vec![CompiledRoute::with_provider(
      "gemini".to_string(),
      "gemini-key".to_string(),
      gemini_route,
    )])
    .unwrap();
    let mut history = StepHistory::from_public([CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text {
        text: "Find doc".to_string(),
      }],
    }]);

    run_tool_loop(
      &mut history,
      4,
      |current| dispatch_compiled_round(&client, &mut plan, current, || false, |_| Ok(()), |_| {}),
      |call: &crate::AccumulatedToolCall| {
        Ok(ToolExecutionResult {
          call_id: call.id.clone(),
          name: call.name.clone(),
          arguments: call.args.clone(),
          arguments_text: call.raw_arguments_text.clone(),
          arguments_error: call.argument_parse_error.clone(),
          output: json!({ "ok": true }),
          is_error: Some(false),
        })
      },
      |_: &crate::ToolLoopEvent| Ok(()),
      || {
        CompiledPlanError::Backend(BackendError::Transport {
          message: "max steps".to_string(),
          context: None,
        })
      },
    )
    .unwrap();

    let requests = client.requests.lock().unwrap();
    assert_eq!(requests.len(), 3);
    assert_eq!(
      requests[1]["contents"][1]["parts"][0]["thoughtSignature"],
      "sig_round_1"
    );
    assert_eq!(
      requests[2]["contents"][1]["parts"][0]["thoughtSignature"],
      "sig_round_1"
    );
    assert_eq!(
      requests[2]["contents"][3]["parts"][0]["thoughtSignature"],
      "sig_round_2"
    );
  }

  #[test]
  fn fallback_from_gemini_to_anthropic_should_replay_valid_anthropic_tool_ids() {
    use std::sync::Mutex;

    use llm_adapter::core::CoreContent;

    use crate::{StepHistory, ToolExecutionResult, run_tool_loop};

    struct FallbackLoopClient {
      anthropic_requests: Mutex<Vec<serde_json::Value>>,
      gemini_calls: Mutex<usize>,
    }

    impl BackendHttpClient for FallbackLoopClient {
      fn post_json(&self, _request: HttpRequest) -> Result<HttpResponse, BackendError> {
        unreachable!("tool loop uses streaming")
      }

      fn post_sse(
        &self,
        request: HttpRequest,
        on_chunk: &mut dyn FnMut(&str) -> Result<(), BackendError>,
      ) -> Result<(), BackendError> {
        if request.url.contains("generativelanguage.googleapis.com") {
          let mut count = self.gemini_calls.lock().unwrap();
          *count += 1;
          if *count == 1 {
            let chunk = format!(
              "data: {}\n\ndata: [DONE]\n\n",
              json!({
                "responseId": "gem_1",
                "modelVersion": "gemini-4-neon",
                "candidates": [{
                  "content": {
                    "role": "model",
                    "parts": [{
                      "functionCall": { "id": "legacy.doc:0", "name": "doc_search", "args": { "query": "docs" } },
                      "thoughtSignature": "sig_1"
                    }]
                  },
                  "finishReason": "STOP"
                }]
              })
            );
            on_chunk(&chunk)?;
            return Ok(());
          }
          return Err(BackendError::UpstreamStatus {
            status: 503,
            body: "gemini unavailable".to_string(),
          });
        }

        let body = request.body.as_json().cloned().unwrap_or(serde_json::Value::Null);
        self.anthropic_requests.lock().unwrap().push(body);
        let chunk = concat!(
          "event: message_start\ndata: \
           {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-sonnet-5\"}}\n\n",
          "event: content_block_start\ndata: \
           {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
          "event: content_block_delta\ndata: \
           {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Found 10 \
           pages.\"}}\n\n",
          "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
          "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
          "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        );
        on_chunk(chunk)?;
        Ok(())
      }
    }

    let empty_chat = |model: &str| {
      ExecutableRequest::Chat(CoreRequest {
        model: model.to_string(),
        messages: vec![],
        stream: true,
        max_tokens: None,
        temperature: None,
        tools: Vec::new(),
        tool_choice: None,
        include: None,
        reasoning: None,
        response_schema: None,
        prompt_cache: None,
        parallel_tool_calls: None,
      })
    };

    let gemini_route = ExecutablePreparedRoute::new(
      ExecutableProtocol::Chat(ChatProtocol::GeminiGenerateContent),
      "gemini-4-neon".to_string(),
      BackendConfig {
        base_url: "https://generativelanguage.googleapis.com/v1beta".to_string(),
        auth_token: "secret".into(),
        request_layer: Some(BackendRequestLayer::GeminiApi),
        headers: BTreeMap::new(),
        no_streaming: false,
        timeout_ms: None,
        egress_policy: EgressPolicy::PublicOnly,
      },
      empty_chat("gemini-4-neon"),
    )
    .unwrap();

    let anthropic_route = ExecutablePreparedRoute::new(
      ExecutableProtocol::Chat(ChatProtocol::AnthropicMessages),
      "claude-sonnet-5".to_string(),
      BackendConfig {
        base_url: "https://api.anthropic.com".to_string(),
        auth_token: "secret".into(),
        request_layer: Some(BackendRequestLayer::Anthropic),
        headers: BTreeMap::new(),
        no_streaming: false,
        timeout_ms: None,
        egress_policy: EgressPolicy::PublicOnly,
      },
      empty_chat("claude-sonnet-5"),
    )
    .unwrap();

    let client = FallbackLoopClient {
      anthropic_requests: Mutex::new(Vec::new()),
      gemini_calls: Mutex::new(0),
    };
    let mut plan = CompiledPlan::new(vec![
      CompiledRoute::with_provider("gemini".to_string(), "gemini-key".to_string(), gemini_route),
      CompiledRoute::with_provider("anthropic".to_string(), "anthropic-key".to_string(), anthropic_route),
    ])
    .unwrap();
    let mut history = StepHistory::from_public([CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text {
        text: "How many docs?".to_string(),
      }],
    }]);

    run_tool_loop(
      &mut history,
      4,
      |current| dispatch_compiled_round(&client, &mut plan, current, || false, |_| Ok(()), |_| {}),
      |call: &crate::AccumulatedToolCall| {
        Ok(ToolExecutionResult {
          call_id: call.id.clone(),
          name: call.name.clone(),
          arguments: call.args.clone(),
          arguments_text: call.raw_arguments_text.clone(),
          arguments_error: call.argument_parse_error.clone(),
          output: json!({ "pages": 10 }),
          is_error: Some(false),
        })
      },
      |_: &crate::ToolLoopEvent| Ok(()),
      || {
        CompiledPlanError::Backend(BackendError::Transport {
          message: "max steps".to_string(),
          context: None,
        })
      },
    )
    .unwrap();

    let requests = client.anthropic_requests.lock().unwrap();
    assert_eq!(requests.len(), 1);
    let tool_use_id = requests[0]["messages"][1]["content"][0]["id"].as_str().unwrap();
    let tool_result_id = requests[0]["messages"][2]["content"][0]["tool_use_id"]
      .as_str()
      .unwrap();
    assert!(
      !tool_use_id.is_empty()
        && tool_use_id
          .bytes()
          .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'),
      "invalid Anthropic tool_use.id `{tool_use_id}`"
    );
    assert_eq!(tool_use_id, tool_result_id);
  }
}
