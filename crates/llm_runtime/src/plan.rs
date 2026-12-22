use llm_adapter::{
  backend::{BackendError, BackendHttpClient, RequestTransmission},
  core::{CoreMessage, CoreUsage, ImageUsage, StreamEvent},
  router::{ExecutablePreparedRoute, ExecutableResponse, dispatch_prepared_route, dispatch_prepared_stream},
};
use thiserror::Error;

use crate::{RoundOutcome, RoundProcessorError, round::StreamRoundRunner};

pub struct CompiledRoute {
  route_id: String,
  route: ExecutablePreparedRoute,
}

impl CompiledRoute {
  #[must_use]
  pub fn new(route_id: String, route: ExecutablePreparedRoute) -> Self {
    Self { route_id, route }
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

  pub fn replace_chat_messages(&mut self, messages: &[CoreMessage]) -> Result<(), CompiledPlanError> {
    for candidate in &mut self.candidates {
      let llm_adapter::router::ExecutableRequest::Chat(request) = &mut candidate.route.request else {
        return Err(
          BackendError::InvalidRequest {
            field: "request",
            message: "tool loop requires chat routes".to_string(),
          }
          .into(),
        );
      };
      request.messages = messages.to_vec();
      request.stream = true;
    }
    Ok(())
  }
}

pub fn dispatch_compiled_round<Abort, EmitEvent, EmitRoute>(
  client: &dyn BackendHttpClient,
  plan: &mut CompiledPlan,
  messages: &[CoreMessage],
  mut should_abort: Abort,
  mut emit_event: EmitEvent,
  mut emit_route: EmitRoute,
) -> Result<RoundOutcome, CompiledPlanError>
where
  Abort: FnMut() -> bool,
  EmitEvent: FnMut(&crate::ToolLoopEvent) -> Result<(), BackendError>,
  EmitRoute: FnMut(RuntimeRouteEvent),
{
  plan.replace_chat_messages(messages)?;
  let mut last_error = None;
  let mut transmission = RequestTransmission::NotSent;
  for candidate in &plan.candidates {
    if should_abort() {
      return Err(CompiledPlanError::Dispatch {
        source: BackendError::Transport {
          message: "stream aborted".into(),
          context: None,
        },
        transmission,
      });
    }
    let mut runner = StreamRoundRunner::default();
    let mut emitted_content = false;
    let result = dispatch_prepared_stream(client, &candidate.route, |event| {
      if should_abort() {
        return Err(BackendError::Transport {
          message: "stream aborted".to_string(),
          context: None,
        });
      }
      if let StreamEvent::Usage { usage } = &event {
        emit_route(RuntimeRouteEvent::Usage {
          route_id: candidate.route_id.clone(),
          usage: RuntimeUsage::Tokens(usage.clone()),
        });
      }
      runner.process_event_with(
        event,
        |error: RoundProcessorError| BackendError::Transport {
          message: error.to_string(),
          context: None,
        },
        |event| {
          emitted_content = true;
          emit_event(&event)
        },
      )
    });
    match result {
      Ok(()) => {
        emit_route(RuntimeRouteEvent::Selected {
          route_id: candidate.route_id.clone(),
          prior_transmission: transmission,
        });
        return Ok(runner.finish());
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
    let result = dispatch_prepared_stream(client, &candidate.route, |event| {
      emitted_content = true;
      if let StreamEvent::Usage { usage } = &event {
        emit_route(RuntimeRouteEvent::Usage {
          route_id: candidate.route_id.clone(),
          usage: RuntimeUsage::Tokens(usage.clone()),
        });
      }
      emit_event(event)
    });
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
        &[],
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

  #[test]
  fn gemini_tool_loop_should_replay_thought_signatures_across_rounds() {
    use std::sync::Mutex;

    use llm_adapter::core::CoreContent;

    use crate::{ToolExecutionResult, run_tool_loop};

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
      }),
    )
    .unwrap();

    let mut plan = CompiledPlan::new(vec![CompiledRoute::new("gemini".to_string(), gemini_route)]).unwrap();
    let mut messages = vec![CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text {
        text: "Find doc".to_string(),
      }],
    }];

    run_tool_loop(
      &mut messages,
      4,
      |current_messages| dispatch_compiled_round(&client, &mut plan, current_messages, || false, |_| Ok(()), |_| {}),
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

    use crate::{ToolExecutionResult, run_tool_loop};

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
          "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-sonnet-5\"}}\n\n",
          "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
          "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Found 10 pages.\"}}\n\n",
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
      CompiledRoute::new("gemini".to_string(), gemini_route),
      CompiledRoute::new("anthropic".to_string(), anthropic_route),
    ])
    .unwrap();
    let mut messages = vec![CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text {
        text: "How many docs?".to_string(),
      }],
    }];

    run_tool_loop(
      &mut messages,
      4,
      |current_messages| dispatch_compiled_round(&client, &mut plan, current_messages, || false, |_| Ok(()), |_| {}),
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
