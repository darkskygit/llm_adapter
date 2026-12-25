//! Two hosts on the public step API, built without any bundled transport:
//! one drives each step itself, the other hands the whole turn to
//! `run_tool_loop`.

use std::{
  collections::BTreeMap,
  sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
  },
};

use llm_adapter::{
  backend::{
    BackendConfig, BackendError, BackendHttpClient, BackendRequestLayer, ChatProtocol, HttpRequest, HttpResponse,
    IncrementalStreamParser,
  },
  core::{CoreContent, CoreMessage, CoreRequest, CoreRole, StreamEvent},
  router::{ExecutablePreparedRoute, ExecutableProtocol, ExecutableRequest},
  stream::SseFrameDecoder,
  target::EgressPolicy,
};
use llm_runtime::{
  AccumulatedToolCall, CompiledPlan, CompiledRoute, OpaqueTurn, ReplayKey, RoundOutcome, StepCollector, StepHistory,
  ToolExecutionResult, ToolLoopEvent, ToolResultMessage, dispatch_compiled_round, pair_results, prepare_step,
  run_tool_loop,
};
use serde_json::{Value, json};

const MODEL: &str = "claude-sonnet-4-5";

fn key(provider: &str) -> ReplayKey {
  ReplayKey {
    provider: provider.to_string(),
    protocol: ChatProtocol::AnthropicMessages,
    model: MODEL.to_string(),
  }
}

fn sse(frames: &[Value]) -> String {
  frames.iter().map(|frame| format!("data: {frame}\n\n")).collect()
}

/// A model turn that thinks, signs, writes text and calls `read` on z then a.
fn tool_turn() -> String {
  sse(&[
    json!({"type":"message_start","message":{"id":"msg_1","model":MODEL,"usage":{"input_tokens":9,"output_tokens":0}}}),
    json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}),
    json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"read both"}}),
    json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"SIG_A_PRIVATE"}}),
    json!({"type":"content_block_stop","index":0}),
    json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}),
    json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Reading."}}),
    json!({"type":"content_block_stop","index":1}),
    json!({"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_z","name":"read","input":{}}}),
    json!({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"z\"}"}}),
    json!({"type":"content_block_stop","index":2}),
    json!({"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"toolu_a","name":"read","input":{}}}),
    json!({"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"a\"}"}}),
    json!({"type":"content_block_stop","index":3}),
    json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":12}}),
    json!({"type":"message_stop"}),
  ])
}

fn answer_turn() -> String {
  sse(&[
    json!({"type":"message_start","message":{"id":"msg_2","model":MODEL,"usage":{"input_tokens":20,"output_tokens":0}}}),
    json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
    json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Both read."}}),
    json!({"type":"content_block_stop","index":0}),
    json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}),
    json!({"type":"message_stop"}),
  ])
}

/// Decodes `raw` in small chunks with the IO-free codec, as an async
/// transport would, into one collector.
fn collect(raw: &str, source: Option<ReplayKey>) -> (Vec<ToolLoopEvent>, RoundOutcome) {
  let mut frames = SseFrameDecoder::default();
  let mut parser = IncrementalStreamParser::new(&ChatProtocol::AnthropicMessages);
  let mut collector = StepCollector::new(source);
  let mut public = Vec::new();
  let mut feed = |events: Vec<StreamEvent>, public: &mut Vec<ToolLoopEvent>| {
    for event in events {
      public.extend(collector.push(event).unwrap());
    }
  };
  for chunk in raw.as_bytes().chunks(11) {
    for frame in frames.push_chunk(std::str::from_utf8(chunk).unwrap()) {
      feed(parser.push_frame(frame).unwrap(), &mut public);
    }
  }
  for frame in frames.finish() {
    feed(parser.push_frame(frame).unwrap(), &mut public);
  }
  feed(parser.finish(), &mut public);
  (public, collector.finish().unwrap())
}

fn result(call_id: &str) -> ToolResultMessage {
  ToolResultMessage {
    call_id: call_id.to_string(),
    output: json!({ "read": call_id }),
    is_error: None,
  }
}

fn user(text: &str) -> CoreMessage {
  CoreMessage {
    role: CoreRole::User,
    content: vec![CoreContent::Text { text: text.to_string() }],
  }
}

fn base_request() -> CoreRequest {
  CoreRequest {
    model: MODEL.to_string(),
    messages: Vec::new(),
    stream: true,
    max_tokens: Some(1024),
    temperature: None,
    tools: Vec::new(),
    tool_choice: None,
    include: None,
    reasoning: None,
    response_schema: None,
    prompt_cache: None,
    parallel_tool_calls: None,
  }
}

fn signatures(messages: &[CoreMessage]) -> Vec<String> {
  messages
    .iter()
    .flat_map(|message| &message.content)
    .filter_map(|content| match content {
      CoreContent::Reasoning {
        signature: Some(signature),
        ..
      } => Some(signature.clone()),
      _ => None,
    })
    .collect()
}

fn call_order(messages: &[CoreMessage]) -> Vec<String> {
  messages
    .iter()
    .flat_map(|message| &message.content)
    .filter_map(|content| match content {
      CoreContent::ToolCall { call_id, .. } => Some(format!("call {call_id}")),
      CoreContent::ToolResult { call_id, .. } => Some(format!("result {call_id}")),
      _ => None,
    })
    .collect()
}

#[test]
fn manual_host_drives_each_step() {
  let (public, outcome) = collect(&tool_turn(), Some(key("acme")));
  // Public events never carry the private signature.
  assert!(!serde_json::to_string(&public).unwrap().contains("SIG_A_PRIVATE"));
  assert_eq!(
    outcome.calls().iter().map(|call| call.id.as_str()).collect::<Vec<_>>(),
    ["toolu_z", "toolu_a"]
  );

  // The host commits results in its own order, possibly after an approval
  // pause, then rebuilds the step from its records.
  let committed = [result("toolu_a"), result("toolu_z")];
  assert_eq!(pair_results(outcome.calls(), &committed).unwrap().len(), 2);
  let mut history = StepHistory::from_public(vec![user("read z and a")]);
  history
    .append_trusted_step(key("acme"), outcome.assistant().clone(), &committed)
    .unwrap();

  let same = prepare_step(&base_request(), &history, Some(&key("acme"))).unwrap();
  assert_eq!(signatures(&same.messages), ["SIG_A_PRIVATE"]);
  assert_eq!(
    call_order(&same.messages),
    ["call toolu_z", "call toolu_a", "result toolu_z", "result toolu_a"]
  );
  let other = prepare_step(&base_request(), &history, Some(&key("acme-other"))).unwrap();
  assert!(signatures(&other.messages).is_empty());
  assert_eq!(call_order(&other.messages), call_order(&same.messages));
}

/// Streams scripted Anthropic turns and records the request bodies.
struct ScriptedClient {
  turns: Mutex<Vec<String>>,
  bodies: Mutex<Vec<String>>,
}

impl BackendHttpClient for ScriptedClient {
  fn post_json(&self, _request: HttpRequest) -> Result<HttpResponse, BackendError> {
    unreachable!("steps always stream")
  }

  fn post_sse(
    &self,
    request: HttpRequest,
    on_chunk: &mut dyn FnMut(&str) -> Result<(), BackendError>,
  ) -> Result<(), BackendError> {
    self
      .bodies
      .lock()
      .unwrap()
      .push(request.body.as_json().map(ToString::to_string).unwrap_or_default());
    let turn = self.turns.lock().unwrap().remove(0);
    on_chunk(&turn)
  }
}

fn plan(provider: &str) -> CompiledPlan {
  let route = ExecutablePreparedRoute::new(
    ExecutableProtocol::Chat(ChatProtocol::AnthropicMessages),
    MODEL.to_string(),
    BackendConfig {
      base_url: "https://anthropic.example/v1".to_string(),
      auth_token: "secret".into(),
      request_layer: Some(BackendRequestLayer::Anthropic),
      headers: BTreeMap::new(),
      no_streaming: false,
      timeout_ms: None,
      egress_policy: EgressPolicy::PublicOnly,
    },
    ExecutableRequest::Chat(base_request()),
  )
  .unwrap();
  CompiledPlan::new(vec![CompiledRoute::with_provider(
    "route-1".to_string(),
    provider.to_string(),
    route,
  )])
  .unwrap()
}

/// One call of the convenience loop, as a host that runs one turn per
/// request would make it.
fn one_call(client: &ScriptedClient, provider: &str, history: &mut StepHistory, executed: &AtomicUsize) -> OpaqueTurn {
  let mut plan = plan(provider);
  run_tool_loop(
    history,
    4,
    |history: &StepHistory| dispatch_compiled_round(client, &mut plan, history, || false, |_| Ok(()), |_| {}),
    |call: &AccumulatedToolCall| {
      executed.fetch_add(1, Ordering::SeqCst);
      Ok(ToolExecutionResult {
        call_id: call.id.clone(),
        name: call.name.clone(),
        arguments: call.args.clone(),
        arguments_text: None,
        arguments_error: None,
        output: json!({ "read": call.id }),
        is_error: None,
      })
    },
    |_: &ToolLoopEvent| Ok(()),
    || llm_runtime::CompiledPlanError::NoCandidates,
  )
  .unwrap()
}

#[test]
fn simple_host_runs_one_call_per_turn_and_restores_its_record() {
  let client = ScriptedClient {
    turns: Mutex::new(vec![tool_turn(), answer_turn(), answer_turn(), answer_turn()]),
    bodies: Mutex::new(Vec::new()),
  };
  let executed = AtomicUsize::new(0);

  // Turn 1.
  let mut history = StepHistory::from_public(vec![user("read z and a")]);
  let record = one_call(&client, "acme", &mut history, &executed).into_bytes();
  assert_eq!(executed.load(Ordering::SeqCst), 2);

  // Turn 2 on the same target: the stored record comes back after the
  // user's earlier message, then the new one.
  let mut next = StepHistory::from_public(vec![user("read z and a")]);
  next.restore_trusted_turn(&record).unwrap();
  next.extend_public(vec![user("thanks")]);
  one_call(&client, "acme", &mut next.clone(), &executed);
  // Turn 2 again, sent to another provider of the same protocol.
  one_call(&client, "acme-other", &mut next, &executed);
  assert_eq!(executed.load(Ordering::SeqCst), 2, "restoring never runs a tool again");

  let bodies = client.bodies.lock().unwrap().clone();
  assert_eq!(bodies.len(), 4);
  assert!(!bodies[0].contains("SIG_A_PRIVATE"));
  assert!(
    bodies[1].contains("SIG_A_PRIVATE"),
    "the loop's second step replays its own signature"
  );
  assert!(
    bodies[2].contains("SIG_A_PRIVATE"),
    "the restored record replays to its own target"
  );
  assert!(
    !bodies[3].contains("SIG_A_PRIVATE"),
    "another provider gets public content only"
  );
  let z = bodies[2].find("toolu_z").unwrap();
  let a = bodies[2].find("toolu_a").unwrap();
  assert!(z < a, "calls keep their order");
}

/// One counterexample for both hosts: a step with text, a signature and two
/// calls in z, a order.
#[test]
fn both_hosts_keep_order_signatures_and_isolation() {
  // Manual host: the first call waits for approval, so the batch is not
  // complete yet and nothing pairs.
  let (_, outcome) = collect(&tool_turn(), Some(key("acme")));
  assert!(pair_results(outcome.calls(), &[result("toolu_z")]).is_err());
  // Resumed: the committed results come back in reverse order.
  let mut manual = StepHistory::from_public(vec![user("read z and a")]);
  manual
    .append_trusted_step(
      key("acme"),
      outcome.assistant().clone(),
      &[result("toolu_a"), result("toolu_z")],
    )
    .unwrap();

  // Simple host: one call of the convenience loop.
  let client = ScriptedClient {
    turns: Mutex::new(vec![tool_turn(), answer_turn(), answer_turn()]),
    bodies: Mutex::new(Vec::new()),
  };
  let executed = Mutex::new(Vec::new());
  let mut executed_at_call_events = Vec::new();
  let mut simple = StepHistory::from_public(vec![user("read z and a")]);
  let mut first_plan = plan("acme");
  let record = run_tool_loop(
    &mut simple,
    4,
    |history: &StepHistory| {
      dispatch_compiled_round(
        &client,
        &mut first_plan,
        history,
        || false,
        |event| {
          if matches!(event, ToolLoopEvent::ToolCall { .. }) {
            executed_at_call_events.push(executed.lock().unwrap().len());
          }
          Ok(())
        },
        |_| {},
      )
    },
    |call: &AccumulatedToolCall| {
      executed.lock().unwrap().push(call.id.clone());
      Ok(ToolExecutionResult {
        call_id: call.id.clone(),
        name: call.name.clone(),
        arguments: call.args.clone(),
        arguments_text: None,
        arguments_error: None,
        output: json!({ "read": call.id }),
        is_error: None,
      })
    },
    |_: &ToolLoopEvent| Ok(()),
    || llm_runtime::CompiledPlanError::NoCandidates,
  )
  .unwrap()
  .into_bytes();
  // No tool runs while its call is still streaming; each runs once, in order.
  assert_eq!(executed_at_call_events, [0, 0]);
  assert_eq!(*executed.lock().unwrap(), ["toolu_z", "toolu_a"]);

  // The simple host stores the record and restores it for the next turn.
  let mut restored = StepHistory::from_public(vec![user("read z and a")]);
  restored.restore_trusted_turn(&record).unwrap();

  for (name, history) in [("manual", &manual), ("simple", &restored)] {
    let to_a = prepare_step(&base_request(), history, Some(&key("acme"))).unwrap();
    assert_eq!(signatures(&to_a.messages), ["SIG_A_PRIVATE"], "{name}");
    assert_eq!(
      call_order(&to_a.messages),
      ["call toolu_z", "call toolu_a", "result toolu_z", "result toolu_a"],
      "{name}"
    );
    let to_b = prepare_step(&base_request(), history, Some(&key("acme-b"))).unwrap();
    assert!(signatures(&to_b.messages).is_empty(), "{name}");
    assert!(
      !serde_json::to_string(&to_b.messages).unwrap().contains("SIG_A_PRIVATE"),
      "{name}"
    );
    assert_eq!(call_order(&to_b.messages), call_order(&to_a.messages), "{name}");
  }

  // Replaying the restored record runs nothing again.
  let mut replay_plan = plan("acme");
  run_tool_loop(
    &mut restored,
    4,
    |history: &StepHistory| dispatch_compiled_round(&client, &mut replay_plan, history, || false, |_| Ok(()), |_| {}),
    |call: &AccumulatedToolCall| {
      executed.lock().unwrap().push(call.id.clone());
      Ok(ToolExecutionResult {
        call_id: call.id.clone(),
        name: call.name.clone(),
        arguments: call.args.clone(),
        arguments_text: None,
        arguments_error: None,
        output: json!({}),
        is_error: None,
      })
    },
    |_: &ToolLoopEvent| Ok(()),
    || llm_runtime::CompiledPlanError::NoCandidates,
  )
  .unwrap();
  assert_eq!(executed.lock().unwrap().len(), 2);
}

#[test]
fn prepared_host_sends_its_candidates_own_projection() {
  use llm_adapter::{
    middleware::{MiddlewareConfig, StreamPipeline},
    router::dispatch_prepared_stream,
  };
  use llm_runtime::{PreparedCandidate, run_prepared_stream_round_with_fallback};

  let (_, outcome) = collect(&tool_turn(), Some(key("acme")));
  let mut history = StepHistory::from_public(vec![user("read z and a")]);
  history
    .append_trusted_step(
      key("acme"),
      outcome.assistant().clone(),
      &[result("toolu_z"), result("toolu_a")],
    )
    .unwrap();

  let client = ScriptedClient {
    turns: Mutex::new(vec![answer_turn(), answer_turn()]),
    bodies: Mutex::new(Vec::new()),
  };
  // Each candidate's key and request come from the same target.
  for provider in ["acme", "acme-other"] {
    let target = key(provider);
    let request = prepare_step(&base_request(), &history, Some(&target)).unwrap();
    let route = ExecutablePreparedRoute::new(
      ExecutableProtocol::Chat(ChatProtocol::AnthropicMessages),
      MODEL.to_string(),
      BackendConfig {
        base_url: "https://anthropic.example/v1".to_string(),
        auth_token: "secret".into(),
        request_layer: Some(BackendRequestLayer::Anthropic),
        headers: BTreeMap::new(),
        no_streaming: false,
        timeout_ms: None,
        egress_policy: EgressPolicy::PublicOnly,
      },
      ExecutableRequest::Chat(request),
    )
    .unwrap();
    let mut candidates = vec![PreparedCandidate {
      source: Some(target),
      pipeline: StreamPipeline::new(Vec::new(), MiddlewareConfig::default()),
    }];
    let outcome = run_prepared_stream_round_with_fallback(
      &mut candidates,
      |on_event| {
        dispatch_prepared_stream(&client, &route, |event| on_event(0, event).map(|_| ()))?;
        Ok(0)
      },
      || false,
      || BackendError::NoBackendAvailable,
      |error| BackendError::Transport {
        message: error.to_string(),
        context: None,
      },
      |_| Ok(()),
      |_, _| {},
    )
    .unwrap();
    assert_eq!(outcome.source(), Some(&key(provider)));
  }
  let bodies = client.bodies.lock().unwrap().clone();
  assert!(bodies[0].contains("SIG_A_PRIVATE"));
  assert!(!bodies[1].contains("SIG_A_PRIVATE"));
}
