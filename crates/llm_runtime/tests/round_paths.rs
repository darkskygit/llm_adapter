//! Feeds the same recorded streams through the prepared and the compiled round
//! dispatchers, alone and inside `run_tool_loop`, and checks that both paths
//! behave the same.

use std::{
  cell::{Cell, RefCell},
  collections::{BTreeMap, VecDeque},
  sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
  },
};

use llm_adapter::{
  backend::{
    BackendConfig, BackendError, BackendHttpClient, BackendRequestLayer, ChatProtocol, HttpRequest, HttpResponse,
    RequestTransmission,
  },
  core::{CoreContent, CoreMessage, CoreRequest, CoreRole, CoreUsage, StreamEvent},
  middleware::{MiddlewareConfig, StreamPipeline},
  router::{ExecutablePreparedRoute, ExecutableProtocol, ExecutableRequest, dispatch_prepared_stream},
  target::EgressPolicy,
};
use llm_runtime::{
  AccumulatedToolCall, CompiledPlan, CompiledPlanError, CompiledRoute, PreparedCandidate, RoundOutcome,
  RuntimeRouteEvent, RuntimeUsage, StepCollector, StepHistory, ToolExecutionResult, ToolLoopEvent,
  dispatch_compiled_round, prepare_step, run_prepared_stream_round_with_fallback, run_tool_loop,
};
use serde_json::json;

const TOOL_ROUND: &str = concat!(
  "data: {\"id\":\"chat_1\",\"model\":\"m\",\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"Reading \
   both.\"}}]}\n\n",
  "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"doc_read\",\
   \"arguments\":\"{\\\"doc_id\\\":\"}}]}}]}\n\n",
  "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"a1\\\"}\"}}]}}]}\n\n",
  "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_2\",\"function\":{\"name\":\"doc_read\",\
   \"arguments\":\"{\\\"doc_id\\\":\\\"b2\\\"}\"}}]}}]}\n\n",
  "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":12,\"\
   completion_tokens\":7,\"total_tokens\":19}}\n\n",
  "data: [DONE]\n\n",
);

const TEXT_ROUND: &str = concat!(
  "data: {\"id\":\"chat_2\",\"model\":\"m\",\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"Done \
   reading.\"}}]}\n\n",
  "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
  "data: [DONE]\n\n",
);

const HALF_TOOL_THEN_ERROR: &str = concat!(
  "data: {\"id\":\"chat_3\",\"model\":\"m\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"\
   function\":{\"name\":\"doc_read\",\"arguments\":\"{\\\"doc_\"}}]}}]}\n\n",
  "data: {\"error\":{\"message\":\"overloaded\",\"type\":\"server_error\"}}\n\n",
);

/// Cut off inside call_1's arguments: the transport ends cleanly but the
/// protocol never reached its terminal event.
const TRUNCATED_TOOL_ROUND: &str = concat!(
  "data: {\"id\":\"chat_4\",\"model\":\"m\",\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"Reading.\"\
   }}]}\n\n",
  "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"doc_read\",\
   \"arguments\":\"{\\\"doc_\"}}]}}]}\n\n",
);

/// One scripted reply to a streaming request.
struct Reply {
  sse: &'static str,
  /// Raise the abort flag once this many SSE frames have been delivered.
  abort_after_frames: Option<usize>,
  /// Fail the transport once every frame has been delivered.
  fail_at_end: bool,
}

impl Reply {
  fn ok(sse: &'static str) -> Self {
    Self {
      sse,
      abort_after_frames: None,
      fail_at_end: false,
    }
  }
}

struct ScriptedClient {
  replies: Mutex<VecDeque<Reply>>,
  requested: Mutex<Vec<String>>,
  abort: AtomicBool,
}

impl ScriptedClient {
  fn new(replies: impl IntoIterator<Item = Reply>) -> Self {
    Self {
      replies: Mutex::new(replies.into_iter().collect()),
      requested: Mutex::new(Vec::new()),
      abort: AtomicBool::new(false),
    }
  }

  fn aborted(&self) -> bool {
    self.abort.load(Ordering::SeqCst)
  }

  fn requested(&self) -> Vec<String> {
    self.requested.lock().unwrap().clone()
  }
}

impl BackendHttpClient for ScriptedClient {
  fn post_json(&self, _request: HttpRequest) -> Result<HttpResponse, BackendError> {
    unreachable!("round dispatch always streams")
  }

  fn post_sse(
    &self,
    request: HttpRequest,
    on_chunk: &mut dyn FnMut(&str) -> Result<(), BackendError>,
  ) -> Result<(), BackendError> {
    self.requested.lock().unwrap().push(request.url.clone());
    let reply = self
      .replies
      .lock()
      .unwrap()
      .pop_front()
      .expect("unexpected streaming request");
    for (index, frame) in reply.sse.split_inclusive("\n\n").enumerate() {
      on_chunk(frame)?;
      if reply.abort_after_frames == Some(index + 1) {
        self.abort.store(true, Ordering::SeqCst);
      }
    }
    if reply.fail_at_end {
      return Err(BackendError::Transport {
        message: "connection reset".to_string(),
        context: None,
      });
    }
    Ok(())
  }
}

thread_local! {
  /// The protocol every route of this test thread speaks.
  static PROTOCOL: Cell<(ChatProtocol, BackendRequestLayer)> =
    const { Cell::new((ChatProtocol::OpenaiChatCompletions, BackendRequestLayer::ChatCompletions)) };
}

/// Runs `run` with every route speaking `protocol` over `layer`.
fn on_protocol<T>(protocol: ChatProtocol, layer: BackendRequestLayer, run: impl FnOnce() -> T) -> T {
  let previous = PROTOCOL.replace((protocol, layer));
  let result = run();
  PROTOCOL.set(previous);
  result
}

fn route(base_url: &str) -> ExecutablePreparedRoute {
  let (protocol, layer) = PROTOCOL.get();
  ExecutablePreparedRoute::new(
    ExecutableProtocol::Chat(protocol),
    "m".to_string(),
    BackendConfig {
      base_url: base_url.to_string(),
      auth_token: "secret".into(),
      request_layer: Some(layer),
      headers: BTreeMap::new(),
      no_streaming: false,
      timeout_ms: None,
      egress_policy: EgressPolicy::PublicOnly,
    },
    ExecutableRequest::Chat(CoreRequest {
      model: "m".to_string(),
      messages: Vec::new(),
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
  .unwrap()
}

#[derive(Clone, Copy, Debug)]
enum Path {
  Prepared,
  Compiled,
}

const PATHS: [Path; 2] = [Path::Prepared, Path::Compiled];

/// Dispatches one round through `path`, the way a host would wire it.
fn dispatch(
  path: Path,
  client: &ScriptedClient,
  routes: &[&str],
  history: &StepHistory,
  emit: &mut dyn FnMut(&ToolLoopEvent) -> Result<(), BackendError>,
) -> Result<RoundOutcome, BackendError> {
  dispatch_billed(path, client, routes, history, emit, &mut Vec::new())
}

/// One billing record per settled attempt: the route and its usage.
type Ledger = Vec<(String, CoreUsage)>;

/// [`dispatch`], recording what a usage consumer would insert.
fn dispatch_billed(
  path: Path,
  client: &ScriptedClient,
  routes: &[&str],
  history: &StepHistory,
  emit: &mut dyn FnMut(&ToolLoopEvent) -> Result<(), BackendError>,
  ledger: &mut Ledger,
) -> Result<RoundOutcome, BackendError> {
  match path {
    Path::Prepared => {
      let routes = routes
        .iter()
        .map(|base_url| {
          let mut route = route(base_url);
          // The host builds each candidate's request for its own target.
          if let ExecutableRequest::Chat(request) = &mut route.request {
            *request = prepare_step(request, history, None).unwrap();
          }
          route
        })
        .collect::<Vec<_>>();
      let mut pipelines = routes
        .iter()
        .map(|_| PreparedCandidate {
          source: None,
          pipeline: StreamPipeline::new(Vec::new(), MiddlewareConfig::default()),
        })
        .collect::<Vec<_>>();
      run_prepared_stream_round_with_fallback(
        &mut pipelines,
        |on_event| {
          // The host owns fallback here: move on only while nothing was shown.
          let mut last_error = None;
          for (index, route) in routes.iter().enumerate() {
            // The host checks for a cancel before every send, so a fallback
            // never starts after one.
            if client.aborted() {
              return Err(BackendError::Transport {
                message: "stream aborted".to_string(),
                context: None,
              });
            }
            let mut shown = false;
            match dispatch_prepared_stream(client, route, |event| {
              shown |= on_event(index, event)?;
              Ok(())
            }) {
              Ok(()) => return Ok(index),
              Err(error) if shown => return Err(error),
              Err(error) => last_error = Some(error),
            }
          }
          Err(last_error.unwrap_or(BackendError::NoBackendAvailable))
        },
        || client.aborted(),
        || BackendError::Transport {
          message: "stream aborted".to_string(),
          context: None,
        },
        |error| BackendError::Transport {
          message: error.to_string(),
          context: None,
        },
        |event| emit(event),
        |index, usage| ledger.push((format!("route-{index}"), usage)),
      )
    }
    Path::Compiled => {
      let mut plan = CompiledPlan::new(
        routes
          .iter()
          .enumerate()
          .map(|(index, base_url)| CompiledRoute::new(format!("route-{index}"), route(base_url)))
          .collect(),
      )
      .unwrap();
      dispatch_compiled_round(
        client,
        &mut plan,
        history,
        || client.aborted(),
        emit,
        |event| {
          if let RuntimeRouteEvent::Usage {
            route_id,
            usage: RuntimeUsage::Tokens(usage),
          } = event
          {
            ledger.push((route_id, usage));
          }
        },
      )
      .map_err(|error| match error {
        CompiledPlanError::Dispatch { source, .. } => source,
        other => panic!("unexpected plan error: {other}"),
      })
    }
  }
}

fn user(text: &str) -> CoreMessage {
  CoreMessage {
    role: CoreRole::User,
    content: vec![CoreContent::Text { text: text.to_string() }],
  }
}

fn execute(executed: &mut Vec<String>, call: &AccumulatedToolCall) -> Result<ToolExecutionResult, BackendError> {
  executed.push(call.id.clone());
  Ok(ToolExecutionResult {
    call_id: call.id.clone(),
    name: call.name.clone(),
    arguments: call.args.clone(),
    arguments_text: call.raw_arguments_text.clone(),
    arguments_error: call.argument_parse_error.clone(),
    output: json!({ "markdown": format!("# {}", call.args["doc_id"].as_str().unwrap_or_default()) }),
    is_error: Some(false),
  })
}

struct LoopRun {
  result: Result<(), String>,
  events: Vec<ToolLoopEvent>,
  executed: Vec<String>,
  history: StepHistory,
  requested: Vec<String>,
}

fn run_loop(path: Path, replies: Vec<Reply>, max_steps: usize) -> LoopRun {
  let client = ScriptedClient::new(replies);
  let mut history = StepHistory::from_public(vec![user("read a1 and b2")]);
  let events = RefCell::new(Vec::new());
  let mut executed = Vec::new();

  let result = run_tool_loop(
    &mut history,
    max_steps,
    |history: &StepHistory| {
      dispatch(path, &client, &["https://primary.example/v1"], history, &mut |event| {
        events.borrow_mut().push(event.clone());
        Ok(())
      })
    },
    |call: &AccumulatedToolCall| execute(&mut executed, call),
    |event: &ToolLoopEvent| {
      events.borrow_mut().push(event.clone());
      Ok(())
    },
    || BackendError::Transport {
      message: "max steps reached".to_string(),
      context: None,
    },
  )
  .map(|_turn| ())
  .map_err(|error| error.to_string());

  LoopRun {
    result,
    events: events.into_inner(),
    executed,
    history,
    requested: client.requested(),
  }
}

fn done_count(events: &[ToolLoopEvent]) -> usize {
  events
    .iter()
    .filter(|event| matches!(event, ToolLoopEvent::Done { .. }))
    .count()
}

#[test]
fn both_paths_collect_the_same_round() {
  let runs = PATHS.map(|path| {
    let client = ScriptedClient::new([Reply::ok(TOOL_ROUND)]);
    let mut events = Vec::new();
    let outcome = dispatch(
      path,
      &client,
      &["https://primary.example/v1"],
      &StepHistory::default(),
      &mut |event| {
        events.push(event.clone());
        Ok(())
      },
    )
    .unwrap();
    (events, outcome)
  });

  assert_eq!(runs[0], runs[1]);
  let (events, outcome) = &runs[0];
  assert_eq!(
    outcome
      .calls()
      .iter()
      .map(|call| (call.id.as_str(), call.args.clone()))
      .collect::<Vec<_>>(),
    vec![
      ("call_1", json!({ "doc_id": "a1" })),
      ("call_2", json!({ "doc_id": "b2" }))
    ]
  );
  assert_eq!(outcome.finish_reason(), Some("tool_calls"));
  assert_eq!(outcome.usage().map(|usage| usage.total_tokens), Some(19));
  // The round hands back its terminal event instead of emitting it.
  assert_eq!(done_count(events), 0);
  assert!(matches!(events.first(), Some(ToolLoopEvent::MessageStart { .. })));
}

#[test]
fn both_paths_run_the_same_tool_loop_and_emit_done_once() {
  let runs = PATHS.map(|path| run_loop(path, vec![Reply::ok(TOOL_ROUND), Reply::ok(TEXT_ROUND)], 4));

  for run in &runs {
    assert_eq!(run.result, Ok(()));
    assert_eq!(run.executed, ["call_1", "call_2"]);
    assert_eq!(done_count(&run.events), 1);
    assert!(matches!(
      run.events.last(),
      Some(ToolLoopEvent::Done { finish_reason: Some(reason), .. }) if reason == "stop"
    ));
    // The user message, the tool step and the answer.
    assert_eq!(run.history.len(), 3);
    assert_eq!(run.requested.len(), 2);
  }
  assert_eq!(runs[0].events, runs[1].events);
  assert_eq!(runs[0].history, runs[1].history);
}

#[test]
fn both_paths_stop_at_max_steps_without_executing_tools() {
  for path in PATHS {
    let run = run_loop(path, vec![Reply::ok(TOOL_ROUND)], 1);

    assert_eq!(
      run.result,
      Err("http transport error: max steps reached".to_string()),
      "{path:?}"
    );
    assert!(run.executed.is_empty(), "{path:?}");
    assert_eq!(done_count(&run.events), 0, "{path:?}");
    assert_eq!(run.history.len(), 1, "{path:?}");
  }
}

#[test]
fn both_paths_drop_half_streamed_tool_calls_on_stream_error() {
  for path in PATHS {
    let run = run_loop(path, vec![Reply::ok(HALF_TOOL_THEN_ERROR)], 4);

    assert_eq!(
      run.result,
      Err("http transport error: overloaded".to_string()),
      "{path:?}"
    );
    assert!(run.executed.is_empty(), "{path:?}");
    assert_eq!(done_count(&run.events), 0, "{path:?}");
    assert_eq!(run.history.len(), 1, "{path:?}");
  }
}

#[test]
fn both_paths_fail_a_stream_cut_off_before_its_terminal_event() {
  // The decoder reports the cut as the stream's only terminal event and the
  // round fails without handing out the half streamed call.
  for path in PATHS {
    let run = run_loop(path, vec![Reply::ok(TRUNCATED_TOOL_ROUND)], 4);

    assert_eq!(
      run.result,
      Err("http transport error: stream ended before the terminal event".to_string()),
      "{path:?}"
    );
    assert!(run.executed.is_empty(), "{path:?}");
    assert_eq!(done_count(&run.events), 0, "{path:?}");
    assert_eq!(run.history.len(), 1, "{path:?}");
    assert_eq!(run.requested.len(), 1, "{path:?}");
  }
}

#[test]
fn both_paths_drop_half_streamed_tool_calls_on_cancel() {
  // Abort after every frame of the round, including after the terminal
  // `[DONE]` when only the decoder's end of stream is left.
  for abort_after_frames in 1..=TOOL_ROUND.matches("\n\n").count() {
    for path in PATHS {
      let run = run_loop(
        path,
        vec![Reply {
          sse: TOOL_ROUND,
          abort_after_frames: Some(abort_after_frames),
          fail_at_end: false,
        }],
        4,
      );

      assert_eq!(
        run.result,
        Err("http transport error: stream aborted".to_string()),
        "{path:?} after {abort_after_frames}"
      );
      assert!(run.executed.is_empty(), "{path:?} after {abort_after_frames}");
      assert_eq!(done_count(&run.events), 0, "{path:?} after {abort_after_frames}");
    }
  }
}

#[test]
fn both_paths_never_retry_after_visible_output() {
  for path in PATHS {
    let client = ScriptedClient::new([
      Reply {
        sse: "data: {\"id\":\"chat_1\",\"model\":\"m\",\"choices\":[{\"delta\":{\"content\":\"Partial\"}}]}\n\n",
        abort_after_frames: None,
        fail_at_end: true,
      },
      Reply::ok(TEXT_ROUND),
    ]);
    let mut events = Vec::new();
    let result = dispatch(
      path,
      &client,
      &["https://primary.example/v1", "https://secondary.example/v1"],
      &StepHistory::default(),
      &mut |event| {
        events.push(event.clone());
        Ok(())
      },
    );

    assert!(matches!(result, Err(BackendError::Transport { .. })), "{path:?}");
    assert_eq!(client.requested().len(), 1, "{path:?}");
    assert!(
      events
        .iter()
        .any(|event| matches!(event, ToolLoopEvent::TextDelta { text } if text == "Partial")),
      "{path:?}"
    );
  }
}

#[test]
fn both_paths_fall_back_before_any_visible_output() {
  for path in PATHS {
    let client = ScriptedClient::new([
      Reply {
        sse: "",
        abort_after_frames: None,
        fail_at_end: true,
      },
      Reply::ok(TEXT_ROUND),
    ]);
    let mut events = Vec::new();
    let outcome = dispatch(
      path,
      &client,
      &["https://primary.example/v1", "https://secondary.example/v1"],
      &StepHistory::default(),
      &mut |event| {
        events.push(event.clone());
        Ok(())
      },
    )
    .unwrap();

    assert_eq!(client.requested().len(), 2, "{path:?}");
    assert!(outcome.calls().is_empty(), "{path:?}");
    assert!(
      events
        .iter()
        .any(|event| matches!(event, ToolLoopEvent::TextDelta { text } if text == "Done reading.")),
      "{path:?}"
    );
  }
}

#[test]
fn compiled_round_reports_possible_send_after_visible_output() {
  let client = ScriptedClient::new([Reply {
    sse: "data: {\"id\":\"chat_1\",\"model\":\"m\",\"choices\":[{\"delta\":{\"content\":\"Partial\"}}]}\n\n",
    abort_after_frames: None,
    fail_at_end: true,
  }]);
  let mut plan = CompiledPlan::new(vec![
    CompiledRoute::new("primary".to_string(), route("https://primary.example/v1")),
    CompiledRoute::new("secondary".to_string(), route("https://secondary.example/v1")),
  ])
  .unwrap();

  let result = dispatch_compiled_round(
    &client,
    &mut plan,
    &StepHistory::default(),
    || false,
    |_| Ok(()),
    |_| {},
  );

  assert!(matches!(
    result,
    Err(CompiledPlanError::Dispatch {
      transmission: RequestTransmission::PossiblySent,
      ..
    })
  ));
}

#[test]
fn prepared_round_reports_whether_an_event_was_shown() {
  let mut pipelines = vec![PreparedCandidate {
    source: None,
    pipeline: StreamPipeline::new(Vec::new(), MiddlewareConfig::default()),
  }];
  let mut shown = Vec::new();

  run_prepared_stream_round_with_fallback(
    &mut pipelines,
    |on_event| {
      for event in [
        StreamEvent::ToolCallDelta {
          call_id: "call_1".to_string(),
          name: Some("doc_read".to_string()),
          arguments_delta: "{}".to_string(),
        },
        StreamEvent::Done {
          finish_reason: Some("stop".to_string()),
          usage: None,
        },
        StreamEvent::TextDelta { text: "hi".to_string() },
        StreamEvent::ToolCall {
          call_id: "call_1".to_string(),
          name: "doc_read".to_string(),
          arguments: serde_json::json!({}),
          thought: None,
        },
      ] {
        shown.push(on_event(0, event)?);
      }
      Ok(0)
    },
    || false,
    || "aborted".to_string(),
    |error| error.to_string(),
    |_| Ok(()),
    |_, _| {},
  )
  .unwrap();

  assert_eq!(shown, [false, false, true, true]);
}

/// SSE text for `frames`, kept for the whole test run.
fn sse(frames: &[serde_json::Value]) -> &'static str {
  let text: String = frames.iter().map(|frame| format!("data: {frame}\n\n")).collect();
  Box::leak(format!("{text}data: [DONE]\n\n").into_boxed_str())
}

/// A text round whose last chunk reports 12 tokens.
fn billed_round() -> &'static str {
  sse(&[
    json!({"id":"chat_b","model":"m","choices":[{"delta":{"content":"Hi."}}]}),
    json!({"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}),
  ])
}

fn total(ledger: &Ledger) -> u32 {
  ledger.iter().map(|(_, usage)| usage.total_tokens).sum()
}

#[test]
fn byok_progress_is_not_a_bill() {
  for path in PATHS {
    // The parser reports 12 with the last chunk and again with its terminal
    // event: one attempt still yields one record.
    let client = ScriptedClient::new([Reply::ok(billed_round()), Reply::ok(billed_round())]);
    let mut ledger = Ledger::new();
    let mut progress = 0;
    let outcome = dispatch_billed(
      path,
      &client,
      &["https://primary.example/v1"],
      &StepHistory::default(),
      &mut |event| {
        if matches!(event, ToolLoopEvent::Usage { .. }) {
          progress += 1;
        }
        Ok(())
      },
      &mut ledger,
    )
    .unwrap();
    assert!(progress >= 2, "{path:?}: usage stays visible as progress");
    assert_eq!(ledger.len(), 1, "{path:?} {ledger:?}");
    assert_eq!(total(&ledger), 12, "{path:?}");
    assert_eq!(outcome.usage().map(|usage| usage.total_tokens), Some(12));

    // A second step on the same route is a second record.
    dispatch_billed(
      path,
      &client,
      &["https://primary.example/v1"],
      &StepHistory::default(),
      &mut |_| Ok(()),
      &mut ledger,
    )
    .unwrap();
    assert_eq!(ledger.len(), 2, "{path:?}");
    assert_eq!(total(&ledger), 24, "{path:?}");
  }

  for path in PATHS {
    // An explicit zero is a record; a stream that never reports usage is none.
    let zero = sse(&[
      json!({"id":"chat_z","model":"m","choices":[{"delta":{"content":"Hi."},"finish_reason":"stop"}],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}}),
    ]);
    let client = ScriptedClient::new([Reply::ok(zero), Reply::ok(TEXT_ROUND)]);
    let mut ledger = Ledger::new();
    dispatch_billed(
      path,
      &client,
      &["https://primary.example/v1"],
      &StepHistory::default(),
      &mut |_| Ok(()),
      &mut ledger,
    )
    .unwrap();
    assert_eq!(ledger.len(), 1, "{path:?}");
    assert_eq!(ledger[0].1.total_tokens, 0);
    assert!(ledger[0].1.reported);
    dispatch_billed(
      path,
      &client,
      &["https://primary.example/v1"],
      &StepHistory::default(),
      &mut |_| Ok(()),
      &mut ledger,
    )
    .unwrap();
    assert_eq!(ledger.len(), 1, "{path:?}: no report, no record");
  }
}

#[test]
fn failed_attempt_keeps_own_usage() {
  // Usage arrives, then the connection resets before the terminal event.
  let reported_then_reset: &'static str = {
    let text = format!(
      "data: {}\n\n",
      json!({"id":"chat_f","model":"m","choices":[{"delta":{"content":"Partial"}}],"usage":{"prompt_tokens":7,"completion_tokens":1,"total_tokens":8}})
    );
    Box::leak(text.into_boxed_str())
  };
  for path in PATHS {
    // Usage known, then the transport fails: billed once, no fallback.
    let client = ScriptedClient::new([
      Reply {
        sse: reported_then_reset,
        abort_after_frames: None,
        fail_at_end: true,
      },
      Reply::ok(billed_round()),
    ]);
    let mut ledger = Ledger::new();
    let result = dispatch_billed(
      path,
      &client,
      &["https://primary.example/v1", "https://secondary.example/v1"],
      &StepHistory::default(),
      &mut |_| Ok(()),
      &mut ledger,
    );
    assert!(result.is_err(), "{path:?}");
    assert_eq!(client.requested().len(), 1, "{path:?}");
    assert_eq!(ledger.len(), 1, "{path:?} {ledger:?}");
    assert_eq!((ledger[0].0.as_str(), ledger[0].1.total_tokens), ("route-0", 8));

    // Cancelled after the last frame: the round fails, its usage is billed.
    let client = ScriptedClient::new([Reply {
      sse: billed_round(),
      abort_after_frames: Some(billed_round().matches("\n\n").count()),
      fail_at_end: false,
    }]);
    let mut ledger = Ledger::new();
    let result = dispatch_billed(
      path,
      &client,
      &["https://primary.example/v1"],
      &StepHistory::default(),
      &mut |_| Ok(()),
      &mut ledger,
    );
    assert!(result.is_err(), "{path:?}");
    assert_eq!(total(&ledger), 12, "{path:?} {ledger:?}");
    assert_eq!(ledger.len(), 1, "{path:?}");

    // Rejected before anything was reported, then the next candidate wins:
    // only the winner is billed and only its usage reaches the outcome.
    let client = ScriptedClient::new([
      Reply {
        sse: "",
        abort_after_frames: None,
        fail_at_end: true,
      },
      Reply::ok(billed_round()),
    ]);
    let mut ledger = Ledger::new();
    let outcome = dispatch_billed(
      path,
      &client,
      &["https://primary.example/v1", "https://secondary.example/v1"],
      &StepHistory::default(),
      &mut |_| Ok(()),
      &mut ledger,
    )
    .unwrap();
    assert_eq!(client.requested().len(), 2, "{path:?}");
    assert_eq!(ledger.len(), 1, "{path:?} {ledger:?}");
    assert_eq!((ledger[0].0.as_str(), ledger[0].1.total_tokens), ("route-1", 12));
    assert_eq!(outcome.usage().map(|usage| usage.total_tokens), Some(12));
  }
}

#[test]
fn whole_batch_or_nothing_from_raw_frames() {
  // A call whose final arguments are not an object stops the whole batch:
  // the valid call before it does not run either.
  let wrong_type = sse(&[
    json!({"id":"chat_w","model":"m","choices":[{"message":{"role":"assistant","tool_calls":[
      {"id":"call_ok","type":"function","function":{"name":"doc_read","arguments":"{\"doc_id\":\"a1\"}"}},
      {"id":"call_bad","type":"function","function":{"name":"doc_read","arguments":["a1"]}}
    ]},"finish_reason":"tool_calls"}]}),
  ]);
  for path in PATHS {
    let run = run_loop(path, vec![Reply::ok(wrong_type)], 4);
    assert!(
      run.result.as_ref().is_err_and(|error| error.contains("call_bad")),
      "{path:?} {:?}",
      run.result
    );
    assert!(run.executed.is_empty(), "{path:?}");
    assert_eq!(done_count(&run.events), 0, "{path:?}");
  }

  // A result for the other call: the first tool ran, its wrong result is not
  // published and the second never starts.
  for path in PATHS {
    let client = ScriptedClient::new([Reply::ok(TOOL_ROUND)]);
    let mut history = StepHistory::from_public(vec![user("read a1 and b2")]);
    let mut executed = Vec::new();
    let mut published = Vec::new();
    let result = run_tool_loop(
      &mut history,
      4,
      |history: &StepHistory| dispatch(path, &client, &["https://primary.example/v1"], history, &mut |_| Ok(())),
      |call: &AccumulatedToolCall| {
        executed.push(call.id.clone());
        let other = if call.id == "call_1" { "call_2" } else { "call_1" };
        Ok(ToolExecutionResult {
          call_id: other.to_string(),
          name: call.name.clone(),
          arguments: call.args.clone(),
          arguments_text: None,
          arguments_error: None,
          output: json!({}),
          is_error: None,
        })
      },
      |event: &ToolLoopEvent| {
        published.push(event.clone());
        Ok(())
      },
      || BackendError::NoBackendAvailable,
    );
    assert!(result.is_err(), "{path:?}");
    assert_eq!(executed, ["call_1"], "{path:?}");
    assert!(
      !published
        .iter()
        .any(|event| matches!(event, ToolLoopEvent::ToolResult { .. })),
      "{path:?}"
    );
  }
}

#[test]
fn collector_rejects_what_the_stream_contract_forbids() {
  let call = |id: &str, name: &str| StreamEvent::ToolCall {
    call_id: id.to_string(),
    name: name.to_string(),
    arguments: json!({}),
    thought: None,
  };
  let done = || StreamEvent::Done {
    finish_reason: Some("tool_calls".to_string()),
    usage: None,
  };

  // The same id completing twice is never resolved to one of them.
  let mut collector = StepCollector::new(None);
  collector.push(call("x", "read")).unwrap();
  assert!(collector.push(call("x", "write")).is_err());
  assert!(collector.push(done()).is_err());
  assert!(collector.finish().is_err());

  // A call without an id can not be paired.
  let mut collector = StepCollector::new(None);
  assert!(collector.push(call("", "read")).is_err());
  assert!(collector.finish().is_err());

  // A complete call without the terminal event is not a finished step.
  let mut collector = StepCollector::new(None);
  collector.push(call("x", "read")).unwrap();
  assert!(collector.finish().is_err());
}

#[test]
fn chat_final_array_with_a_repeated_id_or_null_arguments_runs_nothing() {
  let usage = json!({"prompt_tokens":10,"completion_tokens":2,"total_tokens":12});
  let final_frame = |calls: serde_json::Value| json!({"id":"chat_f","model":"m","choices":[{"message":{"role":"assistant","tool_calls":calls},"finish_reason":"tool_calls"}],"usage":usage});
  let repeated = json!([
    {"id":"x","type":"function","function":{"name":"doc_read","arguments":"{}"}},
    {"id":"x","type":"function","function":{"name":"doc_write","arguments":"{}"}}
  ]);
  let cases = [
    ("repeated id", sse(&[final_frame(repeated.clone())])),
    (
      "repeated id, usage in a later chunk",
      sse(&[
        json!({"id":"chat_f","model":"m","choices":[{"message":{"role":"assistant","tool_calls":repeated},"finish_reason":"tool_calls"}]}),
        json!({"id":"chat_f","model":"m","choices":[],"usage":usage}),
      ]),
    ),
    (
      "null arguments after a valid call",
      sse(&[final_frame(json!([
        {"id":"call_ok","type":"function","function":{"name":"doc_read","arguments":"{}"}},
        {"id":"call_null","type":"function","function":{"name":"doc_read","arguments":null}}
      ]))]),
    ),
  ];
  for (name, round) in cases {
    for path in PATHS {
      // A valid answer stands ready: a wrong batch would run and then finish.
      let run = run_loop(path, vec![Reply::ok(round), Reply::ok(TEXT_ROUND)], 4);
      assert!(run.executed.is_empty(), "{name} {path:?}: executed {:?}", run.executed);
      assert!(run.result.is_err(), "{name} {path:?}");
      assert_eq!(done_count(&run.events), 0, "{name} {path:?}");
      assert!(
        !run
          .events
          .iter()
          .any(|event| matches!(event, ToolLoopEvent::ToolResult { .. })),
        "{name} {path:?}"
      );
      assert_eq!(run.requested.len(), 1, "{name} {path:?}");

      // The failed attempt is still billed once with what it reported.
      let client = ScriptedClient::new([Reply::ok(round)]);
      let mut ledger = Ledger::new();
      let result = dispatch_billed(
        path,
        &client,
        &["https://primary.example/v1"],
        &StepHistory::default(),
        &mut |_| Ok(()),
        &mut ledger,
      );
      assert!(result.is_err(), "{name} {path:?}");
      assert_eq!(ledger.len(), 1, "{name} {path:?} {ledger:?}");
      assert_eq!(total(&ledger), 12, "{name} {path:?}");
    }
  }

  // The valid batch is billed the same way.
  let valid = sse(&[final_frame(json!([
    {"id":"call_a","type":"function","function":{"name":"doc_read","arguments":"{}"}}
  ]))]);
  for path in PATHS {
    let client = ScriptedClient::new([Reply::ok(valid)]);
    let mut ledger = Ledger::new();
    let outcome = dispatch_billed(
      path,
      &client,
      &["https://primary.example/v1"],
      &StepHistory::default(),
      &mut |_| Ok(()),
      &mut ledger,
    )
    .unwrap();
    assert_eq!(outcome.calls().len(), 1, "{path:?}");
    assert_eq!((ledger.len(), total(&ledger)), (1, 12), "{path:?}");
  }
}

/// One logical batch per protocol, framed the ways providers frame it: the
/// calls that run, the terminal outcome and the bill agree however the frames
/// split it.
#[test]
fn every_protocol_assembles_one_batch_the_same_however_it_is_framed() {
  const CHAT: (ChatProtocol, BackendRequestLayer) = (
    ChatProtocol::OpenaiChatCompletions,
    BackendRequestLayer::ChatCompletions,
  );
  const RESPONSES: (ChatProtocol, BackendRequestLayer) =
    (ChatProtocol::OpenaiResponses, BackendRequestLayer::Responses);
  const ANTHROPIC: (ChatProtocol, BackendRequestLayer) =
    (ChatProtocol::AnthropicMessages, BackendRequestLayer::Anthropic);
  const GEMINI: (ChatProtocol, BackendRequestLayer) =
    (ChatProtocol::GeminiGenerateContent, BackendRequestLayer::GeminiApi);

  let responses_created = json!({"type":"response.created","response":{"id":"r","model":"m"}});
  let responses_completed = |output: serde_json::Value| json!({"type":"response.completed","response":{"id":"r","model":"m","status":"completed","output":output,"usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}});
  let added = |id: &str, index: u64, call_id: &str| json!({"type":"response.output_item.added","output_index":index,"item":{"type":"function_call","id":id,"call_id":call_id,"name":"doc_read","arguments":""}});
  let arguments_done = |id: &str, index: u64, arguments: serde_json::Value| json!({"type":"response.function_call_arguments.done","output_index":index,"item_id":id,"arguments":arguments});
  let item = |id: Option<&str>, call_id: &str| {
    let mut item =
      json!({"type":"function_call","call_id":call_id,"name":"doc_read","arguments":"{\"doc_id\":\"a1\"}"});
    if let Some(id) = id {
      item["id"] = json!(id);
    }
    item
  };
  let item_done =
    |index: u64, item: serde_json::Value| json!({"type":"response.output_item.done","output_index":index,"item":item});
  let anthropic = |input: serde_json::Value, deltas: &[&str]| {
    let mut frames = vec![
      json!({"type":"message_start","message":{"id":"a","model":"m","usage":{"input_tokens":10,"output_tokens":0}}}),
      json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"x","name":"doc_read","input":input}}),
    ];
    for delta in deltas {
      frames
        .push(json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":delta}}));
    }
    frames.extend([
      json!({"type":"content_block_stop","index":0}),
      json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}),
      json!({"type":"message_stop"}),
    ]);
    frames
  };
  let gemini = |names: [&str; 2]| {
    vec![
      json!({"responseId":"g","candidates":[{"content":{"parts":[{"functionCall":{"id":"x","name":names[0],"args":{"doc_id":"a1"}}}]}}]}),
      json!({"responseId":"g","candidates":[{"content":{"parts":[{"functionCall":{"id":"x","name":names[1],"args":{"doc_id":"a1"}}}]}}]}),
      json!({"responseId":"g","candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2,"totalTokenCount":12}}),
    ]
  };
  let chat_null_text = vec![
    json!({"id":"c","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"x","function":{"name":"doc_read","arguments":"nu"}}]}}]}),
    json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ll"}}]}}]}),
    json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}),
  ];

  // Batches that can not run: nothing runs, the round fails, the attempt is
  // billed once.
  let rejected: Vec<(&str, (ChatProtocol, BackendRequestLayer), Vec<serde_json::Value>)> = vec![
    (
      "responses null arguments, no item done",
      RESPONSES,
      vec![
        responses_created.clone(),
        added("a", 0, "x"),
        arguments_done("a", 0, json!(null)),
        responses_completed(json!([])),
      ],
    ),
    (
      "responses null text arguments",
      RESPONSES,
      vec![
        responses_created.clone(),
        added("a", 0, "x"),
        arguments_done("a", 0, json!("null")),
        responses_completed(json!([])),
      ],
    ),
    (
      "responses two items naming one call id, arguments done only",
      RESPONSES,
      vec![
        responses_created.clone(),
        added("a", 0, "x"),
        added("b", 1, "x"),
        arguments_done("a", 0, json!("{}")),
        arguments_done("b", 1, json!("{}")),
        responses_completed(json!([])),
      ],
    ),
    (
      "responses two items naming one call id, final output only",
      RESPONSES,
      vec![
        responses_created.clone(),
        responses_completed(json!([item(Some("a"), "x"), item(Some("b"), "x")])),
      ],
    ),
    ("anthropic null initial input", ANTHROPIC, anthropic(json!(null), &[])),
    (
      "gemini one id under two names across frames",
      GEMINI,
      gemini(["doc_read", "doc_write"]),
    ),
    ("chat null text across deltas", CHAT, chat_null_text),
  ];
  for (name, (protocol, layer), frames) in rejected {
    let round = sse(&frames);
    for path in PATHS {
      on_protocol(protocol, layer, || {
        let run = run_loop(path, vec![Reply::ok(round)], 4);
        assert!(run.executed.is_empty(), "{name} {path:?}: executed {:?}", run.executed);
        assert!(run.result.is_err(), "{name} {path:?}");
        assert_eq!(done_count(&run.events), 0, "{name} {path:?}");
        assert_eq!(run.requested.len(), 1, "{name} {path:?}");

        let client = ScriptedClient::new([Reply::ok(round)]);
        let mut ledger = Ledger::new();
        let result = dispatch_billed(
          path,
          &client,
          &["https://primary.example/v1"],
          &StepHistory::default(),
          &mut |_| Ok(()),
          &mut ledger,
        );
        assert!(result.is_err(), "{name} {path:?}");
        assert_eq!((ledger.len(), total(&ledger)), (1, 12), "{name} {path:?} {ledger:?}");
      });
    }
  }

  // One valid call framed several ways: it runs once, then the answer ends the
  // turn.
  let text_round = |protocol: ChatProtocol| -> &'static str {
    match protocol {
      ChatProtocol::OpenaiChatCompletions => TEXT_ROUND,
      ChatProtocol::OpenaiResponses => sse(&[
        json!({"type":"response.created","response":{"id":"r2","model":"m"}}),
        json!({"type":"response.output_text.delta","delta":"Done."}),
        json!({"type":"response.completed","response":{"id":"r2","model":"m","status":"completed"}}),
      ]),
      ChatProtocol::AnthropicMessages => sse(&[
        json!({"type":"message_start","message":{"id":"a2","model":"m"}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Done."}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
        json!({"type":"message_stop"}),
      ]),
      ChatProtocol::GeminiGenerateContent => {
        sse(&[json!({"responseId":"g2","candidates":[{"content":{"parts":[{"text":"Done."}]},"finishReason":"STOP"}]})])
      }
    }
  };
  let accepted: Vec<(&str, (ChatProtocol, BackendRequestLayer), Vec<serde_json::Value>)> = vec![
    (
      "responses item done reported again without its id",
      RESPONSES,
      vec![
        responses_created.clone(),
        item_done(0, item(Some("fc0"), "x")),
        item_done(0, item(None, "x")),
        responses_completed(json!([])),
      ],
    ),
    (
      "responses streamed in full",
      RESPONSES,
      vec![
        responses_created.clone(),
        added("a", 0, "x"),
        json!({"type":"response.function_call_arguments.delta","output_index":0,"item_id":"a","delta":"{\"doc_id\":"}),
        json!({"type":"response.function_call_arguments.delta","output_index":0,"item_id":"a","delta":"\"a1\"}"}),
        arguments_done("a", 0, json!("{\"doc_id\":\"a1\"}")),
        item_done(0, item(Some("a"), "x")),
        responses_completed(json!([item(Some("a"), "x")])),
      ],
    ),
    (
      "responses final output only",
      RESPONSES,
      vec![
        responses_created.clone(),
        responses_completed(json!([item(Some("a"), "x")])),
      ],
    ),
    (
      "anthropic complete initial input",
      ANTHROPIC,
      anthropic(json!({"doc_id":"a1"}), &[]),
    ),
    (
      "anthropic placeholder then deltas",
      ANTHROPIC,
      anthropic(json!({}), &["{\"doc_id\":", "\"a1\"}"]),
    ),
    (
      "gemini one call reported twice",
      GEMINI,
      gemini(["doc_read", "doc_read"]),
    ),
  ];
  for (name, (protocol, layer), frames) in accepted {
    let round = sse(&frames);
    for path in PATHS {
      on_protocol(protocol, layer, || {
        let run = run_loop(path, vec![Reply::ok(round), Reply::ok(text_round(protocol))], 4);
        assert_eq!(run.executed, ["x"], "{name} {path:?}: {:?}", run.result);
        assert!(run.result.is_ok(), "{name} {path:?}: {:?}", run.result);
        let calls: Vec<_> = run
          .events
          .iter()
          .filter_map(|event| match event {
            ToolLoopEvent::ToolCall { name, arguments, .. } => Some((name.as_str(), arguments.clone())),
            _ => None,
          })
          .collect();
        assert_eq!(calls, [("doc_read", json!({"doc_id":"a1"}))], "{name} {path:?}");
      });
    }
  }
}

/// Regular batches on every protocol and both paths: no call, two calls, a
/// repeated id and a null second call, plus a Responses item reported again
/// without its id. Valid batches run in order; the others run nothing. Every
/// first round is billed once.
#[test]
fn regular_batches_behave_the_same_on_every_protocol_and_path() {
  const PROTOCOLS: [(ChatProtocol, BackendRequestLayer); 4] = [
    (
      ChatProtocol::OpenaiChatCompletions,
      BackendRequestLayer::ChatCompletions,
    ),
    (ChatProtocol::OpenaiResponses, BackendRequestLayer::Responses),
    (ChatProtocol::AnthropicMessages, BackendRequestLayer::Anthropic),
    (ChatProtocol::GeminiGenerateContent, BackendRequestLayer::GeminiApi),
  ];
  let make = |protocol: usize, ids: &[&str], null_second: bool, reported_again: bool| {
    let arguments = |index: usize| {
      if null_second && index == 1 {
        json!(null)
      } else {
        json!({ "a": index })
      }
    };
    let text = |index: usize| {
      let arguments = arguments(index);
      if arguments.is_null() {
        arguments
      } else {
        json!(arguments.to_string())
      }
    };
    let mut frames = Vec::new();
    match protocol {
      0 => {
        let mut message = json!({"role":"assistant","content":"OK"});
        if !ids.is_empty() {
          message["tool_calls"] = json!(
            ids
              .iter()
              .enumerate()
              .map(|(index, id)| json!({"id":id,"type":"function","function":{"name":"read","arguments":text(index)}}))
              .collect::<Vec<_>>()
          );
        }
        let finish = if ids.is_empty() { "stop" } else { "tool_calls" };
        frames.push(json!({"id":"c","model":"m","choices":[{"message":message,"finish_reason":finish}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}));
      }
      1 => {
        frames.push(json!({"type":"response.created","response":{"id":"r","model":"m"}}));
        if ids.is_empty() {
          frames.push(json!({"type":"response.output_text.delta","delta":"OK"}));
        }
        for (index, id) in ids.iter().enumerate() {
          let mut item = json!({"type":"function_call","id":format!("fc{index}"),"call_id":id,"name":"read","arguments":text(index)});
          frames.push(json!({"type":"response.output_item.done","output_index":index,"item":item}));
          if reported_again {
            item.as_object_mut().unwrap().remove("id");
            frames.push(json!({"type":"response.output_item.done","output_index":index,"item":item}));
          }
        }
        frames.push(json!({"type":"response.completed","response":{"id":"r","model":"m","status":"completed","usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}}));
      }
      2 => {
        frames.push(json!({"type":"message_start","message":{"model":"m","id":"a","usage":{"input_tokens":10,"output_tokens":0}}}));
        if ids.is_empty() {
          frames.push(json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"OK"}}));
        }
        for (index, id) in ids.iter().enumerate() {
          frames.push(json!({"type":"content_block_start","index":index,"content_block":{"type":"tool_use","id":id,"name":"read","input":{}}}));
          frames.push(json!({"type":"content_block_delta","index":index,"delta":{"type":"input_json_delta","partial_json":arguments(index).to_string()}}));
          frames.push(json!({"type":"content_block_stop","index":index}));
        }
        let stop = if ids.is_empty() { "end_turn" } else { "tool_use" };
        frames.push(json!({"type":"message_delta","delta":{"stop_reason":stop},"usage":{"output_tokens":2}}));
        frames.push(json!({"type":"message_stop"}));
      }
      _ => {
        let mut parts = ids
          .iter()
          .enumerate()
          .map(|(index, id)| json!({"functionCall":{"id":id,"name":"read","args":arguments(index)}}))
          .collect::<Vec<_>>();
        if ids.is_empty() {
          parts.push(json!({"text":"OK"}));
        }
        frames.push(json!({"responseId":"g","candidates":[{"content":{"role":"model","parts":parts},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2,"totalTokenCount":12}}));
      }
    }
    sse(&frames)
  };

  let mut cells = 0;
  let mut failed = Vec::new();
  for (protocol, (chat_protocol, layer)) in PROTOCOLS.into_iter().enumerate() {
    for case in ["no call", "two calls", "repeated id", "null second", "reported again"] {
      if case == "reported again" && protocol != 1 {
        continue;
      }
      let ids: Vec<&str> = match case {
        "no call" => vec![],
        "reported again" => vec!["x"],
        "repeated id" => vec!["x", "x"],
        _ => vec!["x", "y"],
      };
      let runs = matches!(case, "no call" | "two calls" | "reported again");
      let round = make(protocol, &ids, case == "null second", case == "reported again");
      let answer = make(protocol, &[], false, false);
      for path in PATHS {
        cells += 1;
        on_protocol(chat_protocol, layer, || {
          let run = run_loop(path, vec![Reply::ok(round), Reply::ok(answer)], 4);
          let client = ScriptedClient::new([Reply::ok(round)]);
          let mut ledger = Ledger::new();
          let billed = dispatch_billed(
            path,
            &client,
            &["https://primary.example/v1"],
            &StepHistory::default(),
            &mut |_| Ok(()),
            &mut ledger,
          );
          let expected: Vec<&str> = if runs { ids.clone() } else { vec![] };
          if run.result.is_ok() != runs
            || billed.is_ok() != runs
            || run.executed != expected
            || (ledger.len(), total(&ledger)) != (1, 12)
          {
            failed.push(format!(
              "{chat_protocol:?} {case} {path:?}: executed {:?}, result {:?}, billed {} records {} tokens",
              run.executed,
              run.result,
              ledger.len(),
              total(&ledger)
            ));
          }
        });
      }
    }
  }
  assert_eq!(cells, 34);
  assert!(
    failed.is_empty(),
    "{} of {cells} cells differ:\n{}",
    failed.len(),
    failed.join("\n")
  );
}
