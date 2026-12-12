use std::fmt;

use crate::{
  EventSink, RoundOutcome, ToolExecutor, ToolLoopEvent, ToolResultMessage,
  step::{OpaqueTurn, PairError, ReplayError, StepHistory, check_calls},
};

/// Why a tool loop stopped without a final answer.
#[derive(Debug)]
pub enum LoopError<E> {
  /// The host failed: dispatch, a tool, an event sink or the step limit.
  Host(E),
  /// A tool call's arguments did not decode. No tool of the step ran.
  InvalidArguments {
    call_id: String,
    name: String,
    error: String,
  },
  /// The tool results did not pair with the step's calls. Nothing was
  /// appended to the history.
  Pairing(PairError),
  /// The turn record could not be written.
  Record(ReplayError),
}

impl<E: fmt::Display> fmt::Display for LoopError<E> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Host(error) => error.fmt(f),
      Self::InvalidArguments { call_id, name, error } => {
        write!(f, "tool call `{call_id}` to `{name}` has invalid arguments: {error}")
      }
      Self::Pairing(error) => error.fmt(f),
      Self::Record(error) => error.fmt(f),
    }
  }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for LoopError<E> {}

/// Runs the model and its tools until the model answers without calling a
/// tool, for hosts that hand the whole turn to the library.
///
/// `dispatch_round` sends one step for `history` (for example with
/// [`crate::dispatch_compiled_round`]). Each step's calls are checked as a
/// batch, run in order and paired with their results before the next step.
/// The public terminal event is emitted once, after the answer. On success the
/// returned [`OpaqueTurn`] records the steps this call added, for the host to
/// store with the turn and restore next time; a failed turn records nothing.
/// Cancellation is up to `dispatch_round` and `execute_tool`: an error from
/// either stops the loop before the next side effect.
pub fn run_tool_loop<E, DispatchRound, ExecuteTool, EmitEvent, MaxStepsError>(
  history: &mut StepHistory,
  max_steps: usize,
  mut dispatch_round: DispatchRound,
  mut execute_tool: ExecuteTool,
  mut emit_event: EmitEvent,
  mut max_steps_error: MaxStepsError,
) -> Result<OpaqueTurn, LoopError<E>>
where
  DispatchRound: FnMut(&StepHistory) -> Result<RoundOutcome, E>,
  ExecuteTool: ToolExecutor<E>,
  EmitEvent: EventSink<E>,
  MaxStepsError: FnMut() -> E,
{
  // A failed turn leaves the history as it was: the steps it ran are not
  // reusable history, whatever side effects their tools had.
  let start = history.len();
  let result = run_steps(
    history,
    max_steps,
    &mut dispatch_round,
    &mut execute_tool,
    &mut emit_event,
    &mut max_steps_error,
  );
  if result.is_err() {
    history.truncate(start);
  }
  result
}

fn run_steps<E, DispatchRound, ExecuteTool, EmitEvent, MaxStepsError>(
  history: &mut StepHistory,
  max_steps: usize,
  dispatch_round: &mut DispatchRound,
  execute_tool: &mut ExecuteTool,
  emit_event: &mut EmitEvent,
  max_steps_error: &mut MaxStepsError,
) -> Result<OpaqueTurn, LoopError<E>>
where
  DispatchRound: FnMut(&StepHistory) -> Result<RoundOutcome, E>,
  ExecuteTool: ToolExecutor<E>,
  EmitEvent: EventSink<E>,
  MaxStepsError: FnMut() -> E,
{
  let mut steps = Vec::new();
  for step in 0..max_steps {
    let outcome = dispatch_round(history).map_err(LoopError::Host)?;
    if outcome.calls().is_empty() {
      let done = outcome.final_done.clone();
      steps.push(history.append_step(outcome, &[]).map_err(LoopError::Pairing)?);
      let turn = OpaqueTurn::new(steps).map_err(LoopError::Record)?;
      if let Some(done) = done {
        emit_event.emit(&done).map_err(LoopError::Host)?;
      }
      return Ok(turn);
    }

    if step == max_steps - 1 {
      break;
    }

    // The whole batch is checked before the first tool runs.
    check_calls(outcome.calls()).map_err(LoopError::Pairing)?;
    if let Some(call) = outcome.calls().iter().find(|call| call.argument_parse_error.is_some()) {
      return Err(LoopError::InvalidArguments {
        call_id: call.id.clone(),
        name: call.name.clone(),
        error: call.argument_parse_error.clone().unwrap_or_default(),
      });
    }

    let mut results = Vec::with_capacity(outcome.calls().len());
    for call in outcome.calls() {
      let result = execute_tool.execute(call).map_err(LoopError::Host)?;
      // A result for another call is never published nor followed by the
      // next tool.
      if result.call_id != call.id {
        return Err(LoopError::Pairing(PairError::UnknownResult {
          call_id: result.call_id,
        }));
      }
      emit_event
        .emit(&ToolLoopEvent::ToolResult {
          call_id: result.call_id.clone(),
          name: result.name.clone(),
          arguments: result.arguments.clone(),
          arguments_text: result.arguments_text.clone(),
          arguments_error: result.arguments_error.clone(),
          output: result.output.clone(),
          is_error: result.is_error,
        })
        .map_err(LoopError::Host)?;
      results.push(ToolResultMessage {
        call_id: result.call_id,
        output: result.output,
        is_error: result.is_error,
      });
    }

    steps.push(history.append_step(outcome, &results).map_err(LoopError::Pairing)?);
  }

  Err(LoopError::Host(max_steps_error()))
}

#[cfg(test)]
mod tests {
  use std::sync::{Arc, Mutex};

  use llm_adapter::core::{CoreContent, CoreMessage, CoreRole};
  use serde_json::json;

  use super::{LoopError, run_tool_loop};
  use crate::{
    AccumulatedToolCall, EventSink, RoundOutcome, ToolExecutionResult, ToolExecutor, ToolLoopEvent, step::StepHistory,
  };

  #[test]
  fn should_replay_tool_results_before_emitting_done() {
    let mut messages = StepHistory::from_public(vec![CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text {
        text: "read doc".to_string(),
      }],
    }]);
    let mut rounds = vec![
      RoundOutcome {
        calls: vec![crate::AccumulatedToolCall {
          id: "call_1".to_string(),
          name: "doc_read".to_string(),
          args: json!({ "doc_id": "a1" }),
          raw_arguments_text: Some("{\"doc_id\":\"a1\"}".to_string()),
          argument_parse_error: None,
          thought: Some("need context".to_string()),
        }],
        final_done: Some(ToolLoopEvent::Done {
          finish_reason: Some("tool_calls".to_string()),
          usage: None,
        }),
        ..RoundOutcome::empty()
      },
      RoundOutcome {
        calls: Vec::new(),
        final_done: Some(ToolLoopEvent::Done {
          finish_reason: Some("stop".to_string()),
          usage: None,
        }),
        ..RoundOutcome::empty()
      },
    ]
    .into_iter();
    let mut emitted = Vec::new();

    run_tool_loop(
      &mut messages,
      4,
      |_| Ok(rounds.next().expect("missing round outcome")),
      |call: &AccumulatedToolCall| {
        Ok(ToolExecutionResult {
          call_id: call.id.clone(),
          name: call.name.clone(),
          arguments: call.args.clone(),
          arguments_text: call.raw_arguments_text.clone(),
          arguments_error: call.argument_parse_error.clone(),
          output: json!({ "markdown": "# doc" }),
          is_error: Some(false),
        })
      },
      |event: &ToolLoopEvent| {
        emitted.push(event.clone());
        Ok(())
      },
      || "max steps".to_string(),
    )
    .unwrap();

    assert!(matches!(
      emitted.as_slice(),
      [
        ToolLoopEvent::ToolResult { call_id, .. },
        ToolLoopEvent::Done {
          finish_reason: Some(reason),
          ..
        }
      ] if call_id == "call_1" && reason == "stop"
    ));
    let view = messages.for_target(None);
    assert!(matches!(view[1].role, CoreRole::Assistant));
    assert!(matches!(view[2].role, CoreRole::Tool));
  }

  #[test]
  fn should_fail_when_tool_loop_reaches_max_steps() {
    let mut messages = StepHistory::from_public(vec![CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text {
        text: "loop".to_string(),
      }],
    }]);

    let error = run_tool_loop(
      &mut messages,
      1,
      |_| {
        Ok(RoundOutcome {
          calls: vec![crate::AccumulatedToolCall {
            id: "call_1".to_string(),
            name: "doc_read".to_string(),
            args: json!({}),
            raw_arguments_text: None,
            argument_parse_error: None,
            thought: None,
          }],
          final_done: None,
          ..RoundOutcome::empty()
        })
      },
      |_: &AccumulatedToolCall| unreachable!("should not execute tool when max steps reached"),
      |_: &ToolLoopEvent| Ok(()),
      || "ToolCallLoop max steps reached".to_string(),
    )
    .unwrap_err();

    assert!(matches!(error, LoopError::Host(ref message) if message == "ToolCallLoop max steps reached"));
  }

  struct RecordingExecutor;

  impl ToolExecutor<String> for RecordingExecutor {
    fn execute(&mut self, call: &AccumulatedToolCall) -> Result<ToolExecutionResult, String> {
      Ok(ToolExecutionResult {
        call_id: call.id.clone(),
        name: call.name.clone(),
        arguments: call.args.clone(),
        arguments_text: call.raw_arguments_text.clone(),
        arguments_error: call.argument_parse_error.clone(),
        output: json!({ "ok": true }),
        is_error: Some(false),
      })
    }
  }

  struct RecordingSink(Arc<Mutex<Vec<ToolLoopEvent>>>);

  impl EventSink<String> for RecordingSink {
    fn emit(&mut self, event: &ToolLoopEvent) -> Result<(), String> {
      self.0.lock().expect("recording sink poisoned").push(event.clone());
      Ok(())
    }
  }

  #[test]
  fn should_accept_explicit_host_trait_implementations() {
    let mut messages = StepHistory::from_public(vec![CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text {
        text: "run tool".to_string(),
      }],
    }]);
    let mut rounds = vec![
      RoundOutcome {
        calls: vec![AccumulatedToolCall {
          id: "call_1".to_string(),
          name: "doc_read".to_string(),
          args: json!({ "doc_id": "a1" }),
          raw_arguments_text: None,
          argument_parse_error: None,
          thought: None,
        }],
        final_done: Some(ToolLoopEvent::Done {
          finish_reason: Some("tool_calls".to_string()),
          usage: None,
        }),
        ..RoundOutcome::empty()
      },
      RoundOutcome {
        calls: Vec::new(),
        final_done: Some(ToolLoopEvent::Done {
          finish_reason: Some("stop".to_string()),
          usage: None,
        }),
        ..RoundOutcome::empty()
      },
    ]
    .into_iter();
    let sink_events = Arc::new(Mutex::new(Vec::new()));
    let sink = RecordingSink(sink_events.clone());

    run_tool_loop(
      &mut messages,
      4,
      |_| Ok(rounds.next().expect("missing round outcome")),
      RecordingExecutor,
      sink,
      || "max steps".to_string(),
    )
    .unwrap();

    assert!(matches!(
      sink_events
        .lock()
        .expect("recording sink poisoned")
        .as_slice(),
      [
        ToolLoopEvent::ToolResult { call_id, .. },
        ToolLoopEvent::Done {
          finish_reason: Some(reason),
          ..
        }
      ] if call_id == "call_1" && reason == "stop"
    ));
  }

  fn call(id: &str, arguments: serde_json::Value, error: Option<&str>) -> AccumulatedToolCall {
    AccumulatedToolCall {
      id: id.to_string(),
      name: "doc_read".to_string(),
      args: arguments,
      raw_arguments_text: None,
      argument_parse_error: error.map(ToString::to_string),
      thought: None,
    }
  }

  #[test]
  fn invalid_batch_executes_nothing() {
    let user = CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text {
        text: "read".to_string(),
      }],
    };

    // The second call's arguments did not decode: neither call runs.
    let mut messages = StepHistory::from_public(vec![user.clone()]);
    let mut executed = 0;
    let error = run_tool_loop(
      &mut messages,
      4,
      |_| {
        Ok(RoundOutcome {
          calls: vec![
            call("call_1", json!({ "doc_id": "a1" }), None),
            call("call_2", json!({}), Some("expected value at line 1 column 9")),
          ],
          ..RoundOutcome::empty()
        })
      },
      |call: &AccumulatedToolCall| {
        executed += 1;
        Ok::<_, String>(ToolExecutionResult {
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
      || "max steps".to_string(),
    )
    .unwrap_err();
    assert_eq!(executed, 0);
    assert!(matches!(
      error,
      LoopError::InvalidArguments { ref call_id, ref error, .. } if call_id == "call_2" && error.contains("line 1")
    ));
    assert_eq!(messages, StepHistory::from_public(vec![user.clone()]));

    // An explicitly empty object is valid input.
    let mut messages = StepHistory::from_public(vec![user.clone()]);
    let mut rounds = vec![
      RoundOutcome {
        calls: vec![call("call_1", json!({}), None)],
        ..RoundOutcome::empty()
      },
      RoundOutcome::empty(),
    ]
    .into_iter();
    let mut executed = 0;
    run_tool_loop(
      &mut messages,
      4,
      |_| Ok(rounds.next().unwrap()),
      |call: &AccumulatedToolCall| {
        executed += 1;
        Ok::<_, String>(ToolExecutionResult {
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
      || "max steps".to_string(),
    )
    .unwrap();
    assert_eq!(executed, 1);

    // A result for a call id the step never made is not written to history.
    let mut messages = StepHistory::from_public(vec![user.clone()]);
    let error = run_tool_loop(
      &mut messages,
      4,
      |_| {
        Ok(RoundOutcome {
          calls: vec![call("call_1", json!({}), None)],
          ..RoundOutcome::empty()
        })
      },
      |call: &AccumulatedToolCall| {
        Ok::<_, String>(ToolExecutionResult {
          call_id: "call_other".to_string(),
          name: call.name.clone(),
          arguments: call.args.clone(),
          arguments_text: None,
          arguments_error: None,
          output: json!({}),
          is_error: None,
        })
      },
      |_: &ToolLoopEvent| Ok(()),
      || "max steps".to_string(),
    )
    .unwrap_err();
    assert!(matches!(error, LoopError::Pairing(_)));
    assert_eq!(messages, StepHistory::from_public(vec![user]));
  }

  fn key(provider: &str) -> crate::ReplayKey {
    crate::ReplayKey {
      provider: provider.to_string(),
      protocol: llm_adapter::backend::ChatProtocol::AnthropicMessages,
      model: "claude-sonnet-4-5".to_string(),
    }
  }

  /// A step from `provider` whose assistant carries a private signature
  /// marker and the given calls.
  fn signed_step(provider: &str, marker: &str, calls: &[&str], done: &str) -> RoundOutcome {
    let mut content = vec![CoreContent::Reasoning {
      text: "plan".to_string(),
      signature: Some(marker.to_string()),
      id: None,
      redacted: false,
      origin: Some(llm_adapter::core::ReasoningOrigin::Anthropic),
    }];
    let mut tool_calls = Vec::new();
    for id in calls {
      content.push(CoreContent::ToolCall {
        call_id: id.to_string(),
        name: "read".to_string(),
        arguments: json!({ "path": id }),
        thought: None,
      });
      tool_calls.push(call(id, json!({ "path": id }), None));
    }
    if calls.is_empty() {
      content.push(CoreContent::Text {
        text: "done".to_string(),
      });
    }
    RoundOutcome {
      calls: tool_calls,
      final_done: Some(ToolLoopEvent::Done {
        finish_reason: Some(done.to_string()),
        usage: None,
      }),
      assistant: CoreMessage {
        role: CoreRole::Assistant,
        content,
      },
      source: Some(key(provider)),
      ..RoundOutcome::empty()
    }
  }

  fn ok_result(call: &AccumulatedToolCall) -> ToolExecutionResult {
    ToolExecutionResult {
      call_id: call.id.clone(),
      name: call.name.clone(),
      arguments: call.args.clone(),
      arguments_text: None,
      arguments_error: None,
      output: json!({ "read": call.id }),
      is_error: None,
    }
  }

  fn dones(events: &[ToolLoopEvent]) -> usize {
    events
      .iter()
      .filter(|event| matches!(event, ToolLoopEvent::Done { .. }))
      .count()
  }

  #[test]
  fn loop_stops_before_next_side_effect() {
    let user = CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text { text: "go".to_string() }],
    };

    // Cancelled while dispatching: nothing runs, nothing is recorded.
    let mut history = StepHistory::from_public(vec![user.clone()]);
    let mut events = Vec::new();
    let mut executed = 0;
    let result = run_tool_loop(
      &mut history,
      4,
      |_| Err::<RoundOutcome, _>("cancelled".to_string()),
      |call: &AccumulatedToolCall| {
        executed += 1;
        Ok(ok_result(call))
      },
      |event: &ToolLoopEvent| {
        events.push(event.clone());
        Ok(())
      },
      || "max steps".to_string(),
    );
    assert!(matches!(result, Err(LoopError::Host(ref error)) if error == "cancelled"));
    assert_eq!((executed, dones(&events)), (0, 0));
    assert_eq!(history, StepHistory::from_public(vec![user.clone()]));

    // Cancelled after the first tool: the second never starts and the step
    // is not recorded.
    let cancelled = std::cell::Cell::new(false);
    let mut history = StepHistory::from_public(vec![user.clone()]);
    let mut events = Vec::new();
    let mut executed = Vec::new();
    let result = run_tool_loop(
      &mut history,
      4,
      |_| Ok(signed_step("acme", "SIG", &["z", "a"], "tool_calls")),
      |call: &AccumulatedToolCall| {
        if cancelled.get() {
          return Err("cancelled".to_string());
        }
        executed.push(call.id.clone());
        cancelled.set(true);
        Ok(ok_result(call))
      },
      |event: &ToolLoopEvent| {
        events.push(event.clone());
        Ok(())
      },
      || "max steps".to_string(),
    );
    assert!(matches!(result, Err(LoopError::Host(ref error)) if error == "cancelled"));
    assert_eq!(executed, ["z"]);
    assert_eq!(dones(&events), 0);
    assert_eq!(history, StepHistory::from_public(vec![user.clone()]));

    // The last allowed step asks for tools: none runs.
    let mut history = StepHistory::from_public(vec![user.clone()]);
    let mut executed = 0;
    let result = run_tool_loop(
      &mut history,
      1,
      |_| Ok(signed_step("acme", "SIG", &["z"], "tool_calls")),
      |call: &AccumulatedToolCall| {
        executed += 1;
        Ok(ok_result(call))
      },
      |_: &ToolLoopEvent| Ok(()),
      || "max steps".to_string(),
    );
    assert!(matches!(result, Err(LoopError::Host(ref error)) if error == "max steps"));
    assert_eq!(executed, 0);

    // A normal turn: two tool steps, one answer, one terminal event.
    let mut history = StepHistory::from_public(vec![user]);
    let mut rounds = vec![
      signed_step("acme", "SIG_1", &["z", "a"], "tool_calls"),
      signed_step("acme", "SIG_2", &["b"], "tool_calls"),
      signed_step("acme", "SIG_3", &[], "stop"),
    ]
    .into_iter();
    let mut events = Vec::new();
    let mut executed = Vec::new();
    let turn = run_tool_loop(
      &mut history,
      4,
      |_| Ok(rounds.next().unwrap()),
      |call: &AccumulatedToolCall| {
        executed.push(call.id.clone());
        Ok(ok_result(call))
      },
      |event: &ToolLoopEvent| {
        events.push(event.clone());
        Ok(())
      },
      || "max steps".to_string(),
    )
    .unwrap();
    assert_eq!(executed, ["z", "a", "b"]);
    assert_eq!(dones(&events), 1);
    assert!(matches!(events.last(), Some(ToolLoopEvent::Done { .. })));
    assert_eq!(history.len(), 4);
    let record: serde_json::Value = serde_json::from_slice(turn.as_bytes()).unwrap();
    assert_eq!(record["steps"].as_array().unwrap().len(), 3);
  }

  #[test]
  fn trusted_turn_round_trip() {
    use std::collections::HashMap;

    let user = |text: &str| CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text { text: text.to_string() }],
    };
    let run = |history: &mut StepHistory, rounds: Vec<RoundOutcome>, executed: &mut Vec<String>| {
      let mut rounds = rounds.into_iter();
      run_tool_loop(
        history,
        4,
        |_| Ok(rounds.next().unwrap()),
        |call: &AccumulatedToolCall| {
          executed.push(call.id.clone());
          Ok::<_, String>(ok_result(call))
        },
        |_: &ToolLoopEvent| Ok(()),
        || "max steps".to_string(),
      )
      .unwrap()
    };

    // The host keeps turn records per user and session and checks ownership
    // itself before handing bytes back.
    let mut store: HashMap<(&str, &str), Vec<Vec<u8>>> = HashMap::new();
    let mut executed = Vec::new();

    // Turn 1: two tool steps and an answer.
    let mut history = StepHistory::from_public(vec![user("read z and a")]);
    let turn = run(
      &mut history,
      vec![
        signed_step("acme", "SIG_1", &["z", "a"], "tool_calls"),
        signed_step("acme", "SIG_2", &[], "stop"),
      ],
      &mut executed,
    );
    store
      .entry(("user-a", "session-1"))
      .or_default()
      .push(turn.into_bytes());
    // Turn 2 of another session: text only.
    let mut other = StepHistory::from_public(vec![user("hello")]);
    let text_turn = run(
      &mut other,
      vec![signed_step("acme", "SIG_T", &[], "stop")],
      &mut executed,
    );
    store
      .entry(("user-a", "session-2"))
      .or_default()
      .push(text_turn.into_bytes());
    assert_eq!(executed, ["z", "a"]);

    // Next request: rebuild from the user's own rows, then the new message.
    // Rows of another user or session are refused by the host, not the
    // library.
    assert!(!store.contains_key(&("user-b", "session-1")));
    let mut restored = StepHistory::from_public(vec![user("read z and a")]);
    for bytes in &store[&("user-a", "session-1")] {
      restored.restore_trusted_turn(bytes).unwrap();
    }
    restored.extend_public(vec![user("and again")]);
    assert_eq!(restored.len(), 4);
    let same = restored.for_target(Some(&key("acme")));
    let other_target = restored.for_target(Some(&key("acme-2")));
    let text = |messages: &[CoreMessage]| serde_json::to_string(messages).unwrap();
    assert!(text(&same).contains("SIG_1") && text(&same).contains("SIG_2"));
    assert!(!text(&other_target).contains("SIG_"));
    // Restoring ran nothing.
    assert_eq!(executed, ["z", "a"]);
    // One copy of the answer: the record replaces the public assistant copy.
    assert_eq!(text(&same).matches("\"done\"").count(), 1);

    // Damaged, unknown or inconsistent records change nothing.
    let good: serde_json::Value = serde_json::from_slice(&store[&("user-a", "session-1")][0]).unwrap();
    let mut unknown = good.clone();
    unknown["version"] = json!(99);
    let mut missing = good.clone();
    missing["steps"][0]["results"].as_array_mut().unwrap().pop();
    let mut reordered = good.clone();
    reordered["steps"][0]["results"].as_array_mut().unwrap().reverse();
    let mut extra = good.clone();
    extra["steps"][0]["origin_claim"] = json!("trusted");
    let empty = json!({ "version": 1, "steps": [] });
    for (name, bytes) in [
      ("garbage", b"{not json".to_vec()),
      ("unknown version", serde_json::to_vec(&unknown).unwrap()),
      ("missing result", serde_json::to_vec(&missing).unwrap()),
      ("reordered results", serde_json::to_vec(&reordered).unwrap()),
      ("unknown field", serde_json::to_vec(&extra).unwrap()),
      ("no step", serde_json::to_vec(&empty).unwrap()),
    ] {
      let mut history = StepHistory::from_public(vec![user("x")]);
      let before = history.clone();
      assert!(
        matches!(
          history.restore_trusted_turn(&bytes),
          Err(crate::ReplayError::InvalidRecord { .. })
        ),
        "{name}"
      );
      assert_eq!(history, before, "{name}");
    }
  }

  #[test]
  fn a_failed_turn_leaves_history_and_logs_clean() {
    let user = CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text { text: "go".to_string() }],
    };
    let ok = |call: &AccumulatedToolCall| Ok::<_, String>(ok_result(call));

    // The terminal event can not be delivered: the answer is not kept.
    let mut history = StepHistory::from_public(vec![user.clone()]);
    let result = run_tool_loop(
      &mut history,
      4,
      |_| Ok(signed_step("acme", "SIG_1", &[], "stop")),
      ok,
      |_: &ToolLoopEvent| Err("sink closed".to_string()),
      || "max steps".to_string(),
    );
    assert!(result.is_err());
    assert_eq!(history, StepHistory::from_public(vec![user.clone()]));

    // The second step fails after the first one ran its tool.
    let mut history = StepHistory::from_public(vec![user.clone()]);
    let mut rounds = vec![
      Ok(signed_step("acme", "SIG_1", &["z"], "tool_calls")),
      Err("down".to_string()),
    ]
    .into_iter();
    let result = run_tool_loop(
      &mut history,
      4,
      |_| rounds.next().unwrap(),
      ok,
      |_: &ToolLoopEvent| Ok(()),
      || "max steps".to_string(),
    );
    assert!(result.is_err());
    assert_eq!(history, StepHistory::from_public(vec![user.clone()]));

    // Debug output never shows private content.
    let mut history = StepHistory::from_public(vec![user]);
    let outcome = signed_step("acme", "SIG_DEBUG", &[], "stop");
    let shown = format!("{outcome:?}");
    let turn = run_tool_loop(
      &mut history,
      4,
      |_| Ok(signed_step("acme", "SIG_DEBUG", &[], "stop")),
      ok,
      |_: &ToolLoopEvent| Ok(()),
      || "max steps".to_string(),
    )
    .unwrap();
    for text in [shown, format!("{turn:?}"), format!("{history:?}")] {
      assert!(!text.contains("SIG_DEBUG"), "{text}");
    }
  }
}
