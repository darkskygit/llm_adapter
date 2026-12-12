use std::fmt;

use llm_adapter::core::CoreMessage;

use crate::{
  EventSink, RoundOutcome, ToolExecutor, ToolLoopEvent, ToolResultMessage, append_tool_turns,
  step::{PairError, pair_results},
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
}

impl<E: fmt::Display> fmt::Display for LoopError<E> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Host(error) => error.fmt(f),
      Self::InvalidArguments { call_id, name, error } => {
        write!(f, "tool call `{call_id}` to `{name}` has invalid arguments: {error}")
      }
      Self::Pairing(error) => error.fmt(f),
    }
  }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for LoopError<E> {}

pub fn run_tool_loop<E, DispatchRound, ExecuteTool, EmitEvent, MaxStepsError>(
  messages: &mut Vec<CoreMessage>,
  max_steps: usize,
  mut dispatch_round: DispatchRound,
  mut execute_tool: ExecuteTool,
  mut emit_event: EmitEvent,
  mut max_steps_error: MaxStepsError,
) -> Result<(), LoopError<E>>
where
  DispatchRound: FnMut(&[CoreMessage]) -> Result<RoundOutcome, E>,
  ExecuteTool: ToolExecutor<E>,
  EmitEvent: EventSink<E>,
  MaxStepsError: FnMut() -> E,
{
  for step in 0..max_steps {
    let outcome = dispatch_round(messages).map_err(LoopError::Host)?;
    if outcome.tool_calls.is_empty() {
      if let Some(done) = outcome.final_done {
        emit_event.emit(&done).map_err(LoopError::Host)?;
      }
      return Ok(());
    }

    if step == max_steps - 1 {
      return Err(LoopError::Host(max_steps_error()));
    }

    // The whole batch is checked before the first tool runs.
    if let Some(call) = outcome
      .tool_calls
      .iter()
      .find(|call| call.argument_parse_error.is_some())
    {
      return Err(LoopError::InvalidArguments {
        call_id: call.id.clone(),
        name: call.name.clone(),
        error: call.argument_parse_error.clone().unwrap_or_default(),
      });
    }

    let mut replay_results = Vec::with_capacity(outcome.tool_calls.len());
    for call in &outcome.tool_calls {
      let result = execute_tool.execute(call).map_err(LoopError::Host)?;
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
      replay_results.push(ToolResultMessage {
        call_id: result.call_id,
        output: result.output,
        is_error: result.is_error,
      });
    }

    pair_results(&outcome.tool_calls, &replay_results).map_err(LoopError::Pairing)?;
    append_tool_turns(messages, &outcome.tool_calls, &replay_results);
  }

  Ok(())
}

#[cfg(test)]
mod tests {
  use std::sync::{Arc, Mutex};

  use llm_adapter::core::{CoreContent, CoreMessage, CoreRole};
  use serde_json::json;

  use super::{LoopError, run_tool_loop};
  use crate::{AccumulatedToolCall, EventSink, RoundOutcome, ToolExecutionResult, ToolExecutor, ToolLoopEvent};

  #[test]
  fn should_replay_tool_results_before_emitting_done() {
    let mut messages = vec![CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text {
        text: "read doc".to_string(),
      }],
    }];
    let mut rounds = vec![
      RoundOutcome {
        tool_calls: vec![crate::AccumulatedToolCall {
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
        ..Default::default()
      },
      RoundOutcome {
        tool_calls: Vec::new(),
        final_done: Some(ToolLoopEvent::Done {
          finish_reason: Some("stop".to_string()),
          usage: None,
        }),
        ..Default::default()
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
    assert!(matches!(messages[1].role, CoreRole::Assistant));
    assert!(matches!(messages[2].role, CoreRole::Tool));
  }

  #[test]
  fn should_fail_when_tool_loop_reaches_max_steps() {
    let mut messages = vec![CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text {
        text: "loop".to_string(),
      }],
    }];

    let error = run_tool_loop(
      &mut messages,
      1,
      |_| {
        Ok(RoundOutcome {
          tool_calls: vec![crate::AccumulatedToolCall {
            id: "call_1".to_string(),
            name: "doc_read".to_string(),
            args: json!({}),
            raw_arguments_text: None,
            argument_parse_error: None,
            thought: None,
          }],
          final_done: None,
          ..Default::default()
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
    let mut messages = vec![CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text {
        text: "run tool".to_string(),
      }],
    }];
    let mut rounds = vec![
      RoundOutcome {
        tool_calls: vec![AccumulatedToolCall {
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
        ..Default::default()
      },
      RoundOutcome {
        tool_calls: Vec::new(),
        final_done: Some(ToolLoopEvent::Done {
          finish_reason: Some("stop".to_string()),
          usage: None,
        }),
        ..Default::default()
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
    let mut messages = vec![user.clone()];
    let mut executed = 0;
    let error = run_tool_loop(
      &mut messages,
      4,
      |_| {
        Ok(RoundOutcome {
          tool_calls: vec![
            call("call_1", json!({ "doc_id": "a1" }), None),
            call("call_2", json!({}), Some("expected value at line 1 column 9")),
          ],
          ..Default::default()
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
    assert_eq!(messages, vec![user.clone()]);

    // An explicitly empty object is valid input.
    let mut messages = vec![user.clone()];
    let mut rounds = vec![
      RoundOutcome {
        tool_calls: vec![call("call_1", json!({}), None)],
        ..Default::default()
      },
      RoundOutcome::default(),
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
    let mut messages = vec![user.clone()];
    let error = run_tool_loop(
      &mut messages,
      4,
      |_| {
        Ok(RoundOutcome {
          tool_calls: vec![call("call_1", json!({}), None)],
          ..Default::default()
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
    assert_eq!(messages, vec![user]);
  }
}
