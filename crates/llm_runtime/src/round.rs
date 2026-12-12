use llm_adapter::{
  core::{CoreUsage, StreamEvent},
  middleware::StreamPipeline,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{AccumulatedToolCall, ToolLoopEvent, tool_call::ToolCallAccumulator};

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RoundProcessorError {
  #[error("{message}")]
  StreamError { message: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoundOutcome {
  pub tool_calls: Vec<AccumulatedToolCall>,
  pub final_done: Option<ToolLoopEvent>,
}

/// Collects one streamed model round: fed one event at a time, consumed by
/// [`RoundCollector::finish`].
///
/// Visible events are handed back as they arrive. Tool calls and the terminal
/// `Done` are held until the round finishes, and a round that saw a stream
/// error never yields any of them.
#[derive(Debug, Default)]
pub(crate) struct RoundCollector {
  accumulator: ToolCallAccumulator,
  tool_calls: Vec<AccumulatedToolCall>,
  final_done: Option<ToolLoopEvent>,
  failure: Option<RoundProcessorError>,
}

impl RoundCollector {
  /// Feeds one event and forwards the resulting loop events to `emit`.
  pub(crate) fn feed<E, MapError, Emit>(
    &mut self,
    event: StreamEvent,
    map_error: MapError,
    mut emit: Emit,
  ) -> Result<(), E>
  where
    MapError: FnOnce(RoundProcessorError) -> E,
    Emit: FnMut(ToolLoopEvent) -> Result<(), E>,
  {
    for event in self.push(event).map_err(map_error)? {
      emit(event)?;
    }
    Ok(())
  }

  pub(crate) fn push(&mut self, event: StreamEvent) -> Result<Vec<ToolLoopEvent>, RoundProcessorError> {
    if let Some(failure) = &self.failure {
      return Err(failure.clone());
    }

    match event {
      StreamEvent::ToolCallDelta {
        call_id,
        name,
        arguments_delta,
      } => {
        self.accumulator.feed_delta(call_id, name, arguments_delta);
        Ok(Vec::new())
      }
      StreamEvent::ToolCall {
        call_id,
        name,
        arguments,
        thought,
      } => {
        let call = self.accumulator.complete(call_id, name, arguments, thought);
        let event = ToolLoopEvent::from(call.clone());
        self.tool_calls.push(call);
        Ok(vec![event])
      }
      StreamEvent::Done { finish_reason, usage } => {
        self.final_done = Some(ToolLoopEvent::Done {
          finish_reason,
          usage: usage.map(public_usage),
        });
        Ok(Vec::new())
      }
      StreamEvent::Error { message, .. } => {
        // A failed round must not hand out any tool call, complete or not.
        *self = Self::default();
        let failure = RoundProcessorError::StreamError { message };
        self.failure = Some(failure.clone());
        Err(failure)
      }
      StreamEvent::MessageStart { id, model } => Ok(vec![ToolLoopEvent::MessageStart { id, model }]),
      StreamEvent::TextDelta { text } => Ok(vec![ToolLoopEvent::TextDelta { text }]),
      StreamEvent::ReasoningDelta { text } => Ok(vec![ToolLoopEvent::ReasoningDelta { text }]),
      // Opaque continuation state never reaches the public tool loop events.
      StreamEvent::ReasoningSignature { .. } => Ok(Vec::new()),
      StreamEvent::RefusalDelta { text } => Ok(vec![ToolLoopEvent::RefusalDelta { text }]),
      StreamEvent::ToolResult { .. } => Ok(Vec::new()),
      StreamEvent::Citation { index, url } => Ok(vec![ToolLoopEvent::Citation { index, url }]),
      StreamEvent::Usage { usage } => Ok(vec![ToolLoopEvent::Usage {
        usage: public_usage(usage),
      }]),
    }
  }

  /// Ends the round. Call only after the transport reported success.
  pub(crate) fn finish(mut self) -> Result<RoundOutcome, RoundProcessorError> {
    if let Some(failure) = self.failure {
      return Err(failure);
    }
    self.tool_calls.extend(self.accumulator.drain_pending());
    Ok(RoundOutcome {
      tool_calls: self.tool_calls,
      final_done: self.final_done,
    })
  }
}

/// Usage as tool loop events publish it: the counts the public event contract
/// carries, without the provider cache write and reasoning breakdown.
fn public_usage(usage: CoreUsage) -> CoreUsage {
  CoreUsage {
    cache_write_tokens: None,
    reasoning_tokens: None,
    ..usage
  }
}

pub fn run_prepared_stream_round_with_fallback<E, Dispatch, Abort, AbortError, MapRoundError, Emit>(
  pipelines: &mut [StreamPipeline],
  mut dispatch_round: Dispatch,
  mut should_abort: Abort,
  mut abort_error: AbortError,
  mut map_round_error: MapRoundError,
  mut emit: Emit,
) -> Result<RoundOutcome, E>
where
  Dispatch: FnMut(&mut dyn FnMut(usize, StreamEvent) -> Result<bool, E>) -> Result<usize, E>,
  Abort: FnMut() -> bool,
  AbortError: FnMut() -> E,
  MapRoundError: FnMut(RoundProcessorError) -> E,
  Emit: FnMut(&ToolLoopEvent) -> Result<(), E>,
{
  let mut collectors = pipelines.iter().map(|_| RoundCollector::default()).collect::<Vec<_>>();

  let selected_index = dispatch_round(&mut |index, event| {
    if should_abort() {
      return Err(abort_error());
    }

    let mut round_emitted = false;
    for event in pipelines[index].process(event) {
      collectors[index].feed(event, &mut map_round_error, |loop_event| {
        round_emitted = true;
        emit(&loop_event)
      })?;
    }

    Ok(round_emitted)
  })?;

  // A round cancelled before its buffered tail is flushed is incomplete: never
  // hand its tool calls to the caller.
  if should_abort() {
    return Err(abort_error());
  }
  for event in pipelines[selected_index].finish() {
    if should_abort() {
      return Err(abort_error());
    }
    collectors[selected_index].feed(event, &mut map_round_error, |loop_event| emit(&loop_event))?;
  }
  // The caller may cancel while handling the last flushed event.
  if should_abort() {
    return Err(abort_error());
  }

  collectors.swap_remove(selected_index).finish().map_err(map_round_error)
}

#[cfg(test)]
mod tests {
  use llm_adapter::{
    core::StreamEvent,
    middleware::{MiddlewareConfig, StreamPipeline, resolve_stream_middleware_chain},
  };
  use serde_json::json;

  use super::{RoundCollector, RoundOutcome, RoundProcessorError, run_prepared_stream_round_with_fallback};
  use crate::ToolLoopEvent;

  fn collect(events: Vec<StreamEvent>) -> (Vec<ToolLoopEvent>, Result<RoundOutcome, RoundProcessorError>) {
    let mut collector = RoundCollector::default();
    let mut emitted = Vec::new();
    for event in events {
      if let Err(error) = collector.feed(
        event,
        |error| error,
        |event| {
          emitted.push(event);
          Ok(())
        },
      ) {
        return (emitted, Err(error));
      }
    }
    (emitted, collector.finish())
  }

  fn tool_call_delta(call_id: &str, arguments_delta: &str) -> StreamEvent {
    StreamEvent::ToolCallDelta {
      call_id: call_id.to_string(),
      name: Some("doc_read".to_string()),
      arguments_delta: arguments_delta.to_string(),
    }
  }

  fn done(reason: &str) -> StreamEvent {
    StreamEvent::Done {
      finish_reason: Some(reason.to_string()),
      usage: None,
    }
  }

  #[test]
  fn reasoning_and_refusal_never_become_final_text_or_tool_calls() {
    let events = llm_adapter::stream::parse_openai_chat_stream(concat!(
      "data: {\"choices\":[{\"delta\":{\"reasoning\":\"{\\\"ok\\\":true}\",\"reasoning_details\":[{\"type\":\"\
       reasoning.summary\",\"summary\":\"diagnostic\"}],\"refusal\":\"declined\"},\"finish_reason\":\"stop\"}]}\n\n",
      "data: [DONE]\n\n",
    ))
    .unwrap();
    let (emitted, outcome) = collect(events);
    assert!(outcome.unwrap().tool_calls.is_empty());
    assert!(
      emitted
        .iter()
        .any(|event| matches!(event, ToolLoopEvent::ReasoningDelta { .. }))
    );
    assert!(
      emitted
        .iter()
        .any(|event| matches!(event, ToolLoopEvent::RefusalDelta { .. }))
    );
    assert!(
      !emitted
        .iter()
        .any(|event| matches!(event, ToolLoopEvent::TextDelta { .. }))
    );
  }

  #[test]
  fn should_hold_done_until_finish() {
    let mut collector = RoundCollector::default();
    let emitted = collector.push(done("tool_calls")).unwrap();

    assert!(emitted.is_empty());
    let outcome = collector.finish().unwrap();
    assert!(matches!(
      outcome.final_done,
      Some(ToolLoopEvent::Done {
        finish_reason: Some(reason),
        ..
      }) if reason == "tool_calls"
    ));
  }

  #[test]
  fn should_emit_completed_tool_call() {
    let mut collector = RoundCollector::default();

    collector
      .push(tool_call_delta("call_1", "{\"doc_id\":\"a1\"}"))
      .unwrap();

    let emitted = collector
      .push(StreamEvent::ToolCall {
        call_id: "call_1".to_string(),
        name: "doc_read".to_string(),
        arguments: json!({ "doc_id": "a1" }),
        thought: Some("need context".to_string()),
      })
      .unwrap();

    assert!(matches!(
      emitted.as_slice(),
      [ToolLoopEvent::ToolCall {
        call_id,
        name,
        thought: Some(thought),
        ..
      }] if call_id == "call_1" && name == "doc_read" && thought == "need context"
    ));
  }

  #[test]
  fn should_run_stream_round_and_keep_done_for_finish() {
    let (emitted, outcome) = collect(vec![
      StreamEvent::TextDelta {
        text: "hello".to_string(),
      },
      done("stop"),
    ]);

    assert!(matches!(
      emitted.as_slice(),
      [ToolLoopEvent::TextDelta { text }] if text == "hello"
    ));
    assert!(matches!(
      outcome.unwrap().final_done,
      Some(ToolLoopEvent::Done {
        finish_reason: Some(reason),
        ..
      }) if reason == "stop"
    ));
  }

  #[test]
  fn should_keep_only_the_last_done_of_a_round() {
    let (emitted, outcome) = collect(vec![done("length"), done("stop")]);

    assert!(emitted.is_empty());
    assert_eq!(
      outcome.unwrap().final_done,
      Some(ToolLoopEvent::Done {
        finish_reason: Some("stop".to_string()),
        usage: None,
      })
    );
  }

  #[test]
  fn should_turn_pending_deltas_into_calls_on_successful_finish() {
    let (emitted, outcome) = collect(vec![tool_call_delta("call_1", "{\"doc_id\":"), done("tool_calls")]);

    assert!(emitted.is_empty());
    let outcome = outcome.unwrap();
    assert_eq!(outcome.tool_calls.len(), 1);
    assert_eq!(outcome.tool_calls[0].id, "call_1");
    assert!(outcome.tool_calls[0].argument_parse_error.is_some());
  }

  #[test]
  fn stream_error_discards_half_streamed_tool_calls() {
    let mut collector = RoundCollector::default();
    collector.push(tool_call_delta("call_1", "{\"doc_")).unwrap();

    assert!(
      collector
        .push(StreamEvent::Error {
          message: "boom".to_string(),
          code: None,
        })
        .is_err()
    );
    assert_eq!(
      collector.finish(),
      Err(RoundProcessorError::StreamError {
        message: "boom".to_string()
      })
    );
  }

  #[test]
  fn stream_error_discards_completed_tool_calls_and_done() {
    let mut collector = RoundCollector::default();
    collector.push(tool_call_delta("call_1", "{}")).unwrap();
    collector
      .push(StreamEvent::ToolCall {
        call_id: "call_1".to_string(),
        name: "doc_read".to_string(),
        arguments: json!({}),
        thought: None,
      })
      .unwrap();
    collector.push(done("tool_calls")).unwrap();
    collector
      .push(StreamEvent::Error {
        message: "boom".to_string(),
        code: None,
      })
      .unwrap_err();

    // The failed round stays failed even if the transport keeps talking.
    assert!(collector.push(tool_call_delta("call_2", "{}")).is_err());
    assert!(collector.finish().is_err());
  }

  #[test]
  fn should_run_prepared_stream_round_with_fallback_pipeline() {
    let mut pipelines = vec![StreamPipeline::new(
      resolve_stream_middleware_chain(&["stream_event_normalize".to_string()]).unwrap(),
      MiddlewareConfig::default(),
    )];
    let mut emitted = Vec::new();

    let outcome = run_prepared_stream_round_with_fallback(
      &mut pipelines,
      |on_event| {
        on_event(
          0,
          StreamEvent::MessageStart {
            id: Some("chat_1".to_string()),
            model: Some("gpt-4.1".to_string()),
          },
        )?;
        on_event(
          0,
          StreamEvent::TextDelta {
            text: "hello".to_string(),
          },
        )?;
        Ok::<_, String>(0)
      },
      || false,
      || "aborted".to_string(),
      |error| error.to_string(),
      |event| {
        emitted.push(event.clone());
        Ok(())
      },
    )
    .unwrap();

    assert!(outcome.tool_calls.is_empty());
    assert_eq!(
      emitted,
      vec![
        ToolLoopEvent::MessageStart {
          id: Some("chat_1".to_string()),
          model: Some("gpt-4.1".to_string()),
        },
        ToolLoopEvent::TextDelta {
          text: "hello".to_string(),
        },
      ]
    );
  }

  #[test]
  fn prepared_round_cancelled_after_dispatch_yields_no_outcome() {
    let mut pipelines = vec![StreamPipeline::new(Vec::new(), MiddlewareConfig::default())];
    let mut checks = 0;

    let result = run_prepared_stream_round_with_fallback(
      &mut pipelines,
      |on_event| {
        on_event(0, tool_call_delta("call_1", "{\"doc_"))?;
        Ok::<_, String>(0)
      },
      || {
        // Let the streamed event through, then cancel once dispatch returned.
        checks += 1;
        checks > 1
      },
      || "aborted".to_string(),
      |error| error.to_string(),
      |_| Ok(()),
    );

    assert_eq!(result, Err("aborted".to_string()));
  }

  #[test]
  fn prepared_round_cancelled_while_handling_the_flushed_tail_yields_no_outcome() {
    // The normalizer holds text until the round finishes, so the last event
    // the caller sees comes from the final flush.
    let mut pipelines = vec![StreamPipeline::new(
      resolve_stream_middleware_chain(&["stream_event_normalize".to_string()]).unwrap(),
      MiddlewareConfig::default(),
    )];
    let cancelled = std::cell::Cell::new(false);

    let result = run_prepared_stream_round_with_fallback(
      &mut pipelines,
      |on_event| {
        on_event(0, tool_call_delta("call_1", "{}"))?;
        on_event(
          0,
          StreamEvent::TextDelta {
            text: "tail".to_string(),
          },
        )?;
        Ok::<_, String>(0)
      },
      || cancelled.get(),
      || "aborted".to_string(),
      |error| error.to_string(),
      |event| {
        if matches!(event, ToolLoopEvent::TextDelta { .. }) {
          cancelled.set(true);
        }
        Ok(())
      },
    );

    assert_eq!(result, Err("aborted".to_string()));
  }

  #[test]
  fn prepared_round_stream_error_yields_no_outcome() {
    let mut pipelines = vec![StreamPipeline::new(Vec::new(), MiddlewareConfig::default())];

    let result = run_prepared_stream_round_with_fallback(
      &mut pipelines,
      |on_event| {
        on_event(0, tool_call_delta("call_1", "{\"doc_"))?;
        on_event(
          0,
          StreamEvent::Error {
            message: "boom".to_string(),
            code: None,
          },
        )?;
        Ok::<_, String>(0)
      },
      || false,
      || "aborted".to_string(),
      |error| error.to_string(),
      |_| Ok(()),
    );

    assert_eq!(result, Err("boom".to_string()));
  }

  /// Every stream event the collector can see, with every optional field set.
  fn full_stream() -> Vec<StreamEvent> {
    let usage = llm_adapter::core::CoreUsage {
      prompt_tokens: 40,
      completion_tokens: 9,
      total_tokens: 49,
      cached_tokens: Some(20),
      cache_write_tokens: Some(10),
      reasoning_tokens: Some(3),
      reported: true,
      final_reported: true,
    };
    vec![
      StreamEvent::MessageStart {
        id: Some("msg_1".to_string()),
        model: Some("m".to_string()),
      },
      StreamEvent::ReasoningDelta {
        text: "plan".to_string(),
      },
      StreamEvent::ReasoningSignature {
        signature: Some("sig_plan".to_string()),
        id: Some("rs_1".to_string()),
        redacted: false,
        origin: Some(llm_adapter::core::ReasoningOrigin::Anthropic),
      },
      StreamEvent::ReasoningSignature {
        signature: Some("opaque".to_string()),
        id: None,
        redacted: true,
        origin: Some(llm_adapter::core::ReasoningOrigin::Anthropic),
      },
      StreamEvent::TextDelta {
        text: "hello".to_string(),
      },
      StreamEvent::RefusalDelta { text: "no".to_string() },
      StreamEvent::Citation {
        index: 1,
        url: "https://example.com".to_string(),
      },
      tool_call_delta("call_1", "{\"doc_id\":\"a1\"}"),
      StreamEvent::ToolCall {
        call_id: "call_1".to_string(),
        name: "doc_read".to_string(),
        arguments: json!({ "doc_id": "a1" }),
        thought: Some("need context".to_string()),
      },
      StreamEvent::ToolResult {
        call_id: "call_0".to_string(),
        output: json!({ "ok": true }),
        is_error: None,
      },
      StreamEvent::Usage { usage: usage.clone() },
      StreamEvent::Done {
        finish_reason: Some("tool_calls".to_string()),
        usage: Some(usage),
      },
    ]
  }

  #[test]
  fn public_tool_loop_events_keep_the_0_4_wire_shape() {
    let (emitted, outcome) = collect(full_stream());
    let outcome = outcome.unwrap();
    let wire = emitted
      .iter()
      .chain(outcome.final_done.as_ref())
      .map(|event| serde_json::to_value(event).unwrap())
      .collect::<Vec<_>>();
    let usage = json!({
      "prompt_tokens": 40,
      "completion_tokens": 9,
      "total_tokens": 49,
      "cached_tokens": 20,
      "final_reported": true
    });

    assert_eq!(
      wire,
      vec![
        json!({ "type": "message_start", "id": "msg_1", "model": "m" }),
        json!({ "type": "reasoning_delta", "text": "plan" }),
        json!({ "type": "text_delta", "text": "hello" }),
        json!({ "type": "refusal_delta", "text": "no" }),
        json!({ "type": "citation", "index": 1, "url": "https://example.com" }),
        json!({
          "type": "tool_call",
          "call_id": "call_1",
          "name": "doc_read",
          "arguments": { "doc_id": "a1" },
          "arguments_text": "{\"doc_id\":\"a1\"}",
          "thought": "need context"
        }),
        json!({ "type": "usage", "usage": usage }),
        json!({ "type": "done", "finish_reason": "tool_calls", "usage": usage }),
      ]
    );
  }

  #[test]
  fn should_roundtrip_tool_loop_event_serde_shape() {
    let event = ToolLoopEvent::ToolCall {
      call_id: "call_1".to_string(),
      name: "doc_read".to_string(),
      arguments: json!({ "doc_id": "a1" }),
      arguments_text: Some("{\"doc_id\":\"a1\"}".to_string()),
      arguments_error: None,
      thought: Some("need context".to_string()),
    };

    let value = serde_json::to_value(&event).unwrap();
    assert_eq!(value["type"], "tool_call");
    assert_eq!(serde_json::from_value::<ToolLoopEvent>(value).unwrap(), event);

    let event = ToolLoopEvent::Error {
      message: "upstream rejected request".to_string(),
      code: Some("dispatch_error".to_string()),
    };
    let value = serde_json::to_value(&event).unwrap();
    assert_eq!(value["type"], "error");
    assert_eq!(serde_json::from_value::<ToolLoopEvent>(value).unwrap(), event);
  }
}
