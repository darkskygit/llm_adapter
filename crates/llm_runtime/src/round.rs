use std::collections::HashMap;

use llm_adapter::{
  core::{CoreContent, CoreMessage, CoreRole, CoreTimings, CoreUsage, ReasoningOrigin, StreamEvent},
  middleware::StreamPipeline,
};
use thiserror::Error;

use crate::{AccumulatedToolCall, ToolLoopEvent, step::ReplayKey, tool_call::ToolCallAccumulator};

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum StepError {
  /// The stream reported an error; `code` is the provider's or decoder's
  /// error code (`unexpected_eof` for a cut stream).
  #[error("{message}")]
  StreamError { message: String, code: Option<String> },
  /// A tool call came without an id: it could not be paired with a result.
  #[error("a tool call has no id")]
  EmptyToolCallId,
  /// The same call id completed twice in one step.
  #[error("tool call `{call_id}` completed twice")]
  DuplicateToolCall { call_id: String },
  /// The stream ended without its terminal event.
  #[error("the stream ended without its terminal event")]
  Unterminated,
  /// The round ended while a tool call had only argument deltas: the decoder
  /// never confirmed the call, so it must not run.
  #[error("tool call `{call_id}` ended before it was complete")]
  IncompleteToolCall { call_id: String },
}

/// One finished model step: what the selected attempt produced, read-only.
#[derive(Clone, PartialEq)]
pub struct RoundOutcome {
  /// The tool calls in the order they appear in the assistant message, with
  /// their raw arguments and decoding diagnostics.
  pub(crate) calls: Vec<AccumulatedToolCall>,
  /// The terminal event the loop publishes once the turn ends.
  pub(crate) final_done: Option<ToolLoopEvent>,
  /// The assistant message with its text, reasoning blocks (including their
  /// opaque continuation state) and tool calls in stream order.
  pub(crate) assistant: CoreMessage,
  /// Cumulative usage for this attempt, preserving optional breakdown fields
  /// across reports.
  pub(crate) usage: Option<CoreUsage>,
  pub(crate) response_id: Option<String>,
  pub(crate) finish_reason: Option<String>,
  /// The target that produced this step, when the host identified it.
  pub(crate) source: Option<ReplayKey>,
}

impl RoundOutcome {
  /// The tool calls in assistant order.
  #[must_use]
  pub fn calls(&self) -> &[AccumulatedToolCall] {
    &self.calls
  }

  /// The complete assistant message, private continuation state included.
  /// Keep it out of public events and logs.
  #[must_use]
  pub fn assistant(&self) -> &CoreMessage {
    &self.assistant
  }

  #[must_use]
  pub fn usage(&self) -> Option<&CoreUsage> {
    self.usage.as_ref().filter(|usage| usage.reported)
  }

  #[must_use]
  pub fn response_id(&self) -> Option<&str> {
    self.response_id.as_deref()
  }

  #[must_use]
  pub fn finish_reason(&self) -> Option<&str> {
    self.finish_reason.as_deref()
  }

  #[must_use]
  pub fn source(&self) -> Option<&ReplayKey> {
    self.source.as_ref()
  }
}

/// Shows counts, never the assistant's private content.
impl std::fmt::Debug for RoundOutcome {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("RoundOutcome")
      .field("calls", &self.calls.len())
      .field("parts", &self.assistant.content.len())
      .field("finish_reason", &self.finish_reason)
      .field("source", &self.source)
      .finish_non_exhaustive()
  }
}

#[cfg(test)]
impl RoundOutcome {
  /// An empty outcome for tests to fill in.
  pub(crate) fn empty() -> Self {
    Self {
      calls: Vec::new(),
      final_done: None,
      assistant: CoreMessage {
        role: CoreRole::Assistant,
        content: Vec::new(),
      },
      usage: None,
      response_id: None,
      finish_reason: None,
      source: None,
    }
  }
}

/// One entry of the assistant message under construction.
#[derive(Debug, Clone)]
enum Part {
  Text(String),
  Reasoning {
    text: String,
    signature: Option<String>,
    id: Option<String>,
    redacted: bool,
    origin: Option<ReasoningOrigin>,
    /// No signature closed it yet and nothing followed it.
    open: bool,
  },
  /// A tool call, by id, at the place its first event arrived.
  Call(String),
}

/// Collects one streamed model round: fed one event at a time, consumed by
/// [`StepCollector::finish`].
///
/// Visible events are handed back as they arrive. The private assistant
/// message keeps every part in stream order. Tool calls and the terminal
/// `Done` are held until the round finishes, and a round that saw a stream
/// error never yields any of them.
#[derive(Default)]
pub struct StepCollector {
  /// The target this attempt is sent to.
  source: Option<ReplayKey>,
  accumulator: ToolCallAccumulator,
  parts: Vec<Part>,
  calls: HashMap<String, AccumulatedToolCall>,
  final_done: Option<ToolLoopEvent>,
  usage: Option<CoreUsage>,
  response_id: Option<String>,
  finish_reason: Option<String>,
  /// The call completed by the event right before the current one.
  after_call: Option<String>,
  failure: Option<StepError>,
}

/// Shows progress, never the collected private content.
impl std::fmt::Debug for StepCollector {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("StepCollector")
      .field("source", &self.source)
      .field("parts", &self.parts.len())
      .field("calls", &self.calls.len())
      .field("failed", &self.failure.is_some())
      .finish_non_exhaustive()
  }
}

impl StepCollector {
  /// A collector for one attempt sent to `source` (`None` when the host did
  /// not identify the target).
  #[must_use]
  pub fn new(source: Option<ReplayKey>) -> Self {
    Self {
      source,
      ..Self::default()
    }
  }

  /// Feeds one event and forwards the resulting loop events to `emit`.
  pub(crate) fn feed<E, MapError, Emit>(
    &mut self,
    event: StreamEvent,
    map_error: MapError,
    mut emit: Emit,
  ) -> Result<(), E>
  where
    MapError: FnOnce(StepError) -> E,
    Emit: FnMut(ToolLoopEvent) -> Result<(), E>,
  {
    for event in self.push(event).map_err(map_error)? {
      emit(event)?;
    }
    Ok(())
  }

  /// Feeds one stream event and returns the public events it produces.
  pub fn push(&mut self, event: StreamEvent) -> Result<Vec<ToolLoopEvent>, StepError> {
    if let Some(failure) = &self.failure {
      return Err(failure.clone());
    }
    let after_call = self.after_call.take();

    match event {
      StreamEvent::ToolCallDelta {
        call_id,
        name,
        arguments_delta,
      } => {
        if call_id.is_empty() {
          return Err(self.fail(StepError::EmptyToolCallId));
        }
        self.place_call(&call_id);
        self.accumulator.feed_delta(call_id, name, arguments_delta);
        Ok(Vec::new())
      }
      StreamEvent::ToolCall {
        call_id,
        name,
        arguments,
        thought,
      } => {
        if call_id.is_empty() {
          return Err(self.fail(StepError::EmptyToolCallId));
        }
        if self.calls.contains_key(&call_id) {
          return Err(self.fail(StepError::DuplicateToolCall { call_id }));
        }
        self.place_call(&call_id);
        let call = self.accumulator.complete(call_id, name, arguments, thought);
        let event = ToolLoopEvent::from(call.clone());
        self.after_call = Some(call.id.clone());
        self.calls.insert(call.id.clone(), call);
        Ok(vec![event])
      }
      StreamEvent::Done { finish_reason, usage } => {
        // A later terminal report without usage keeps what was reported; one
        // with usage updates totals while preserving optional breakdown fields.
        if let Some(usage) = usage {
          self.usage = Some(merge_usage(self.usage.take(), usage));
        }
        if finish_reason.is_some() {
          self.finish_reason = finish_reason;
        }
        self.final_done = Some(ToolLoopEvent::Done {
          finish_reason: self.finish_reason.clone(),
          usage: self.usage.clone().map(public_usage),
        });
        Ok(Vec::new())
      }
      StreamEvent::Error { message, code } => Err(self.fail(StepError::StreamError { message, code })),
      StreamEvent::MessageStart { id, model } => {
        if self.response_id.is_none() {
          self.response_id.clone_from(&id);
        }
        Ok(vec![ToolLoopEvent::MessageStart { id, model }])
      }
      StreamEvent::TextDelta { text } => {
        self.close_reasoning();
        match self.parts.last_mut() {
          Some(Part::Text(current)) => current.push_str(&text),
          _ => self.parts.push(Part::Text(text.clone())),
        }
        Ok(vec![ToolLoopEvent::TextDelta { text }])
      }
      StreamEvent::ReasoningDelta { text } => {
        match self.parts.last_mut() {
          Some(Part::Reasoning {
            text: current,
            open: true,
            ..
          }) => current.push_str(&text),
          _ => self.parts.push(Part::Reasoning {
            text: text.clone(),
            signature: None,
            id: None,
            redacted: false,
            origin: None,
            open: true,
          }),
        }
        Ok(vec![ToolLoopEvent::ReasoningDelta { text }])
      }
      // Opaque continuation state stays in the private assistant message and
      // never reaches the public tool loop events.
      StreamEvent::ReasoningSignature {
        signature,
        id,
        redacted,
        origin,
      } => {
        self.place_signature(signature, id, redacted, origin, after_call);
        Ok(Vec::new())
      }
      StreamEvent::RefusalDelta { text } => {
        // A refusal is the model's answer: replay it as text in its place.
        self.close_reasoning();
        match self.parts.last_mut() {
          Some(Part::Text(current)) => current.push_str(&text),
          _ => self.parts.push(Part::Text(text.clone())),
        }
        Ok(vec![ToolLoopEvent::RefusalDelta { text }])
      }
      StreamEvent::ToolResult { .. } => Ok(Vec::new()),
      StreamEvent::Citation { index, url } => Ok(vec![ToolLoopEvent::Citation { index, url }]),
      StreamEvent::Usage { usage } => {
        let merged = merge_usage(self.usage.take(), usage);
        self.usage = Some(merged.clone());
        Ok(vec![ToolLoopEvent::Usage {
          usage: public_usage(merged),
        }])
      }
    }
  }

  /// Puts the attempt in its failed state. A failed attempt hands out no
  /// tool call, complete or not; the usage it reported is still settled.
  fn fail(&mut self, failure: StepError) -> StepError {
    let usage = self.usage.take();
    let source = self.source.take();
    *self = Self::default();
    self.usage = usage;
    self.source = source;
    self.failure = Some(failure.clone());
    failure
  }

  /// Usage reported so far, also after a failure.
  #[must_use]
  pub fn usage(&self) -> Option<&CoreUsage> {
    self.usage.as_ref().filter(|usage| usage.reported)
  }

  /// Reserves the place of a tool call at its first event.
  fn place_call(&mut self, call_id: &str) {
    if !self
      .parts
      .iter()
      .any(|part| matches!(part, Part::Call(id) if id == call_id))
    {
      self.close_reasoning();
      self.parts.push(Part::Call(call_id.to_string()));
    }
  }

  fn close_reasoning(&mut self) {
    if let Some(Part::Reasoning { open, .. }) = self.parts.last_mut() {
      *open = false;
    }
  }

  /// A signature completes the item it names, else closes the reasoning text
  /// streamed right before it, else stands for an empty block after the
  /// preceding content: right after the call the previous event completed,
  /// or at the end. A Gemini part signature belongs to the part before it and
  /// never closes reasoning text.
  fn place_signature(
    &mut self,
    signature: Option<String>,
    id: Option<String>,
    redacted: bool,
    origin: Option<ReasoningOrigin>,
    after_call: Option<String>,
  ) {
    if let Some(item_id) = &id
      && let Some(Part::Reasoning { signature: current, .. }) = self.parts.iter_mut().find(|part| {
        matches!(
          part,
          Part::Reasoning {
            id: Some(existing),
            origin: existing_origin,
            ..
          } if existing == item_id && *existing_origin == origin
        )
      })
    {
      if signature.is_some() {
        *current = signature;
      }
      return;
    }
    if origin != Some(ReasoningOrigin::GeminiPartSignature)
      && !redacted
      && let Some(Part::Reasoning {
        signature: current,
        id: current_id,
        origin: current_origin,
        open,
        ..
      }) = self.parts.last_mut()
      && *open
    {
      *current = signature;
      *current_id = id;
      *current_origin = origin;
      *open = false;
      return;
    }
    let part = Part::Reasoning {
      text: String::new(),
      signature,
      id,
      redacted,
      origin,
      open: false,
    };
    // A signature that follows a completed call travels with that call, even
    // when later calls already started streaming.
    if let Some(call_id) = after_call
      && let Some(position) = self
        .parts
        .iter()
        .position(|part| matches!(part, Part::Call(id) if *id == call_id))
    {
      self.parts.insert(position + 1, part);
      return;
    }
    self.close_reasoning();
    self.parts.push(part);
  }

  /// Ends the round. Call only after the transport reported success and the
  /// decoder confirmed the protocol's terminal event.
  pub fn finish(mut self) -> Result<RoundOutcome, StepError> {
    if let Some(failure) = self.failure {
      return Err(failure);
    }
    if let Some(call_id) = self.accumulator.pending_call_id() {
      return Err(StepError::IncompleteToolCall {
        call_id: call_id.to_string(),
      });
    }
    if self.final_done.is_none() {
      return Err(StepError::Unterminated);
    }

    let mut tool_calls = Vec::new();
    let mut content = Vec::new();
    for part in self.parts {
      match part {
        Part::Text(text) => content.push(CoreContent::Text { text }),
        Part::Reasoning {
          text,
          signature,
          id,
          redacted,
          origin,
          ..
        } => {
          let (id, origin) = if signature.is_some() {
            (id, origin)
          } else {
            (None, None)
          };
          if signature.is_none() && !redacted && text.is_empty() {
            continue;
          }
          content.push(CoreContent::Reasoning {
            text,
            signature,
            id,
            redacted,
            origin,
          });
        }
        Part::Call(call_id) => {
          let Some(call) = self.calls.remove(&call_id) else {
            continue;
          };
          content.push(CoreContent::ToolCall {
            call_id: call.id.clone(),
            name: call.name.clone(),
            arguments: call.args.clone(),
            thought: call.thought.clone(),
          });
          tool_calls.push(call);
        }
      }
    }

    Ok(RoundOutcome {
      calls: tool_calls,
      final_done: self.final_done,
      assistant: CoreMessage {
        role: CoreRole::Assistant,
        content,
      },
      usage: self.usage,
      response_id: self.response_id,
      finish_reason: self.finish_reason,
      source: self.source,
    })
  }
}

/// Merges timing breakdowns per optional field so later reports that omit
/// earlier timing fields do not erase them.
fn merge_timings(previous: Option<CoreTimings>, next: Option<CoreTimings>) -> Option<CoreTimings> {
  match (previous, next) {
    (None, next) => next,
    (prev, None) => prev,
    (Some(prev), Some(next)) => Some(CoreTimings {
      queue_ms: next.queue_ms.or(prev.queue_ms),
      prefill_ms: next.prefill_ms.or(prev.prefill_ms),
      decode_ms: next.decode_ms.or(prev.decode_ms),
      prefill_tokens: next.prefill_tokens.or(prev.prefill_tokens),
      prefill_tok_s: next.prefill_tok_s.or(prev.prefill_tok_s),
      decode_tok_s: next.decode_tok_s.or(prev.decode_tok_s),
    }),
  }
}

/// Merges a cumulative usage report with an earlier one so later reports that
/// omit non-zero totals or optional breakdown fields do not erase them.
fn merge_usage(previous: Option<CoreUsage>, next: CoreUsage) -> CoreUsage {
  let Some(previous) = previous else {
    return next;
  };
  let prompt_tokens = if next.prompt_tokens > 0 {
    next.prompt_tokens
  } else {
    previous.prompt_tokens
  };
  let completion_tokens = if next.completion_tokens > 0 {
    next.completion_tokens
  } else {
    previous.completion_tokens
  };
  let total_tokens = next
    .total_tokens
    .max(previous.total_tokens)
    .max(prompt_tokens.saturating_add(completion_tokens));
  CoreUsage {
    prompt_tokens,
    completion_tokens,
    total_tokens,
    cached_tokens: next.cached_tokens.or(previous.cached_tokens),
    cache_write_tokens: next.cache_write_tokens.or(previous.cache_write_tokens),
    reasoning_tokens: next.reasoning_tokens.or(previous.reasoning_tokens),
    timings: merge_timings(previous.timings, next.timings),
    reported: next.reported || previous.reported,
    final_reported: next.final_reported || previous.final_reported,
  }
}

/// Usage as tool loop events publish it: the counts the public event contract
/// carries, without the provider cache write and reasoning breakdown.
fn public_usage(usage: CoreUsage) -> CoreUsage {
  CoreUsage {
    cache_write_tokens: None,
    reasoning_tokens: None,
    timings: None,
    ..usage
  }
}

/// One candidate of a host-dispatched round: the target it is sent to and
/// the stream middleware for its events. Build its request with
/// [`crate::prepare_step`] for the same target.
pub struct PreparedCandidate {
  pub source: Option<ReplayKey>,
  pub pipeline: StreamPipeline,
}

/// Runs one round over host-dispatched candidates. `settle_usage` receives
/// each candidate's last cumulative usage report once, when the round ends,
/// whether that candidate won, failed or was cancelled.
#[allow(clippy::too_many_arguments)]
pub fn run_prepared_stream_round_with_fallback<E, Dispatch, Abort, AbortError, MapRoundError, Emit, Settle>(
  candidates: &mut [PreparedCandidate],
  mut dispatch_round: Dispatch,
  mut should_abort: Abort,
  mut abort_error: AbortError,
  mut map_round_error: MapRoundError,
  mut emit: Emit,
  mut settle_usage: Settle,
) -> Result<RoundOutcome, E>
where
  Dispatch: FnMut(&mut dyn FnMut(usize, StreamEvent) -> Result<bool, E>) -> Result<usize, E>,
  Abort: FnMut() -> bool,
  AbortError: FnMut() -> E,
  MapRoundError: FnMut(StepError) -> E,
  Emit: FnMut(&ToolLoopEvent) -> Result<(), E>,
  Settle: FnMut(usize, CoreUsage),
{
  let mut collectors = candidates
    .iter()
    .map(|candidate| StepCollector::new(candidate.source.clone()))
    .collect::<Vec<_>>();

  // Cancelled before anything was sent: no candidate is dispatched.
  if should_abort() {
    return Err(abort_error());
  }
  let selected = (|| {
    let selected_index = dispatch_round(&mut |index, event| {
      if should_abort() {
        return Err(abort_error());
      }

      let mut round_emitted = false;
      for event in candidates[index].pipeline.process(event) {
        collectors[index].feed(event, &mut map_round_error, |loop_event| {
          round_emitted = true;
          emit(&loop_event)
        })?;
      }

      Ok(round_emitted)
    })?;

    // A round cancelled before its buffered tail is flushed is incomplete:
    // never hand its tool calls to the caller.
    if should_abort() {
      return Err(abort_error());
    }
    for event in candidates[selected_index].pipeline.finish() {
      if should_abort() {
        return Err(abort_error());
      }
      collectors[selected_index].feed(event, &mut map_round_error, |loop_event| emit(&loop_event))?;
    }
    // The caller may cancel while handling the last flushed event.
    if should_abort() {
      return Err(abort_error());
    }
    Ok(selected_index)
  })();

  // Usage events are cumulative progress: every attempt is billed once, with
  // its last report, however the round ends.
  for (index, collector) in collectors.iter().enumerate() {
    if let Some(usage) = collector.usage() {
      settle_usage(index, usage.clone());
    }
  }

  let selected_index = selected?;
  // Settling may be where the host learns it was cancelled.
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

  use super::{PreparedCandidate, RoundOutcome, StepCollector, StepError, run_prepared_stream_round_with_fallback};
  use crate::ToolLoopEvent;

  fn collect(events: Vec<StreamEvent>) -> (Vec<ToolLoopEvent>, Result<RoundOutcome, StepError>) {
    let mut collector = StepCollector::default();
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
    assert!(outcome.unwrap().calls.is_empty());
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
  fn a_refusal_is_replayed_as_the_answer() {
    let (emitted, outcome) = collect(vec![
      StreamEvent::RefusalDelta {
        text: "I can not help with that.".to_string(),
      },
      done("stop"),
    ]);
    assert!(matches!(emitted.as_slice(), [ToolLoopEvent::RefusalDelta { .. }]));
    assert_eq!(
      shape(&outcome.unwrap().assistant),
      vec!["text I can not help with that."]
    );
  }

  #[test]
  fn should_hold_done_until_finish() {
    let mut collector = StepCollector::default();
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
  fn a_valid_final_frame_corrects_incomplete_deltas() {
    let (_, outcome) = collect(vec![
      tool_call_delta("call_1", "{\"doc_"),
      StreamEvent::ToolCall {
        call_id: "call_1".to_string(),
        name: "doc_read".to_string(),
        arguments: json!({ "doc_id": "a1" }),
        thought: None,
      },
      done("tool_calls"),
    ]);
    let outcome = outcome.unwrap();
    assert_eq!(outcome.calls.len(), 1);
    assert_eq!(outcome.calls[0].args, json!({ "doc_id": "a1" }));
    assert_eq!(outcome.calls[0].argument_parse_error, None);
  }

  #[test]
  fn should_emit_completed_tool_call() {
    let mut collector = StepCollector::default();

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
  fn partial_or_cancelled_calls_never_commit() {
    // Argument deltas the decoder never completed do not become a call.
    let (emitted, outcome) = collect(vec![tool_call_delta("call_1", "{\"doc_id\":"), done("tool_calls")]);
    assert!(emitted.is_empty());
    assert_eq!(
      outcome,
      Err(StepError::IncompleteToolCall {
        call_id: "call_1".to_string()
      })
    );

    // A failed round keeps the usage it already reported for settlement.
    let mut collector = StepCollector::default();
    collector
      .push(StreamEvent::Usage {
        usage: llm_adapter::core::CoreUsage {
          prompt_tokens: 12,
          total_tokens: 12,
          reported: true,
          ..Default::default()
        },
      })
      .unwrap();
    collector.push(tool_call_delta("call_1", "{}")).unwrap();
    collector
      .push(StreamEvent::Error {
        message: "boom".to_string(),
        code: None,
      })
      .unwrap_err();
    assert_eq!(collector.usage().map(|usage| usage.prompt_tokens), Some(12));
    assert!(collector.finish().is_err());

    // A repeated terminal report without usage keeps the reported usage and
    // the round still ends with one terminal event.
    let usage = llm_adapter::core::CoreUsage {
      prompt_tokens: 5,
      completion_tokens: 2,
      total_tokens: 7,
      reported: true,
      final_reported: true,
      ..Default::default()
    };
    let (emitted, outcome) = collect(vec![
      StreamEvent::Done {
        finish_reason: Some("stop".to_string()),
        usage: Some(usage.clone()),
      },
      StreamEvent::Done {
        finish_reason: None,
        usage: None,
      },
    ]);
    let outcome = outcome.unwrap();
    assert!(emitted.is_empty());
    assert_eq!(outcome.usage, Some(usage.clone()));
    assert_eq!(
      outcome.final_done,
      Some(ToolLoopEvent::Done {
        finish_reason: Some("stop".to_string()),
        usage: Some(usage),
      })
    );
  }

  #[test]
  fn stream_error_discards_half_streamed_tool_calls() {
    let mut collector = StepCollector::default();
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
      Err(StepError::StreamError {
        message: "boom".to_string(),
        code: None
      })
    );
  }

  #[test]
  fn stream_error_discards_completed_tool_calls_and_done() {
    let mut collector = StepCollector::default();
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
    let mut pipelines = vec![PreparedCandidate {
      source: None,
      pipeline: StreamPipeline::new(
        resolve_stream_middleware_chain(&["stream_event_normalize".to_string()]).unwrap(),
        MiddlewareConfig::default(),
      ),
    }];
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
        on_event(0, done("stop"))?;
        Ok::<_, String>(0)
      },
      || false,
      || "aborted".to_string(),
      |error| error.to_string(),
      |event| {
        emitted.push(event.clone());
        Ok(())
      },
      |_, _| {},
    )
    .unwrap();

    assert!(outcome.calls.is_empty());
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
    let mut pipelines = vec![PreparedCandidate {
      source: None,
      pipeline: StreamPipeline::new(Vec::new(), MiddlewareConfig::default()),
    }];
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
      |_, _| {},
    );

    assert_eq!(result, Err("aborted".to_string()));
  }

  #[test]
  fn prepared_round_cancelled_while_handling_the_flushed_tail_yields_no_outcome() {
    // The normalizer holds text until the round finishes, so the last event
    // the caller sees comes from the final flush.
    let mut pipelines = vec![PreparedCandidate {
      source: None,
      pipeline: StreamPipeline::new(
        resolve_stream_middleware_chain(&["stream_event_normalize".to_string()]).unwrap(),
        MiddlewareConfig::default(),
      ),
    }];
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
      |_, _| {},
    );

    assert_eq!(result, Err("aborted".to_string()));
  }

  #[test]
  fn prepared_round_checks_cancel_before_dispatch_and_after_settling() {
    // Cancelled before the round: nothing is dispatched.
    let mut candidates = vec![PreparedCandidate {
      source: None,
      pipeline: StreamPipeline::new(Vec::new(), MiddlewareConfig::default()),
    }];
    let mut dispatched = false;
    let result = run_prepared_stream_round_with_fallback(
      &mut candidates,
      |_| {
        dispatched = true;
        Ok::<_, String>(0)
      },
      || true,
      || "aborted".to_string(),
      |error| error.to_string(),
      |_| Ok(()),
      |_, _| {},
    );
    assert_eq!(result, Err("aborted".to_string()));
    assert!(!dispatched);

    // The host learns of the cancel while settling usage: no step.
    let cancelled = std::cell::Cell::new(false);
    let mut settled = 0;
    let result = run_prepared_stream_round_with_fallback(
      &mut candidates,
      |on_event| {
        on_event(
          0,
          StreamEvent::Usage {
            usage: llm_adapter::core::CoreUsage {
              total_tokens: 12,
              reported: true,
              ..Default::default()
            },
          },
        )?;
        on_event(
          0,
          StreamEvent::ToolCall {
            call_id: "call_1".to_string(),
            name: "doc_read".to_string(),
            arguments: json!({}),
            thought: None,
          },
        )?;
        on_event(0, done("tool_calls"))?;
        Ok::<_, String>(0)
      },
      || cancelled.get(),
      || "aborted".to_string(),
      |error| error.to_string(),
      |_| Ok(()),
      |_, _| {
        settled += 1;
        cancelled.set(true);
      },
    );
    assert_eq!(result, Err("aborted".to_string()));
    assert_eq!(settled, 1);
  }

  #[test]
  fn usage_that_was_never_reported_is_not_settled() {
    for (reported, expected) in [(false, 0), (true, 1)] {
      let mut candidates = vec![PreparedCandidate {
        source: None,
        pipeline: StreamPipeline::new(Vec::new(), MiddlewareConfig::default()),
      }];
      let mut settled = Vec::new();
      run_prepared_stream_round_with_fallback(
        &mut candidates,
        |on_event| {
          on_event(
            0,
            StreamEvent::Usage {
              usage: llm_adapter::core::CoreUsage {
                reported,
                ..Default::default()
              },
            },
          )?;
          on_event(0, done("stop"))?;
          Ok::<_, String>(0)
        },
        || false,
        || "aborted".to_string(),
        |error| error.to_string(),
        |_| Ok(()),
        |_, usage| settled.push(usage),
      )
      .unwrap();
      assert_eq!(settled.len(), expected, "reported={reported}");
    }
  }

  #[test]
  fn prepared_round_stream_error_yields_no_outcome() {
    let mut pipelines = vec![PreparedCandidate {
      source: None,
      pipeline: StreamPipeline::new(Vec::new(), MiddlewareConfig::default()),
    }];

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
      |_, _| {},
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
      timings: None,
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

  fn sse(frames: &[serde_json::Value]) -> String {
    frames.iter().map(|frame| format!("data: {frame}\n\n")).collect()
  }

  /// One line per assistant part, with the private state it carries.
  fn shape(message: &llm_adapter::core::CoreMessage) -> Vec<String> {
    message
      .content
      .iter()
      .map(|content| match content {
        llm_adapter::core::CoreContent::Text { text } => format!("text {text}"),
        llm_adapter::core::CoreContent::Reasoning {
          text,
          signature,
          id,
          redacted,
          origin,
        } => format!(
          "reasoning {text:?} sig={} id={} redacted={redacted} origin={origin:?}",
          signature.as_deref().unwrap_or("-"),
          id.as_deref().unwrap_or("-")
        ),
        llm_adapter::core::CoreContent::ToolCall { call_id, .. } => format!("call {call_id}"),
        other => format!("{other:?}"),
      })
      .collect()
  }

  fn assistant_from(events: Vec<StreamEvent>) -> llm_adapter::core::CoreMessage {
    let (_, outcome) = collect(events);
    outcome.unwrap().assistant
  }

  fn next_request(assistant: llm_adapter::core::CoreMessage) -> llm_adapter::core::CoreRequest {
    llm_adapter::core::CoreRequest {
      model: "m".to_string(),
      messages: vec![assistant],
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
    }
  }

  #[test]
  fn calls_keep_the_place_of_their_first_event() {
    use llm_adapter::{
      backend::BackendRequestLayer,
      protocol::gemini,
      stream::{parse_gemini_stream, parse_openai_chat_stream},
    };

    // Gemini announces both calls before the text around them arrives.
    let raw = sse(&[
      json!({"responseId":"g1","candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"read","args":{"path":"a"}}}]}}]}),
      json!({"candidates":[{"content":{"role":"model","parts":[{"text":"between","thoughtSignature":"gsig_between"}]}}]}),
      json!({"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"write","args":{"path":"b"}}},{"text":"after"}]},"finishReason":"STOP"}]}),
    ]);
    let assistant = assistant_from(parse_gemini_stream(&raw).unwrap());
    assert_eq!(
      shape(&assistant),
      vec![
        "call read_0",
        "text between",
        "reasoning \"\" sig=gsig_between id=- redacted=false origin=Some(GeminiPartSignature)",
        "call write_1",
        "text after",
      ]
    );
    let body = gemini::request::encode(
      &next_request(assistant),
      true,
      BackendRequestLayer::GeminiApi,
      "https://generativelanguage.googleapis.com/v1beta",
    );
    let parts = body["contents"][0]["parts"].as_array().unwrap();
    assert_eq!(parts.len(), 4, "{parts:#?}");
    assert_eq!(parts[0]["functionCall"]["name"], "read");
    assert_eq!(parts[1]["text"], "between");
    assert_eq!(parts[1]["thoughtSignature"], "gsig_between");
    assert_eq!(parts[2]["functionCall"]["name"], "write");
    assert_eq!(parts[3]["text"], "after");

    // Chat may only send the final tool call array: z stays before a.
    let raw = sse(&[
      json!({"id":"c1","model":"m","choices":[{"message":{"role":"assistant","tool_calls":[
        {"id":"call_z","type":"function","function":{"name":"read","arguments":"{\"path\":\"z\"}"}},
        {"id":"call_a","type":"function","function":{"name":"read","arguments":"{\"path\":\"a\"}"}}
      ]},"finish_reason":"tool_calls"}]}),
    ]) + "data: [DONE]\n\n";
    let assistant = assistant_from(parse_openai_chat_stream(&raw).unwrap());
    assert_eq!(shape(&assistant), vec!["call call_z", "call call_a"]);
  }

  #[test]
  fn ordered_parts_from_real_codecs() {
    use llm_adapter::{
      backend::BackendRequestLayer,
      protocol::{anthropic, gemini, openai},
      stream::{parse_anthropic_stream, parse_gemini_stream, parse_openai_responses_stream},
    };

    // Anthropic: two signed thinking blocks around text and a redacted block,
    // then two calls in z, a order.
    let anthropic_raw = sse(&[
      json!({"type":"message_start","message":{"id":"msg_1","model":"claude","usage":{"input_tokens":5,"output_tokens":0}}}),
      json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}),
      json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"think one"}}),
      json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_1"}}),
      json!({"type":"content_block_stop","index":0}),
      json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}),
      json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Reading."}}),
      json!({"type":"content_block_stop","index":1}),
      json!({"type":"content_block_start","index":2,"content_block":{"type":"redacted_thinking","data":"opaque"}}),
      json!({"type":"content_block_stop","index":2}),
      json!({"type":"content_block_start","index":3,"content_block":{"type":"thinking","thinking":""}}),
      json!({"type":"content_block_delta","index":3,"delta":{"type":"thinking_delta","thinking":"think two"}}),
      json!({"type":"content_block_delta","index":3,"delta":{"type":"signature_delta","signature":"sig_2"}}),
      json!({"type":"content_block_stop","index":3}),
      json!({"type":"content_block_start","index":4,"content_block":{"type":"tool_use","id":"toolu_z","name":"read","input":{}}}),
      json!({"type":"content_block_delta","index":4,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"z\"}"}}),
      json!({"type":"content_block_stop","index":4}),
      json!({"type":"content_block_start","index":5,"content_block":{"type":"tool_use","id":"toolu_a","name":"read","input":{}}}),
      json!({"type":"content_block_delta","index":5,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"a\"}"}}),
      json!({"type":"content_block_stop","index":5}),
      json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}),
      json!({"type":"message_stop"}),
    ]);
    let assistant = assistant_from(parse_anthropic_stream(&anthropic_raw).unwrap());
    assert_eq!(
      shape(&assistant),
      vec![
        "reasoning \"think one\" sig=sig_1 id=- redacted=false origin=Some(Anthropic)",
        "text Reading.",
        "reasoning \"\" sig=opaque id=- redacted=true origin=Some(Anthropic)",
        "reasoning \"think two\" sig=sig_2 id=- redacted=false origin=Some(Anthropic)",
        "call toolu_z",
        "call toolu_a",
      ]
    );
    let body = anthropic::request::encode(&next_request(assistant), true);
    let kinds: Vec<_> = body["messages"][0]["content"]
      .as_array()
      .unwrap()
      .iter()
      .map(|block| block["type"].as_str().unwrap().to_string())
      .collect();
    assert_eq!(
      kinds,
      [
        "thinking",
        "text",
        "redacted_thinking",
        "thinking",
        "tool_use",
        "tool_use"
      ]
    );
    assert_eq!(body["messages"][0]["content"][3]["signature"], "sig_2");
    assert_eq!(body["messages"][0]["content"][4]["id"], "toolu_z");

    // Responses: summary text closed by its item, text, two calls.
    let responses_raw = sse(&[
      json!({"type":"response.created","response":{"id":"resp_1","model":"gpt","status":"in_progress"}}),
      json!({"type":"response.reasoning_summary_text.delta","item_id":"rs_1","summary_index":0,"delta":"plan"}),
      json!({"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"plan"}],"encrypted_content":"enc_1"}}),
      json!({"type":"response.output_text.delta","delta":"Reading."}),
      json!({"type":"response.output_item.added","output_index":2,"item":{"type":"function_call","id":"fc_z","call_id":"call_z","name":"read","arguments":""}}),
      json!({"type":"response.function_call_arguments.delta","item_id":"fc_z","output_index":2,"delta":"{\"path\":\"z\"}"}),
      json!({"type":"response.output_item.done","output_index":2,"item":{"type":"function_call","id":"fc_z","call_id":"call_z","name":"read","arguments":"{\"path\":\"z\"}"}}),
      json!({"type":"response.output_item.added","output_index":3,"item":{"type":"function_call","id":"fc_a","call_id":"call_a","name":"read","arguments":""}}),
      json!({"type":"response.function_call_arguments.delta","item_id":"fc_a","output_index":3,"delta":"{\"path\":\"a\"}"}),
      json!({"type":"response.output_item.done","output_index":3,"item":{"type":"function_call","id":"fc_a","call_id":"call_a","name":"read","arguments":"{\"path\":\"a\"}"}}),
      json!({"type":"response.completed","response":{"id":"resp_1","status":"completed","usage":{"input_tokens":5,"output_tokens":9,"total_tokens":14}}}),
    ]);
    let assistant = assistant_from(parse_openai_responses_stream(&responses_raw).unwrap());
    assert_eq!(
      shape(&assistant),
      vec![
        "reasoning \"plan\" sig=enc_1 id=rs_1 redacted=false origin=Some(OpenaiResponses)",
        "text Reading.",
        "call call_z",
        "call call_a",
      ]
    );
    let body = openai::responses::request::encode(&next_request(assistant), true).unwrap();
    let kinds: Vec<_> = body["input"]
      .as_array()
      .unwrap()
      .iter()
      .map(|item| {
        item["type"]
          .as_str()
          .map(ToString::to_string)
          .unwrap_or_else(|| format!("message {}", item["content"]))
      })
      .collect();
    assert_eq!(
      kinds,
      ["reasoning", "message \"Reading.\"", "function_call", "function_call"]
    );
    assert_eq!(body["input"][2]["call_id"], "call_z");

    // Gemini: a signed thought, signed text, two parallel calls across frames,
    // the first one signed.
    let gemini_raw = sse(&[
      json!({"responseId":"g1","modelVersion":"gemini","candidates":[{"content":{"role":"model","parts":[{"text":"think","thought":true,"thoughtSignature":"gsig_t"}]}}]}),
      json!({"candidates":[{"content":{"role":"model","parts":[{"text":"Reading.","thoughtSignature":"gsig_text"}]}}]}),
      json!({"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"read","args":{"path":"z"}},"thoughtSignature":"gsig_call"}]}}]}),
      json!({"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"read","args":{"path":"a"}}}]},"finishReason":"STOP"}]}),
    ]);
    let assistant = assistant_from(parse_gemini_stream(&gemini_raw).unwrap());
    assert_eq!(
      shape(&assistant),
      vec![
        "reasoning \"think\" sig=gsig_t id=- redacted=false origin=Some(GeminiThought)",
        "text Reading.",
        "reasoning \"\" sig=gsig_text id=- redacted=false origin=Some(GeminiPartSignature)",
        "call read_0",
        "reasoning \"\" sig=gsig_call id=- redacted=false origin=Some(GeminiPartSignature)",
        "call read_1",
      ]
    );
    let body = gemini::request::encode(
      &next_request(assistant),
      true,
      BackendRequestLayer::GeminiApi,
      "https://generativelanguage.googleapis.com/v1beta",
    );
    let parts = body["contents"][0]["parts"].as_array().unwrap();
    assert_eq!(parts.len(), 4, "{parts:#?}");
    assert_eq!(parts[0]["thoughtSignature"], "gsig_t");
    assert_eq!(parts[1]["text"], "Reading.");
    assert_eq!(parts[1]["thoughtSignature"], "gsig_text");
    assert_eq!(parts[2]["functionCall"]["args"]["path"], "z");
    assert_eq!(parts[2]["thoughtSignature"], "gsig_call");
    assert_eq!(parts[3]["functionCall"]["args"]["path"], "a");
    assert!(parts[3].get("thoughtSignature").is_none());
  }

  #[test]
  fn private_blocks_stay_out_of_public_events() {
    use llm_adapter::core::ReasoningOrigin;

    let signature =
      |value: &str, id: Option<&str>, redacted: bool, origin: ReasoningOrigin| StreamEvent::ReasoningSignature {
        signature: Some(value.to_string()),
        id: id.map(ToString::to_string),
        redacted,
        origin: Some(origin),
      };
    let (emitted, outcome) = collect(vec![
      StreamEvent::ReasoningDelta {
        text: "visible plan".to_string(),
      },
      signature("PRIVATE_SIGNATURE", None, false, ReasoningOrigin::Anthropic),
      signature("PRIVATE_REDACTED", None, true, ReasoningOrigin::Anthropic),
      signature(
        "PRIVATE_CIPHERTEXT",
        Some("PRIVATE_ITEM_ID"),
        false,
        ReasoningOrigin::OpenaiResponses,
      ),
      StreamEvent::TextDelta {
        text: "visible text".to_string(),
      },
      signature(
        "PRIVATE_PART_SIGNATURE",
        None,
        false,
        ReasoningOrigin::GeminiPartSignature,
      ),
      StreamEvent::ToolCall {
        call_id: "call_1".to_string(),
        name: "doc_read".to_string(),
        arguments: json!({}),
        thought: Some("VISIBLE_THOUGHT".to_string()),
      },
      done("tool_calls"),
    ]);
    let outcome = outcome.unwrap();
    let public = serde_json::to_string(&emitted).unwrap() + &serde_json::to_string(&outcome.final_done).unwrap();
    let private = serde_json::to_string(&outcome.assistant).unwrap();
    for marker in [
      "PRIVATE_SIGNATURE",
      "PRIVATE_REDACTED",
      "PRIVATE_CIPHERTEXT",
      "PRIVATE_ITEM_ID",
      "PRIVATE_PART_SIGNATURE",
    ] {
      assert!(!public.contains(marker), "{marker} leaked: {public}");
      assert!(private.contains(marker), "{marker} lost");
    }
    // The 0.4 events already showed the tool thought: it stays where it was.
    assert!(public.contains("VISIBLE_THOUGHT"));
    assert!(public.contains("visible plan") && public.contains("visible text"));
  }

  #[cfg(feature = "schema")]
  #[test]
  fn public_event_schema_has_no_private_fields() {
    let schema = serde_json::to_string(&schemars::schema_for!(crate::ToolLoopEvent)).unwrap();
    for field in ["signature", "redacted", "origin", "encrypted_content"] {
      assert!(!schema.contains(field), "{field} in {schema}");
    }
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

  #[test]
  fn responses_tool_call_deltas_before_call_id_complete_in_step_collector() {
    let raw = sse(&[
      json!({"type":"response.created","response":{"id":"resp_drift","model":"vf","status":"in_progress"}}),
      json!({"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"delta":"{\"path\":"}),
      json!({"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"delta":"\"a.txt\"}"}),
      json!({"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read","arguments":"{\"path\":\"a.txt\"}"}}),
      json!({"type":"response.completed","response":{"id":"resp_drift","model":"vf","status":"completed","usage":{"input_tokens":3,"output_tokens":2,"total_tokens":5}}}),
    ]);
    let events = llm_adapter::stream::parse_openai_responses_stream(&raw).unwrap();
    let (_, outcome) = collect(events);
    let outcome = outcome.expect("deltas before authoritative call_id must not leave an orphan call");
    assert_eq!(outcome.calls.len(), 1);
    assert_eq!(outcome.calls[0].id, "call_1");
    assert_eq!(outcome.calls[0].name, "read");
    assert_eq!(outcome.calls[0].args, json!({"path": "a.txt"}));
  }

  #[test]
  fn place_signature_matches_origin_alongside_id() {
    use llm_adapter::core::ReasoningOrigin;

    let (_, outcome) = collect(vec![
      StreamEvent::ReasoningSignature {
        signature: None,
        id: Some("shared_1".to_string()),
        redacted: false,
        origin: Some(ReasoningOrigin::OpenaiResponses),
      },
      StreamEvent::ReasoningSignature {
        signature: Some("anth_sig".to_string()),
        id: Some("shared_1".to_string()),
        redacted: false,
        origin: Some(ReasoningOrigin::Anthropic),
      },
      StreamEvent::ReasoningSignature {
        signature: Some("enc_resp".to_string()),
        id: Some("shared_1".to_string()),
        redacted: false,
        origin: Some(ReasoningOrigin::OpenaiResponses),
      },
      done("stop"),
    ]);
    let assistant = outcome.unwrap().assistant;
    assert_eq!(
      shape(&assistant),
      vec![
        "reasoning \"\" sig=enc_resp id=shared_1 redacted=false origin=Some(OpenaiResponses)",
        "reasoning \"\" sig=anth_sig id=shared_1 redacted=false origin=Some(Anthropic)",
      ]
    );
  }

  #[test]
  fn finish_strips_id_only_reasoning_and_keeps_two_phase_ciphertext() {
    use llm_adapter::core::ReasoningOrigin;

    // Two-phase late ciphertext stays in place with id + signature.
    let (_, outcome) = collect(vec![
      StreamEvent::ReasoningDelta {
        text: "plan".to_string(),
      },
      StreamEvent::ReasoningSignature {
        signature: None,
        id: Some("rs_1".to_string()),
        redacted: false,
        origin: Some(ReasoningOrigin::OpenaiResponses),
      },
      StreamEvent::TextDelta { text: "hi".to_string() },
      StreamEvent::ReasoningSignature {
        signature: Some("enc_1".to_string()),
        id: Some("rs_1".to_string()),
        redacted: false,
        origin: Some(ReasoningOrigin::OpenaiResponses),
      },
      done("stop"),
    ]);
    assert_eq!(
      shape(&outcome.unwrap().assistant),
      vec![
        "reasoning \"plan\" sig=enc_1 id=rs_1 redacted=false origin=Some(OpenaiResponses)",
        "text hi",
      ]
    );

    // Text with id-only reasoning (no ciphertext) drops id and origin.
    let (_, outcome) = collect(vec![
      StreamEvent::ReasoningDelta {
        text: "plan".to_string(),
      },
      StreamEvent::ReasoningSignature {
        signature: None,
        id: Some("rs_only".to_string()),
        redacted: false,
        origin: Some(ReasoningOrigin::OpenaiResponses),
      },
      done("stop"),
    ]);
    assert_eq!(
      shape(&outcome.unwrap().assistant),
      vec!["reasoning \"plan\" sig=- id=- redacted=false origin=None"]
    );

    // Empty id-only reasoning (no text, not redacted, no ciphertext) is
    // removed.
    let (_, outcome) = collect(vec![
      StreamEvent::ReasoningSignature {
        signature: None,
        id: Some("rs_empty".to_string()),
        redacted: false,
        origin: Some(ReasoningOrigin::OpenaiResponses),
      },
      StreamEvent::TextDelta { text: "ok".to_string() },
      done("stop"),
    ]);
    assert_eq!(shape(&outcome.unwrap().assistant), vec!["text ok"]);
  }

  #[test]
  fn usage_merge_preserves_optional_fields_across_reports() {
    use llm_adapter::core::{CoreTimings, CoreUsage};

    let timings = CoreTimings {
      prefill_tok_s: Some(120.0),
      decode_tok_s: Some(45.0),
      ..Default::default()
    };
    let (_, outcome) = collect(vec![
      StreamEvent::Usage {
        usage: CoreUsage {
          prompt_tokens: 10,
          completion_tokens: 5,
          total_tokens: 15,
          cached_tokens: Some(4),
          cache_write_tokens: Some(2),
          reasoning_tokens: Some(3),
          timings: Some(timings.clone()),
          reported: true,
          final_reported: false,
        },
      },
      StreamEvent::Done {
        finish_reason: Some("stop".to_string()),
        usage: Some(CoreUsage {
          prompt_tokens: 10,
          completion_tokens: 8,
          total_tokens: 18,
          cached_tokens: None,
          cache_write_tokens: None,
          reasoning_tokens: None,
          timings: None,
          reported: true,
          final_reported: true,
        }),
      },
    ]);
    let usage = outcome.unwrap().usage.expect("usage should be present");
    assert_eq!(usage.prompt_tokens, 10);
    assert_eq!(usage.completion_tokens, 8);
    assert_eq!(usage.total_tokens, 18);
    assert_eq!(usage.cached_tokens, Some(4));
    assert_eq!(usage.cache_write_tokens, Some(2));
    assert_eq!(usage.reasoning_tokens, Some(3));
    assert_eq!(usage.timings, Some(timings));
    assert!(usage.reported);
    assert!(usage.final_reported);
  }

  #[test]
  fn usage_merge_preserves_nonzero_counts_and_merges_timings_per_field() {
    use llm_adapter::core::{CoreTimings, CoreUsage};

    let (_, outcome) = collect(vec![
      StreamEvent::Usage {
        usage: CoreUsage {
          prompt_tokens: 40,
          completion_tokens: 0,
          total_tokens: 40,
          cached_tokens: Some(12),
          timings: Some(CoreTimings {
            prefill_ms: Some(12.0),
            ..Default::default()
          }),
          reported: true,
          final_reported: false,
          ..Default::default()
        },
      },
      StreamEvent::Done {
        finish_reason: Some("stop".to_string()),
        usage: Some(CoreUsage {
          prompt_tokens: 0,
          completion_tokens: 15,
          total_tokens: 15,
          timings: Some(CoreTimings {
            decode_ms: Some(30.0),
            ..Default::default()
          }),
          reported: true,
          final_reported: true,
          ..Default::default()
        }),
      },
    ]);
    let usage = outcome.unwrap().usage.expect("usage should be present");
    assert_eq!(usage.prompt_tokens, 40);
    assert_eq!(usage.completion_tokens, 15);
    assert_eq!(usage.total_tokens, 55);
    assert_eq!(usage.cached_tokens, Some(12));
    assert_eq!(
      usage.timings,
      Some(CoreTimings {
        prefill_ms: Some(12.0),
        decode_ms: Some(30.0),
        ..Default::default()
      })
    );
    assert!(usage.reported);
    assert!(usage.final_reported);
  }
}
