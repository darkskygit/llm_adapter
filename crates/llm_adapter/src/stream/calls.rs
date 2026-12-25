//! Tool call assembly shared by the stream parsers.
//!
//! A parser keeps one [`WireCall`] per logical call at its protocol position
//! (a Chat `tool_calls` index, a Responses output item, an Anthropic content
//! block, a Gemini function call) with its arguments exactly as the wire
//! stated them. Completion events, final snapshots and the terminal flush all
//! leave through [`CallAssembly::publish`], which checks the batch with the
//! shared rule before any `ToolCall` is emitted.

use serde_json::{Map, Value};

use super::super::{
  core::{CoreUsage, StreamEvent},
  protocol::{ToolBatchError, check_tool_batch},
  utils::{parse_json_string, stringify_json},
};

/// A call's arguments as the wire stated them so far.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) enum WireArguments {
  /// Nothing stated: the call takes no arguments.
  #[default]
  Unstated,
  /// An explicit JSON `null`.
  Null,
  /// Text: streamed fragments, or a complete text.
  Text(String),
  /// A complete JSON value that is neither text nor `null`.
  Value(Value),
}

impl WireArguments {
  /// A complete statement of the arguments, replacing what came before.
  pub(super) fn stated(value: &Value) -> Self {
    match value {
      Value::Null => Self::Null,
      Value::String(text) => Self::Text(text.clone()),
      other => Self::Value(other.clone()),
    }
  }

  /// Appends a streamed fragment; fragments replace a stated placeholder.
  pub(super) fn append(&mut self, fragment: &str) {
    if fragment.is_empty() {
      return;
    }
    match self {
      Self::Text(text) => text.push_str(fragment),
      other => *other = Self::Text(fragment.to_string()),
    }
  }

  /// The decoded arguments. An explicit `null`, as text or as JSON, stays
  /// `null` so the batch check sees it.
  pub(super) fn decode(&self) -> Value {
    match self {
      Self::Unstated => Value::Object(Map::new()),
      Self::Null => Value::Null,
      Self::Text(text) if text.is_empty() => Value::Object(Map::new()),
      Self::Text(text) => parse_json_string(text),
      Self::Value(value) => value.clone(),
    }
  }

  /// The arguments as text, for streaming the difference between snapshots.
  pub(super) fn text(&self) -> String {
    match self {
      Self::Unstated => String::new(),
      Self::Null => "null".to_string(),
      Self::Text(text) => text.clone(),
      Self::Value(value) => stringify_json(value),
    }
  }
}

/// One logical tool call at its protocol position.
#[derive(Debug, Clone, Default)]
pub(super) struct WireCall {
  pub(super) call_id: String,
  pub(super) name: Option<String>,
  pub(super) arguments: WireArguments,
  pub(super) thought: Option<String>,
  /// An event published right after the call, such as its thought signature.
  pub(super) follow_up: Option<StreamEvent>,
  published: bool,
}

impl WireCall {
  pub(super) fn is_published(&self) -> bool {
    self.published
  }
}

/// The tool calls of one response in first-seen order, and the only way they
/// leave a parser.
#[derive(Debug, Default)]
pub(super) struct CallAssembly {
  calls: Vec<WireCall>,
  /// Why the batch can not run. The stream still reads usage to its end, then
  /// ends with this error instead of `Done`.
  rejected: Option<ToolBatchError>,
}

impl CallAssembly {
  /// Adds a call at a new position and returns its slot.
  pub(super) fn add(&mut self, call_id: String) -> usize {
    self.calls.push(WireCall {
      call_id,
      ..WireCall::default()
    });
    self.calls.len() - 1
  }

  pub(super) fn get(&self, slot: usize) -> &WireCall {
    &self.calls[slot]
  }

  pub(super) fn get_mut(&mut self, slot: usize) -> &mut WireCall {
    &mut self.calls[slot]
  }

  /// States the call at `slot` again, with the name and arguments the wire
  /// gives this time. It is the same call while it keeps its name and, once
  /// published, its arguments; otherwise it is another call under the same
  /// id, which the batch check rejects. Returns the slot holding the
  /// statement.
  pub(super) fn restate(&mut self, slot: usize, name: Option<&str>, arguments: Option<WireArguments>) -> usize {
    let call = &self.calls[slot];
    let renamed = matches!((call.name.as_deref(), name), (Some(known), Some(name)) if known != name);
    let changed = call.published
      && arguments
        .as_ref()
        .is_some_and(|arguments| arguments.decode() != call.arguments.decode());
    let slot = if renamed || changed {
      let call_id = call.call_id.clone();
      self.add(call_id)
    } else {
      slot
    };
    let call = &mut self.calls[slot];
    if !call.published {
      if let Some(name) = name {
        call.name = Some(name.to_string());
      }
      if let Some(arguments) = arguments {
        call.arguments = arguments;
      }
    }
    slot
  }

  /// The first slot whose call matches.
  pub(super) fn find(&self, matches: impl Fn(&WireCall) -> bool) -> Option<usize> {
    self.calls.iter().position(matches)
  }

  pub(super) fn len(&self) -> usize {
    self.calls.len()
  }

  pub(super) fn is_empty(&self) -> bool {
    self.calls.is_empty()
  }

  pub(super) fn is_rejected(&self) -> bool {
    self.rejected.is_some()
  }

  /// Publishes the calls at `slots` that are named and not yet published, with
  /// every other statement of their ids, in first-seen order. They are
  /// checked together with every call published before as one batch; a batch
  /// that fails publishes nothing and becomes the stream's terminal error.
  pub(super) fn publish(&mut self, slots: impl IntoIterator<Item = usize>, events: &mut Vec<StreamEvent>) {
    if self.rejected.is_some() {
      return;
    }
    let mut ready: Vec<usize> = slots
      .into_iter()
      .filter(|slot| {
        self
          .calls
          .get(*slot)
          .is_some_and(|call| !call.published && call.name.is_some())
      })
      .collect();
    if ready.is_empty() {
      return;
    }
    // A call is checked with every other statement of its id.
    let ids: Vec<String> = ready.iter().map(|slot| self.calls[*slot].call_id.clone()).collect();
    ready.extend(
      self
        .calls
        .iter()
        .enumerate()
        .filter(|(_, call)| !call.published && call.name.is_some() && ids.contains(&call.call_id))
        .map(|(slot, _)| slot),
    );
    ready.sort_unstable();
    ready.dedup();

    let batch: Vec<(usize, Value)> = self
      .calls
      .iter()
      .enumerate()
      .filter(|(slot, call)| call.published || ready.contains(slot))
      .map(|(slot, call)| (slot, call.arguments.decode()))
      .collect();
    if let Err(error) = check_tool_batch(
      batch
        .iter()
        .map(|(slot, arguments)| (self.calls[*slot].call_id.as_str(), arguments)),
    ) {
      self.rejected = Some(error);
      return;
    }

    for (slot, arguments) in batch {
      if !ready.contains(&slot) {
        continue;
      }
      let call = &mut self.calls[slot];
      events.push(StreamEvent::ToolCall {
        call_id: call.call_id.clone(),
        name: call.name.clone().unwrap_or_default(),
        arguments,
        thought: call.thought.clone(),
      });
      if let Some(follow_up) = call.follow_up.take() {
        events.push(follow_up);
      }
      call.published = true;
    }
  }

  /// Publishes every call still waiting.
  pub(super) fn publish_all(&mut self, events: &mut Vec<StreamEvent>) {
    self.publish(0..self.calls.len(), events);
  }

  /// Ends a rejected stream: the usage seen so far, then the rejection as its
  /// single terminal error, and no `Done`. Returns whether it did.
  pub(super) fn end_rejected(&self, events: &mut Vec<StreamEvent>, usage: Option<&CoreUsage>) -> bool {
    let Some(error) = &self.rejected else {
      return false;
    };
    if let Some(usage) = usage {
      events.push(StreamEvent::Usage {
        usage: usage.clone().into_final(),
      });
    }
    events.push(StreamEvent::Error {
      message: error.to_string(),
      code: Some(error.code().to_string()),
    });
    true
  }
}
