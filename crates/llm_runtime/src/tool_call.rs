use std::collections::BTreeMap;

use serde_json::Value;

use crate::AccumulatedToolCall;

#[derive(Debug, Clone, Default, PartialEq)]
struct ToolCallState {
  name: Option<String>,
  arguments_text: String,
}

#[derive(Debug, Default)]
pub(crate) struct ToolCallAccumulator {
  states: BTreeMap<String, ToolCallState>,
}

impl ToolCallAccumulator {
  pub(crate) fn feed_delta(&mut self, call_id: String, name: Option<String>, arguments_delta: String) {
    let state = self.states.entry(call_id).or_default();
    if let Some(name) = name {
      state.name = Some(name);
    }
    state.arguments_text.push_str(&arguments_delta);
  }

  pub(crate) fn complete(
    &mut self,
    call_id: String,
    name: String,
    arguments: Value,
    thought: Option<String>,
  ) -> AccumulatedToolCall {
    let state = self.states.remove(&call_id);
    let (args, raw_arguments_text, argument_parse_error) = if let Some(raw_arguments_text) = state
      .as_ref()
      .map(|state| state.arguments_text.clone())
      .filter(|text| !text.is_empty())
    {
      parse_arguments_value(arguments, Some(raw_arguments_text))
    } else {
      parse_arguments_value(arguments, None)
    };

    AccumulatedToolCall {
      id: call_id,
      name: if name.is_empty() {
        state.and_then(|state| state.name).unwrap_or_default()
      } else {
        name
      },
      args,
      raw_arguments_text,
      argument_parse_error,
      thought,
    }
  }

  /// A call that so far has only argument deltas, never a completed call.
  pub(crate) fn pending_call_id(&self) -> Option<&str> {
    self.states.keys().next().map(String::as_str)
  }
}

fn parse_arguments_value(
  arguments: Value,
  raw_arguments_text: Option<String>,
) -> (Value, Option<String>, Option<String>) {
  if arguments.is_object() {
    return (arguments, raw_arguments_text, None);
  }

  (
    Value::Object(Default::default()),
    raw_arguments_text,
    Some("Tool arguments must be a JSON object".to_string()),
  )
}

#[cfg(test)]
mod tests {
  use serde_json::json;

  use super::ToolCallAccumulator;
  use crate::AccumulatedToolCall;

  #[test]
  fn should_merge_delta_and_complete() {
    let mut accumulator = ToolCallAccumulator::default();

    accumulator.feed_delta(
      "call_1".to_string(),
      Some("doc_read".to_string()),
      "{\"doc_id\":\"a1\"}".to_string(),
    );

    let call = accumulator.complete(
      "call_1".to_string(),
      "doc_read".to_string(),
      json!({ "doc_id": "a1" }),
      Some("need context".to_string()),
    );

    assert_eq!(
      call,
      AccumulatedToolCall {
        id: "call_1".to_string(),
        name: "doc_read".to_string(),
        args: json!({ "doc_id": "a1" }),
        raw_arguments_text: Some("{\"doc_id\":\"a1\"}".to_string()),
        argument_parse_error: None,
        thought: Some("need context".to_string()),
      }
    );
  }

  #[test]
  fn should_report_calls_that_never_completed() {
    let mut accumulator = ToolCallAccumulator::default();

    accumulator.feed_delta(
      "call_1".to_string(),
      Some("doc_read".to_string()),
      "{\"doc_id\":".to_string(),
    );
    assert_eq!(accumulator.pending_call_id(), Some("call_1"));

    accumulator.complete(
      "call_1".to_string(),
      "doc_read".to_string(),
      json!({ "doc_id": "a1" }),
      None,
    );
    assert_eq!(accumulator.pending_call_id(), None);
  }
}
