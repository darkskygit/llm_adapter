#[cfg(feature = "schema")]
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::chat::{CoreUsage, ReasoningOrigin};

/// One event of a decoded model stream.
///
/// Events follow the wire order. A tool call takes its place in the message at
/// its first event (`ToolCallDelta` or `ToolCall`); its `ToolCall` only
/// confirms the arguments are complete and never moves it. Each call id
/// completes at most once per stream, and every stream ends with exactly one
/// `Done` or `Error`. Tool calls that could not run as a batch (two calls
/// sharing an id, or a call with `null` arguments) end the stream with an
/// `Error` coded `duplicate_tool_call` or `invalid_tool_arguments`, after the
/// usage it reported.
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
  MessageStart {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
  },
  TextDelta {
    text: String,
  },
  ReasoningDelta {
    text: String,
  },
  /// Opaque continuation state for the content streamed immediately before
  /// it: it closes the reasoning block built from the preceding
  /// `ReasoningDelta`s, or, with no pending reasoning text (a redacted block or
  /// a Gemini signature on a text/function-call part), stands for an
  /// empty-text reasoning block placed right after the preceding content. Map
  /// it to `CoreContent::Reasoning` and send it back on the next turn.
  ReasoningSignature {
    /// The opaque state itself. `None` when the provider only identified the
    /// block (an OpenAI Responses reasoning item without `encrypted_content`);
    /// a later event with the same `id` and a signature completes that block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    signature: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    redacted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    origin: Option<ReasoningOrigin>,
  },
  RefusalDelta {
    text: String,
  },
  ToolCallDelta {
    call_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    arguments_delta: String,
  },
  ToolCall {
    call_id: String,
    name: String,
    arguments: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    thought: Option<String>,
  },
  ToolResult {
    call_id: String,
    output: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    is_error: Option<bool>,
  },
  Citation {
    index: usize,
    url: String,
  },
  Usage {
    usage: CoreUsage,
  },
  Done {
    #[serde(skip_serializing_if = "Option::is_none")]
    finish_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<CoreUsage>,
  },
  Error {
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    code: Option<String>,
  },
}

#[cfg(test)]
mod tests {
  use serde_json::json;

  use super::*;

  #[test]
  fn should_serialize_stream_event_with_usage() {
    let event = StreamEvent::Done {
      finish_reason: Some("stop".to_string()),
      usage: Some(CoreUsage {
        prompt_tokens: 100,
        completion_tokens: 20,
        total_tokens: 120,
        cached_tokens: Some(12),
        reported: true,
        final_reported: true,
        cache_write_tokens: None,
        reasoning_tokens: None,
        timings: None,
      }),
    };

    let value = serde_json::to_value(&event).unwrap();
    assert_eq!(
      value,
      json!({
        "type": "done",
        "finish_reason": "stop",
        "usage": {
          "prompt_tokens": 100,
          "completion_tokens": 20,
          "total_tokens": 120,
          "cached_tokens": 12,
          "final_reported": true
        }
      })
    );
  }
}
