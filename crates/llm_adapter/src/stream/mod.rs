use thiserror::Error;

mod encode;
mod parse;
mod sse;

pub use encode::{
  AnthropicStreamEncoder, IncrementalSseEncoder, OpenaiChatStreamEncoder, OpenaiResponsesStreamEncoder,
  StreamEncodingTarget, encode_anthropic_stream, encode_openai_chat_stream, encode_openai_responses_stream,
};
pub use parse::{
  AnthropicStreamParser, GeminiStreamParser, OpenaiChatStreamParser, OpenaiResponsesStreamParser,
  parse_anthropic_stream, parse_gemini_stream, parse_openai_chat_stream, parse_openai_responses_stream,
};
pub use sse::{SseFrameDecoder, encode_sse_frame, parse_sse_frames};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseFrame {
  pub event: Option<String>,
  pub data: String,
}

#[derive(Debug, Error)]
pub enum StreamParseError {
  #[error("invalid json in {context}: {source}")]
  InvalidJson {
    context: &'static str,
    #[source]
    source: serde_json::Error,
  },
}

#[cfg(test)]
mod tests {
  use serde_json::{Value, json};

  use super::{super::core::StreamEvent, *};

  fn sample_chat_stream() -> String {
    let mut out = String::new();
    let chunk1 = json!({
      "id": "chat_1",
      "object": "chat.completion.chunk",
      "model": "gpt-4.1",
      "choices": [{
        "index": 0,
        "delta": {
          "role": "assistant",
          "content": "Hello ",
          "tool_calls": [{
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {
              "name": "doc_read",
              "arguments": "{\"docId\":\""
            }
          }]
        },
        "finish_reason": Value::Null
      }]
    });
    out.push_str("data: ");
    out.push_str(&serde_json::to_string(&chunk1).unwrap());
    out.push_str("\n\n");

    let chunk2 = json!({
      "id": "chat_1",
      "object": "chat.completion.chunk",
      "model": "gpt-4.1",
      "citations": ["https://affine.pro"],
      "choices": [{
        "index": 0,
        "delta": {
          "content": "world",
          "tool_calls": [{
            "index": 0,
            "function": {
              "arguments": "a1\"}"
            }
          }]
        },
        "finish_reason": "tool_calls"
      }],
      "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15
      }
    });
    out.push_str("data: ");
    out.push_str(&serde_json::to_string(&chunk2).unwrap());
    out.push_str("\n\n");

    out.push_str("data: [DONE]\n\n");
    out
  }

  fn sample_chat_stream_with_legacy_function_call() -> String {
    let mut out = String::new();
    let chunk1 = json!({
      "id": "chat_legacy",
      "object": "chat.completion.chunk",
      "model": "moonshot-v1",
      "choices": [{
        "index": 0,
        "delta": {
          "role": "assistant",
          "function_call": {
            "name": "get_weather",
            "arguments": "{\"location\":\"Tok"
          }
        },
        "finish_reason": Value::Null
      }]
    });
    out.push_str("data: ");
    out.push_str(&serde_json::to_string(&chunk1).unwrap());
    out.push_str("\n\n");

    let chunk2 = json!({
      "id": "chat_legacy",
      "object": "chat.completion.chunk",
      "model": "moonshot-v1",
      "choices": [{
        "index": 0,
        "delta": {
          "function_call": {
            "arguments": "yo\",\"unit\":\"c\"}"
          }
        },
        "finish_reason": "tool_calls"
      }]
    });
    out.push_str("data: ");
    out.push_str(&serde_json::to_string(&chunk2).unwrap());
    out.push_str("\n\n");
    out.push_str("data: [DONE]\n\n");
    out
  }

  fn sample_chat_stream_with_message_tool_calls() -> String {
    let mut out = String::new();
    let chunk = json!({
      "id": "chat_snapshot",
      "object": "chat.completion.chunk",
      "model": "minimax-v1",
      "choices": [{
        "index": 0,
        "message": {
          "role": "assistant",
          "tool_calls": [{
            "id": "call_snapshot_1",
            "type": "function",
            "function": {
              "name": "get_weather",
              "arguments": "{\"location\":\"Tokyo\",\"unit\":\"c\"}"
            }
          }]
        },
        "finish_reason": "tool_calls"
      }]
    });
    out.push_str("data: ");
    out.push_str(&serde_json::to_string(&chunk).unwrap());
    out.push_str("\n\n");
    out.push_str("data: [DONE]\n\n");
    out
  }

  fn sample_gemini_stream() -> String {
    let mut out = String::new();
    let chunk1 = json!({
      "responseId": "gem_stream_1",
      "modelVersion": "gemini-2.5-flash",
      "candidates": [{
        "content": {
          "parts": [
            { "text": "Hel" }
          ]
        }
      }]
    });
    out.push_str("data: ");
    out.push_str(&serde_json::to_string(&chunk1).unwrap());
    out.push_str("\n\n");

    let chunk2 = json!({
      "responseId": "gem_stream_1",
      "modelVersion": "gemini-2.5-flash",
      "candidates": [{
        "content": {
          "parts": [
            { "text": "Hello" },
            { "text": "draft", "thought": true },
            { "functionCall": { "name": "doc_read", "args": { "docId": "a1" } } }
          ]
        },
        "finishReason": "FINISH_REASON_STOP",
        "citationMetadata": {
          "citationSources": [{ "uri": "https://example.com/source" }]
        }
      }],
      "usageMetadata": {
        "promptTokenCount": 8,
        "candidatesTokenCount": 2,
        "totalTokenCount": 10
      }
    });
    out.push_str("data: ");
    out.push_str(&serde_json::to_string(&chunk2).unwrap());
    out.push_str("\n\n");
    out.push_str("data: [DONE]\n\n");
    out
  }

  fn event_index(frames: &[SseFrame], name: &str) -> usize {
    frames
      .iter()
      .position(|frame| frame.event.as_deref() == Some(name))
      .unwrap_or_else(|| panic!("missing event `{name}`"))
  }

  #[test]
  fn should_parse_sse_frames() {
    let raw = "event: ping\ndata: 1\n\ndata: [DONE]\n\n";
    let frames = parse_sse_frames(raw);

    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0].event.as_deref(), Some("ping"));
    assert_eq!(frames[0].data, "1");
    assert_eq!(frames[1].data, "[DONE]");
  }

  #[test]
  fn should_parse_openai_chat_stream_with_tool_calls() {
    let parsed = parse_openai_chat_stream(&sample_chat_stream()).unwrap();

    assert!(
      parsed
        .iter()
        .any(|event| matches!(event, StreamEvent::TextDelta { text } if text == "Hello "))
    );
    assert!(
      parsed
        .iter()
        .any(|event| matches!(event, StreamEvent::ToolCallDelta { call_id, .. } if call_id == "call_1"))
    );
    assert!(parsed.iter().any(
      |event| matches!(event, StreamEvent::ToolCall { call_id, name, .. } if call_id == "call_1" && name == "doc_read")
    ));
    assert!(parsed.iter().any(
      |event| matches!(event, StreamEvent::Citation { index, url } if *index == 1 && url == "https://affine.pro")
    ));
    assert!(
      parsed
        .iter()
        .any(|event| matches!(event, StreamEvent::Done { finish_reason: Some(reason), .. } if reason == "tool_calls"))
    );
  }

  #[test]
  fn should_parse_openai_chat_stream_with_legacy_function_call() {
    let parsed = parse_openai_chat_stream(&sample_chat_stream_with_legacy_function_call()).unwrap();

    assert!(parsed.iter().any(
      |event| matches!(event, StreamEvent::ToolCallDelta { call_id, name, .. } if call_id == "get_weather:0" && name.as_deref() == Some("get_weather"))
    ));
    assert!(parsed.iter().any(
      |event| matches!(event, StreamEvent::ToolCall { call_id, name, .. } if call_id == "get_weather:0" && name == "get_weather")
    ));
  }

  #[test]
  fn should_parse_openai_chat_stream_with_message_tool_call_snapshot() {
    let parsed = parse_openai_chat_stream(&sample_chat_stream_with_message_tool_calls()).unwrap();

    assert!(parsed.iter().any(
      |event| matches!(event, StreamEvent::ToolCall { call_id, name, .. } if call_id == "call_snapshot_1" && name == "get_weather")
    ));
    assert!(
      parsed
        .iter()
        .any(|event| matches!(event, StreamEvent::Done { finish_reason: Some(reason), .. } if reason == "tool_calls"))
    );
  }

  #[test]
  fn should_parse_openai_chat_stream_with_utf8_text_delta() {
    let mut raw = String::new();
    let chunk = json!({
      "id": "chat_utf8",
      "object": "chat.completion.chunk",
      "model": "gpt-4.1",
      "choices": [{
        "index": 0,
        "delta": {
          "role": "assistant",
          "content": "你好世界"
        },
        "finish_reason": "stop"
      }],
      "usage": {
        "prompt_tokens": 1,
        "completion_tokens": 2,
        "total_tokens": 3
      }
    });
    raw.push_str("data: ");
    raw.push_str(&serde_json::to_string(&chunk).unwrap());
    raw.push_str("\n\n");
    raw.push_str("data: [DONE]\n\n");

    let parsed = parse_openai_chat_stream(&raw).unwrap();
    assert!(
      parsed
        .iter()
        .any(|event| matches!(event, StreamEvent::TextDelta { text } if text == "你好世界"))
    );
  }

  #[test]
  fn should_parse_gemini_stream_with_reasoning_tool_calls_and_citations() {
    let parsed = parse_gemini_stream(&sample_gemini_stream()).unwrap();

    assert!(
      parsed
        .iter()
        .any(|event| matches!(event, StreamEvent::TextDelta { text } if text == "Hel"))
    );
    assert!(
      parsed
        .iter()
        .any(|event| matches!(event, StreamEvent::TextDelta { text } if text == "lo"))
    );
    assert!(
      parsed
        .iter()
        .any(|event| matches!(event, StreamEvent::ReasoningDelta { text } if text == "draft"))
    );
    assert!(parsed.iter().any(
      |event| matches!(event, StreamEvent::ToolCallDelta { call_id, name, .. } if call_id == "doc_read:2" && name.as_deref() == Some("doc_read"))
    ));
    assert!(parsed.iter().any(
      |event| matches!(event, StreamEvent::ToolCall { call_id, name, .. } if call_id == "doc_read:2" && name == "doc_read")
    ));
    assert!(parsed.iter().any(
      |event| matches!(event, StreamEvent::Citation { index, url } if *index == 1 && url == "https://example.com/source")
    ));
    assert!(
      parsed
        .iter()
        .any(|event| matches!(event, StreamEvent::Done { finish_reason: Some(reason), .. } if reason == "tool_calls"))
    );
  }

  #[test]
  fn should_keep_gemini_function_call_id_and_thought_signature() {
    let chunk = json!({
      "responseId": "gem_stream_sig",
      "candidates": [{
        "content": {
          "parts": [{
            "functionCall": { "id": "fc_1", "name": "doc_search", "args": { "query": "docs" } },
            "thoughtSignature": "sig_fc"
          }]
        },
        "finishReason": "STOP"
      }]
    });
    let raw = format!("data: {}\n\ndata: [DONE]\n\n", serde_json::to_string(&chunk).unwrap());

    let parsed = parse_gemini_stream(&raw).unwrap();

    assert!(
      parsed
        .iter()
        .any(|event| matches!(event, StreamEvent::ToolCallDelta { call_id, .. } if call_id == "fc_1"))
    );
    assert!(parsed.iter().any(
      |event| matches!(event, StreamEvent::ToolCall { call_id, signature: Some(signature), .. } if call_id == "fc_1" && signature == "sig_fc")
    ));
  }

  #[test]
  fn should_encode_anthropic_events_to_chat_stream() {
    let raw = concat!(
      "event: message_start\n",
      "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-3\",\"usage\":{\"\
       input_tokens\":8,\"output_tokens\":0}}}\n\n",
      "event: content_block_delta\n",
      "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n",
      "event: message_delta\n",
      "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":8,\"\
       output_tokens\":2}}\n\n",
      "event: message_stop\n",
      "data: {\"type\":\"message_stop\"}\n\n",
      "data: [DONE]\n\n"
    );

    let events = parse_anthropic_stream(raw).unwrap();
    let encoded = encode_openai_chat_stream(&events);
    let frames = parse_sse_frames(&encoded);
    assert!(matches!(frames.last(), Some(frame) if frame.data == "[DONE]"));

    let reparsed = parse_openai_chat_stream(&encoded).unwrap();
    assert!(
      reparsed
        .iter()
        .any(|event| matches!(event, StreamEvent::TextDelta { text } if text == "Hi"))
    );
    assert!(
      reparsed
        .iter()
        .any(|event| matches!(event, StreamEvent::Done { finish_reason: Some(reason), .. } if reason == "stop"))
    );
  }

  #[test]
  fn should_encode_chat_events_to_responses_stream() {
    let events = parse_openai_chat_stream(&sample_chat_stream()).unwrap();
    let encoded = encode_openai_responses_stream(&events);
    let frames = parse_sse_frames(&encoded);
    assert!(matches!(frames.last(), Some(frame) if frame.data == "[DONE]"));

    let created = event_index(&frames, "response.created");
    let text_delta = event_index(&frames, "response.output_text.delta");
    let tool_delta = event_index(&frames, "response.function_call_arguments.delta");
    let completed = event_index(&frames, "response.completed");
    assert!(created < text_delta);
    assert!(text_delta < tool_delta);
    assert!(tool_delta < completed);

    let completed_payload: Value = serde_json::from_str(&frames[completed].data).unwrap();
    assert_eq!(completed_payload["response"]["finish_reason"], "tool_calls");

    let reparsed = parse_openai_responses_stream(&encoded).unwrap();
    assert!(reparsed.iter().any(
      |event| matches!(event, StreamEvent::ToolCall { call_id, name, .. } if call_id == "call_1" && name == "doc_read")
    ));
    assert!(
      reparsed
        .iter()
        .any(|event| matches!(event, StreamEvent::Done { finish_reason: Some(reason), .. } if reason == "tool_calls"))
    );
  }

  #[test]
  fn should_encode_chat_events_to_anthropic_stream() {
    let events = parse_openai_chat_stream(&sample_chat_stream()).unwrap();
    let encoded = encode_anthropic_stream(&events);
    let frames = parse_sse_frames(&encoded);
    assert!(matches!(frames.last(), Some(frame) if frame.data == "[DONE]"));

    let message_start = event_index(&frames, "message_start");
    let text_delta = event_index(&frames, "content_block_delta");
    let message_delta = event_index(&frames, "message_delta");
    let message_stop = event_index(&frames, "message_stop");
    assert!(message_start < text_delta);
    assert!(text_delta < message_delta);
    assert!(message_delta < message_stop);

    let message_delta_payload: Value = serde_json::from_str(&frames[message_delta].data).unwrap();
    assert_eq!(message_delta_payload["delta"]["stop_reason"], "tool_calls");

    let reparsed = parse_anthropic_stream(&encoded).unwrap();
    assert!(matches!(reparsed.first(), Some(StreamEvent::MessageStart { .. })));
    assert!(reparsed.iter().any(
      |event| matches!(event, StreamEvent::ToolCall { call_id, name, .. } if call_id == "call_1" && name == "doc_read")
    ));
    assert!(matches!(
      reparsed.last(),
      Some(StreamEvent::Done {
        finish_reason: Some(reason),
        ..
      }) if reason == "tool_calls"
    ));
  }

  #[test]
  fn should_encode_responses_stream_with_tool_result_citation_and_error() {
    let events = vec![
      StreamEvent::MessageStart {
        id: Some("resp_9".to_string()),
        model: Some("gpt-4.1".to_string()),
      },
      StreamEvent::ToolResult {
        call_id: "call_7".to_string(),
        output: json!({ "ok": true }),
        is_error: Some(false),
      },
      StreamEvent::Citation {
        index: 2,
        url: "https://example.com/citation".to_string(),
      },
      StreamEvent::Error {
        message: "boom".to_string(),
        code: Some("bad_request".to_string()),
      },
      StreamEvent::Done {
        finish_reason: Some("stop".to_string()),
        usage: None,
      },
    ];

    let encoded = encode_openai_responses_stream(&events);
    let reparsed = parse_openai_responses_stream(&encoded).unwrap();

    assert!(
      reparsed
        .iter()
        .any(|event| matches!(event, StreamEvent::ToolResult { call_id, .. } if call_id == "call_7"))
    );
    assert!(reparsed.iter().any(
      |event| matches!(event, StreamEvent::Citation { index, url } if *index == 2 && url == "https://example.com/citation")
    ));
    assert!(
      reparsed
        .iter()
        .any(|event| matches!(event, StreamEvent::Error { message, .. } if message == "boom"))
    );
  }

  #[test]
  fn should_encode_chat_stream_with_citation_and_error() {
    let events = vec![
      StreamEvent::MessageStart {
        id: Some("chat_9".to_string()),
        model: Some("gpt-4.1".to_string()),
      },
      StreamEvent::Citation {
        index: 2,
        url: "https://example.com/c2".to_string(),
      },
      StreamEvent::Error {
        message: "upstream error".to_string(),
        code: Some("rate_limit".to_string()),
      },
      StreamEvent::Done {
        finish_reason: Some("stop".to_string()),
        usage: None,
      },
    ];

    let encoded = encode_openai_chat_stream(&events);
    let reparsed = parse_openai_chat_stream(&encoded).unwrap();

    assert!(reparsed.iter().any(
      |event| matches!(event, StreamEvent::Citation { index, url } if *index == 2 && url == "https://example.com/c2")
    ));
    assert!(
      reparsed
        .iter()
        .any(|event| matches!(event, StreamEvent::Error { code: Some(code), .. } if code == "rate_limit"))
    );
  }

  #[test]
  fn should_encode_anthropic_stream_with_tool_result_and_error() {
    let events = vec![
      StreamEvent::MessageStart {
        id: Some("msg_9".to_string()),
        model: Some("claude-sonnet-4-5-20250929".to_string()),
      },
      StreamEvent::ToolResult {
        call_id: "call_9".to_string(),
        output: json!({ "ok": true }),
        is_error: Some(false),
      },
      StreamEvent::Error {
        message: "tool failed".to_string(),
        code: Some("tool_error".to_string()),
      },
      StreamEvent::Done {
        finish_reason: Some("stop".to_string()),
        usage: None,
      },
    ];

    let encoded = encode_anthropic_stream(&events);
    let reparsed = parse_anthropic_stream(&encoded).unwrap();

    assert!(
      reparsed
        .iter()
        .any(|event| matches!(event, StreamEvent::ToolResult { call_id, .. } if call_id == "call_9"))
    );
    assert!(
      reparsed
        .iter()
        .any(|event| matches!(event, StreamEvent::Error { code: Some(code), .. } if code == "tool_error"))
    );
  }

  #[test]
  fn stream_golden_should_preserve_order_tool_call_and_finish_reason_mapping() {
    let raw = concat!(
      "event: message_start\n",
      "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-3\",\"usage\":{\"\
       input_tokens\":8,\"output_tokens\":0}}}\n\n",
      "event: content_block_start\n",
      "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"call_1\",\
       \"name\":\"doc_read\",\"input\":{}}}\n\n",
      "event: content_block_delta\n",
      r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"docId\":\"a1\"}"}}"#,
      "\n\n",
      "event: content_block_stop\n",
      "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
      "event: message_delta\n",
      "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":8,\"\
       output_tokens\":2}}\n\n",
      "event: message_stop\n",
      "data: {\"type\":\"message_stop\"}\n\n",
      "data: [DONE]\n\n"
    );

    let events = parse_anthropic_stream(raw).unwrap();

    assert!(matches!(events[0], StreamEvent::MessageStart { .. }));
    assert!(matches!(
      events[2],
      StreamEvent::ToolCallDelta { ref call_id, .. } if call_id == "call_1"
    ));
    assert!(matches!(
      events[3],
      StreamEvent::ToolCall { ref call_id, ref name, .. } if call_id == "call_1" && name == "doc_read"
    ));
    assert!(matches!(events[4], StreamEvent::Usage { .. }));
    assert!(matches!(
      events[6],
      StreamEvent::Done {
        finish_reason: Some(ref reason),
        ..
      } if reason == "stop"
    ));
  }
}
