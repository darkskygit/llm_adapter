use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{
  CoreContent, CoreMessage, CoreRequest, CoreRole, CoreToolChoice, CoreToolChoiceMode, CoreToolDefinition,
  ProtocolError,
  common::{AnthropicContentParseMode, core_content_to_anthropic, is_replayable_content, parse_content_blocks},
  core_role_to_string, get_str, get_u32, parse_role,
};
use crate::core::resolve_reasoning_for_model;

/// Encoded Anthropic thinking fields returned by [`encode_thinking`].
#[derive(Debug, Clone, PartialEq)]
pub struct AnthropicThinkingParams {
  pub thinking: Value,
  pub output_config: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct AnthropicRequest {
  model: String,
  #[serde(default)]
  messages: Vec<AnthropicMessage>,
  system: Option<Value>,
  max_tokens: Option<u32>,
  stream: Option<bool>,
  #[serde(default)]
  tools: Vec<AnthropicTool>,
  tool_choice: Option<Value>,
  thinking: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessage {
  role: String,
  content: Value,
}

#[derive(Debug, Deserialize)]
struct AnthropicTool {
  name: String,
  description: Option<String>,
  input_schema: Option<Value>,
  parameters: Option<Value>,
}

fn parse_tool_choice(value: Option<Value>) -> Result<Option<CoreToolChoice>, ProtocolError> {
  let Some(value) = value else {
    return Ok(None);
  };

  match value {
    Value::String(mode) => {
      let parsed = match mode.as_str() {
        "auto" => CoreToolChoice::Mode(CoreToolChoiceMode::Auto),
        "none" => CoreToolChoice::Mode(CoreToolChoiceMode::None),
        "required" | "any" => CoreToolChoice::Mode(CoreToolChoiceMode::Required),
        _ => {
          return Err(ProtocolError::InvalidRequest {
            field: "tool_choice",
            message: format!("unsupported mode `{mode}`"),
          });
        }
      };
      Ok(Some(parsed))
    }
    Value::Object(object) => {
      if let Some(Value::String(name)) = object.get("name") {
        return Ok(Some(CoreToolChoice::Specific { name: name.clone() }));
      }
      if let Some(Value::String(name)) = object.get("tool_name") {
        return Ok(Some(CoreToolChoice::Specific { name: name.clone() }));
      }
      Err(ProtocolError::InvalidRequest {
        field: "tool_choice",
        message: "unsupported object shape".to_string(),
      })
    }
    _ => Err(ProtocolError::InvalidRequest {
      field: "tool_choice",
      message: "expected string or object".to_string(),
    }),
  }
}

fn core_tool_choice_to_anthropic(choice: Option<&CoreToolChoice>) -> Option<Value> {
  let choice = choice?;
  Some(match choice {
    CoreToolChoice::Mode(mode) => match mode {
      CoreToolChoiceMode::Auto => json!({ "type": "auto" }),
      CoreToolChoiceMode::None => json!({ "type": "none" }),
      CoreToolChoiceMode::Required => json!({ "type": "any" }),
    },
    CoreToolChoice::Specific { name } => json!({ "type": "tool", "name": name }),
  })
}

fn core_tool_to_anthropic(tool: &CoreToolDefinition) -> Value {
  json!({
    "name": tool.name,
    "description": tool.description,
    "input_schema": tool.parameters,
  })
}

fn core_message_to_anthropic(message: &CoreMessage) -> Value {
  let role = if message.role == CoreRole::Tool {
    "user"
  } else {
    core_role_to_string(&message.role)
  };
  let content = message
    .content
    .iter()
    .filter(|content| is_replayable_content(content))
    .map(|content| core_content_to_anthropic(content, false))
    .collect::<Vec<_>>();
  json!({
    "role": role,
    "content": content,
  })
}

fn convert_effort_to_budget(effort: &str) -> Option<u32> {
  match effort.to_ascii_lowercase().as_str() {
    "minimal" => Some(1024),
    "low" => Some(2000),
    "medium" => Some(6000),
    "high" => Some(10000),
    "xhigh" | "max" => Some(16000),
    _ => None,
  }
}

fn normalize_anthropic_model_id(model: &str) -> String {
  model
    .trim()
    .strip_prefix("anthropic/")
    .unwrap_or_else(|| model.trim())
    .to_ascii_lowercase()
}

fn is_claude_5_family(normalized: &str) -> bool {
  ["fable", "opus", "sonnet", "haiku"].iter().any(|family| {
    normalized
      .strip_prefix("claude-")
      .and_then(|rest| rest.strip_prefix(family))
      .is_some_and(|rest| rest.starts_with("-5"))
  })
}

fn is_claude_4_6_family(normalized: &str) -> bool {
  matches!(
    normalized,
    "claude-opus-4-6" | "claude-opus-4.6" | "claude-sonnet-4-6" | "claude-sonnet-4.6"
  )
}

fn is_claude_4_7_or_4_8(normalized: &str) -> bool {
  matches!(
    normalized,
    "claude-opus-4-7" | "claude-opus-4.7" | "claude-opus-4-8" | "claude-opus-4.8"
  )
}

fn normalize_adaptive_effort<'a>(model: &str, effort: &'a str) -> &'a str {
  if effort.eq_ignore_ascii_case("minimal") {
    return "low";
  }
  let normalized = normalize_anthropic_model_id(model);
  if effort.eq_ignore_ascii_case("xhigh") && is_claude_4_6_family(&normalized) {
    return "high";
  }
  effort
}

fn uses_adaptive_thinking(model: &str) -> bool {
  let normalized = normalize_anthropic_model_id(model);
  is_claude_5_family(&normalized) || is_claude_4_7_or_4_8(&normalized) || is_claude_4_6_family(&normalized)
}

/// Encode Anthropic `thinking` (and optional `output_config`) after applying
/// model reasoning capability & policy gating.
///
/// Returns `None` for non-reasoning models, for `default_only` policy on
/// opt-in/unknown models, or when no valid thinking parameter can be derived.
#[must_use]
pub fn encode_thinking(model: &str, reasoning: Option<&Value>) -> Option<AnthropicThinkingParams> {
  let reasoning = resolve_reasoning_for_model(model, reasoning)?;
  let budget_tokens = get_u32(&reasoning, "budget_tokens");
  let effort_input = get_str(&reasoning, "effort").or_else(|| get_str(&reasoning, "level"));

  if uses_adaptive_thinking(model) {
    let effort = effort_input
      .map(|effort| normalize_adaptive_effort(model, effort))
      .or_else(|| {
        budget_tokens.map(|budget| match budget {
          0..=2000 => "low",
          2001..=6000 => "medium",
          _ => "high",
        })
      });
    return Some(AnthropicThinkingParams {
      thinking: json!({ "type": "adaptive" }),
      output_config: effort.map(|effort| json!({ "effort": effort })),
    });
  }

  let budget_tokens = budget_tokens.or_else(|| effort_input.and_then(convert_effort_to_budget))?;
  Some(AnthropicThinkingParams {
    thinking: json!({
      "type": "enabled",
      "budget_tokens": budget_tokens,
    }),
    output_config: None,
  })
}

pub fn decode(request: &Value) -> Result<CoreRequest, ProtocolError> {
  let request: AnthropicRequest = serde_json::from_value(request.clone())?;

  let mut messages = Vec::new();
  if let Some(system) = request.system {
    let content = parse_content_blocks(system, AnthropicContentParseMode::Request)?;
    if !content.is_empty() {
      messages.push(CoreMessage {
        role: CoreRole::System,
        content,
      });
    }
  }

  for message in request.messages {
    let mut role = parse_role(&message.role, "role")?;
    let content = parse_content_blocks(message.content, AnthropicContentParseMode::Request)?;
    if content
      .iter()
      .any(|block| matches!(block, CoreContent::ToolResult { .. }))
    {
      role = CoreRole::Tool;
    }
    messages.push(CoreMessage { role, content });
  }

  Ok(CoreRequest {
    model: request.model,
    messages,
    stream: request.stream.unwrap_or(false),
    max_tokens: request.max_tokens,
    temperature: None,
    tools: request
      .tools
      .into_iter()
      .map(|tool| CoreToolDefinition {
        name: tool.name,
        description: tool.description,
        parameters: tool
          .input_schema
          .or(tool.parameters)
          .unwrap_or_else(|| json!({ "type": "object", "properties": {} })),
      })
      .collect(),
    tool_choice: parse_tool_choice(request.tool_choice)?,
    include: None,
    reasoning: request.thinking,
    response_schema: None,
    prompt_cache: None,
    parallel_tool_calls: None,
  })
}

#[must_use]
pub fn encode(request: &CoreRequest, stream: bool) -> Value {
  let mut system_content = Vec::new();
  let mut messages = Vec::new();
  let mut message_breakpoints = Vec::new();
  for (index, message) in request.messages.iter().enumerate() {
    if message.role == CoreRole::System {
      system_content.extend(
        message
          .content
          .iter()
          .filter(|content| is_replayable_content(content))
          .map(|content| core_content_to_anthropic(content, false)),
      );
    } else {
      if request
        .prompt_cache
        .as_ref()
        .is_some_and(|cache| cache.breakpoints.contains(&index))
      {
        message_breakpoints.push(messages.len());
      }
      messages.push(core_message_to_anthropic(message));
    }
  }

  let mut tools = request.tools.iter().map(core_tool_to_anthropic).collect::<Vec<_>>();
  if request.prompt_cache.is_some() {
    apply_cache_breakpoints(&mut tools, &mut system_content, &mut messages, &message_breakpoints);
  }

  let mut payload = Map::from_iter([
    ("model".to_string(), Value::String(request.model.clone())),
    ("messages".to_string(), Value::Array(messages)),
    ("stream".to_string(), Value::Bool(stream)),
    (
      "max_tokens".to_string(),
      Value::Number((request.max_tokens.unwrap_or(4096)).into()),
    ),
  ]);

  if !system_content.is_empty() {
    payload.insert("system".to_string(), Value::Array(system_content));
  }
  if let Some(temperature) = request.temperature
    && model_supports_temperature(&request.model)
  {
    payload.insert("temperature".to_string(), json!(temperature));
  }
  if !tools.is_empty() {
    payload.insert("tools".to_string(), Value::Array(tools));
  }
  if let Some(tool_choice) = core_tool_choice_to_anthropic(request.tool_choice.as_ref()) {
    payload.insert("tool_choice".to_string(), tool_choice);
  }
  if let Some(params) = encode_thinking(&request.model, request.reasoning.as_ref()) {
    payload.insert("thinking".to_string(), params.thinking);
    if let Some(output_config) = params.output_config {
      payload.insert("output_config".to_string(), output_config);
    }
  }

  Value::Object(payload)
}

/// Anthropic accepts at most four `cache_control` breakpoints per request.
const MAX_CACHE_BREAKPOINTS: usize = 4;

fn ephemeral_cache_control() -> Value {
  json!({ "type": "ephemeral" })
}

/// Marks the last block of `blocks` that accepts `cache_control`, skipping
/// thinking blocks which Anthropic rejects as breakpoints.
fn mark_last_cacheable_block(blocks: &mut [Value]) -> bool {
  let Some(block) = blocks.iter_mut().rev().filter_map(Value::as_object_mut).find(|block| {
    !matches!(
      block.get("type").and_then(Value::as_str),
      Some("thinking" | "redacted_thinking")
    )
  }) else {
    return false;
  };
  block.insert("cache_control".to_string(), ephemeral_cache_control());
  true
}

/// Places prompt cache breakpoints in prefix order: tools, system, then the
/// requested messages, keeping the latest message breakpoints when the limit
/// is reached.
fn apply_cache_breakpoints(
  tools: &mut [Value],
  system: &mut [Value],
  messages: &mut [Value],
  message_breakpoints: &[usize],
) {
  let mut budget = MAX_CACHE_BREAKPOINTS;
  for blocks in [tools, system] {
    if budget > 0 && mark_last_cacheable_block(blocks) {
      budget -= 1;
    }
  }
  for &index in message_breakpoints.iter().rev() {
    if budget == 0 {
      break;
    }
    if let Some(Value::Array(blocks)) = messages.get_mut(index).and_then(|message| message.get_mut("content"))
      && mark_last_cacheable_block(blocks)
    {
      budget -= 1;
    }
  }
}

fn model_supports_temperature(model: &str) -> bool {
  let normalized = normalize_anthropic_model_id(model);
  !is_claude_5_family(&normalized) && !is_claude_4_7_or_4_8(&normalized)
}

#[cfg(test)]
mod tests {
  use serde_json::{Value, json};

  use super::*;

  #[test]
  fn decode_should_match_golden() {
    let input = json!({
      "model": "claude-sonnet-4-5-20250929",
      "system": "You are a reviewer.",
      "messages": [
        {
          "role": "user",
          "content": [
            { "type": "text", "text": "Summarize this change." },
            { "type": "thinking", "thinking": "break the task down", "signature": "sig_1" }
          ]
        },
        {
          "role": "assistant",
          "content": [
            { "type": "tool_use", "id": "call_3", "name": "doc_read", "input": { "docId": "xyz" } }
          ]
        },
        {
          "role": "assistant",
          "content": [
            { "type": "tool_result", "tool_use_id": "call_3", "content": { "text": "done" } }
          ]
        }
      ],
      "max_tokens": 1024,
      "stream": true
    });

    let core = decode(&input).unwrap();
    let actual = serde_json::to_value(core).unwrap();

    let expected = json!({
      "model": "claude-sonnet-4-5-20250929",
      "messages": [
        {
          "role": "system",
          "content": [{ "type": "text", "text": "You are a reviewer." }]
        },
        {
          "role": "user",
          "content": [
            { "type": "text", "text": "Summarize this change." },
            { "type": "reasoning", "text": "break the task down", "signature": "sig_1", "origin": "anthropic" }
          ]
        },
        {
          "role": "assistant",
          "content": [
            {
              "type": "tool_call",
              "call_id": "call_3",
              "name": "doc_read",
              "arguments": { "docId": "xyz" }
            }
          ]
        },
        {
          "role": "tool",
          "content": [
            {
              "type": "tool_result",
              "call_id": "call_3",
              "output": { "text": "done" }
            }
          ]
        }
      ],
      "stream": true,
      "max_tokens": 1024
    });

    assert_eq!(actual, expected);
  }

  #[test]
  fn encode_should_apply_anthropic_defaults() {
    let request = CoreRequest {
      model: "claude-sonnet-4-5-20250929".to_string(),
      messages: vec![CoreMessage {
        role: CoreRole::User,
        content: vec![CoreContent::Text {
          text: "hello".to_string(),
        }],
      }],
      stream: false,
      max_tokens: None,
      temperature: Some(0.4),
      tools: vec![],
      tool_choice: None,
      include: None,
      reasoning: None,
      response_schema: None,
      prompt_cache: None,
      parallel_tool_calls: None,
    };

    let payload = encode(&request, false);
    assert_eq!(payload["max_tokens"], 4096);
    assert_eq!(payload["temperature"], 0.4);
  }

  #[test]
  fn encode_should_omit_temperature_and_use_adaptive_thinking_for_modern_anthropic_models() {
    for model in [
      "claude-fable-5",
      "claude-fable-5-1",
      "claude-fable-5-2",
      "anthropic/claude-fable-5.2",
      "claude-opus-5",
      "claude-opus-5-5",
      "anthropic/claude-opus-5.5",
      "claude-sonnet-5",
      "claude-haiku-5",
      "claude-sonnet-5-5",
      "claude-haiku-5-5",
      "anthropic/claude-sonnet-5.5",
      "anthropic/claude-haiku-5.5",
      "claude-opus-4-8",
      "claude-opus-4-7",
    ] {
      let request = CoreRequest {
        model: model.to_string(),
        temperature: Some(0.0),
        ..request_with_single_content(
          CoreRole::User,
          CoreContent::Text {
            text: "hello".to_string(),
          },
        )
      };

      let payload = encode(&request, false);

      assert!(!payload.as_object().unwrap().contains_key("temperature"), "{model}");
      for (reasoning, effort) in [
        (json!({ "budget_tokens": 12000 }), "high"),
        (json!({ "budget_tokens": 2000 }), "low"),
        (json!({ "effort": "minimal" }), "low"),
        (json!({ "effort": "medium" }), "medium"),
        (json!({ "effort": "xhigh" }), "xhigh"),
      ] {
        let payload = encode(
          &CoreRequest {
            reasoning: Some(reasoning),
            ..request.clone()
          },
          false,
        );
        assert_eq!(payload["thinking"], json!({ "type": "adaptive" }), "{model}");
        assert_eq!(payload["output_config"]["effort"], effort, "{model}");
      }
    }

    for model in ["claude-opus-4-6", "claude-sonnet-4-6", "anthropic/claude-sonnet-4.6"] {
      let request = CoreRequest {
        model: model.to_string(),
        temperature: Some(0.3),
        reasoning: Some(json!({ "effort": "xhigh" })),
        ..request_with_single_content(
          CoreRole::User,
          CoreContent::Text {
            text: "hello".to_string(),
          },
        )
      };
      let payload = encode(&request, false);
      assert_eq!(payload["temperature"], 0.3, "{model}");
      assert_eq!(payload["thinking"], json!({ "type": "adaptive" }), "{model}");
      assert_eq!(payload["output_config"]["effort"], "high", "{model}");
    }
  }

  #[test]
  fn encode_should_drop_tool_call_thought() {
    let request = request_with_single_content(
      CoreRole::Assistant,
      CoreContent::ToolCall {
        call_id: "call_1".to_string(),
        name: "doc_read".to_string(),
        arguments: json!({ "docId": "a1" }),
        thought: Some("internal chain of thought".to_string()),
      },
    );

    let payload = encode(&request, false);
    let tool_use = &payload["messages"][0]["content"][0];

    assert_eq!(tool_use["type"], "tool_use");
    assert!(tool_use.get("thought").is_none());
  }

  #[test]
  fn encode_should_normalize_tool_result_content_cases() {
    struct Case {
      name: &'static str,
      output: Value,
      is_error: Option<bool>,
      expected_content: Value,
      expected_is_error: Option<bool>,
    }

    let cases = vec![
      Case {
        name: "drop_null_is_error_and_stringify_object_output",
        output: json!({ "ok": true }),
        is_error: None,
        expected_content: json!([{ "type": "text", "text": "{\"ok\":true}" }]),
        expected_is_error: None,
      },
      Case {
        name: "normalize_structured_output_to_text_block",
        output: json!([{ "ok": true }]),
        is_error: Some(false),
        expected_content: json!([{ "type": "text", "text": "[{\"ok\":true}]" }]),
        expected_is_error: Some(false),
      },
      Case {
        name: "preserve_typed_content_blocks",
        output: json!([{ "type": "text", "text": "done" }]),
        is_error: Some(false),
        expected_content: json!([{ "type": "text", "text": "done" }]),
        expected_is_error: Some(false),
      },
    ];

    for case in cases {
      let request = request_with_single_content(
        CoreRole::Tool,
        CoreContent::ToolResult {
          call_id: "call_1".to_string(),
          output: case.output,
          is_error: case.is_error,
        },
      );

      let payload = encode(&request, false);
      let tool_result = &payload["messages"][0]["content"][0];

      assert_eq!(tool_result["type"], "tool_result", "{}", case.name);
      assert_eq!(tool_result["content"], case.expected_content, "{}", case.name);
      match case.expected_is_error {
        Some(is_error) => assert_eq!(tool_result["is_error"], is_error, "{}", case.name),
        None => assert!(tool_result.get("is_error").is_none(), "{}", case.name),
      }
    }
  }

  #[test]
  fn encode_should_normalize_image_source_cases() {
    struct Case {
      name: &'static str,
      source: Value,
      expected_source: Value,
    }

    let cases = vec![
      Case {
        name: "normalize_data_url_source",
        source: json!({ "url": "data:image/png;base64,Zm9v" }),
        expected_source: json!({
          "type": "base64",
          "media_type": "image/png",
          "data": "Zm9v"
        }),
      },
      Case {
        name: "preserve_typed_source",
        source: json!({
          "type": "base64",
          "media_type": "image/png",
          "data": "Zm9v"
        }),
        expected_source: json!({
          "type": "base64",
          "media_type": "image/png",
          "data": "Zm9v"
        }),
      },
      Case {
        name: "correct_mismatched_media_type",
        source: json!({ "url": "data:image/png;base64,/9j/4AAQSkZJRg==" }),
        expected_source: json!({
          "type": "base64",
          "media_type": "image/jpeg",
          "data": "/9j/4AAQSkZJRg=="
        }),
      },
    ];

    for case in cases {
      let request = request_with_single_content(CoreRole::User, CoreContent::Image { source: case.source });
      let payload = encode(&request, false);
      let source = &payload["messages"][0]["content"][0]["source"];

      assert_eq!(*source, case.expected_source, "{}", case.name);
    }
  }

  #[test]
  fn encode_should_emit_document_blocks_for_file_content() {
    let request = request_with_single_content(
      CoreRole::User,
      CoreContent::File {
        source: json!({
          "url": "https://example.com/manual.pdf",
          "media_type": "application/pdf"
        }),
      },
    );

    let payload = encode(&request, false);

    assert_eq!(payload["messages"][0]["content"][0]["type"], "document");
    assert_eq!(
      payload["messages"][0]["content"][0]["source"]["url"],
      "https://example.com/manual.pdf"
    );
  }

  #[test]
  fn decode_should_preserve_document_blocks() {
    let core = decode(&json!({
      "model": "claude-sonnet-4-5-20250929",
      "messages": [{
        "role": "user",
        "content": [{
          "type": "document",
          "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": "Zm9v"
          }
        }]
      }]
    }))
    .unwrap();

    assert!(matches!(
      &core.messages[0].content[0],
      CoreContent::File { source } if source["media_type"] == "application/pdf" && source["data"] == "Zm9v"
    ));
  }

  fn request_with_single_content(role: CoreRole, content: CoreContent) -> CoreRequest {
    CoreRequest {
      model: "claude-sonnet-4-5-20250929".to_string(),
      messages: vec![CoreMessage {
        role,
        content: vec![content],
      }],
      stream: false,
      max_tokens: Some(128),
      temperature: None,
      tools: vec![],
      tool_choice: None,
      include: None,
      reasoning: None,
      response_schema: None,
      prompt_cache: None,
      parallel_tool_calls: None,
    }
  }
}
