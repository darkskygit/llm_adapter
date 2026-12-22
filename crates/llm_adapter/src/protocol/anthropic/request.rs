use std::collections::{HashMap, HashSet, VecDeque};

use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{
  CoreContent, CoreMessage, CoreRequest, CoreRole, CoreToolChoice, CoreToolChoiceMode, CoreToolDefinition,
  ProtocolError,
  common::{AnthropicContentParseMode, core_content_to_anthropic, is_replayable_content, parse_content_blocks},
  core_role_to_string, get_str, get_u32, parse_role,
};
use crate::{
  core::resolve_reasoning_for_model,
  utils::{is_valid_tool_call_id, sanitize_tool_call_id_prefix},
};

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

fn is_forced_tool_choice(choice: Option<&CoreToolChoice>) -> bool {
  matches!(
    choice,
    Some(CoreToolChoice::Mode(CoreToolChoiceMode::Required) | CoreToolChoice::Specific { .. })
  )
}

fn has_version_prefix(id: &str, prefix: &str) -> bool {
  id == prefix
    || id
      .strip_prefix(prefix)
      .is_some_and(|rest| rest.starts_with('-') || rest.starts_with('@'))
}

/// Returns whether the Anthropic model accepts forced tool use
/// (`tool_choice: {"type": "any"}` or `{"type": "tool", "name": "..."}`).
///
/// Per Anthropic's Messages API specification, Claude Opus 5.5, Claude Sonnet
/// 5.5, Claude Fable 5.2, Claude Mythos 5.2, Claude Fable 5.1, and Claude
/// Mythos 5.1 reject forced `tool_choice` with HTTP 400 on every request,
/// regardless of whether `thinking` is set.
#[must_use]
pub fn model_supports_forced_tool_choice(model: &str) -> bool {
  let normalized = normalize_anthropic_model_id(model);
  ![
    "claude-opus-5-5",
    "claude-opus-5.5",
    "claude-sonnet-5-5",
    "claude-sonnet-5.5",
    "claude-fable-5-2",
    "claude-fable-5.2",
    "claude-mythos-5-2",
    "claude-mythos-5.2",
    "claude-fable-5-1",
    "claude-fable-5.1",
    "claude-mythos-5-1",
    "claude-mythos-5.1",
  ]
  .iter()
  .any(|prefix| has_version_prefix(&normalized, prefix))
}

/// Encode `CoreToolChoice` into Anthropic's `tool_choice` JSON payload.
///
/// For models that reject forced tool use
/// (`!model_supports_forced_tool_choice(model)`), `Required` (`any`) and
/// `Specific` (`tool`) are downgraded to `{"type": "auto"}` to prevent
/// upstream HTTP 400 errors; `Auto` and `None` are preserved verbatim.
#[must_use]
pub fn encode_tool_choice(model: &str, tool_choice: Option<&CoreToolChoice>) -> Option<Value> {
  let choice = tool_choice?;
  Some(match choice {
    CoreToolChoice::Mode(CoreToolChoiceMode::Auto) => json!({ "type": "auto" }),
    CoreToolChoice::Mode(CoreToolChoiceMode::None) => json!({ "type": "none" }),
    CoreToolChoice::Mode(CoreToolChoiceMode::Required) => {
      if model_supports_forced_tool_choice(model) {
        json!({ "type": "any" })
      } else {
        json!({ "type": "auto" })
      }
    }
    CoreToolChoice::Specific { name } => {
      if model_supports_forced_tool_choice(model) {
        json!({ "type": "tool", "name": name })
      } else {
        json!({ "type": "auto" })
      }
    }
  })
}

fn core_tool_to_anthropic(tool: &CoreToolDefinition) -> Value {
  json!({
    "name": tool.name,
    "description": tool.description,
    "input_schema": tool.parameters,
  })
}

struct AnthropicToolCallIdNormalizer {
  reserved_valid_ids: HashSet<String>,
  emitted_ids: HashSet<String>,
  pending_by_raw: HashMap<String, VecDeque<String>>,
  last_by_raw: HashMap<String, String>,
}

impl AnthropicToolCallIdNormalizer {
  fn from_messages(messages: &[CoreMessage]) -> Self {
    let mut reserved_valid_ids = HashSet::new();
    for message in messages {
      for content in &message.content {
        if let CoreContent::ToolCall { call_id, .. } | CoreContent::ToolResult { call_id, .. } = content
          && is_valid_tool_call_id(call_id)
        {
          reserved_valid_ids.insert(call_id.clone());
        }
      }
    }

    Self {
      reserved_valid_ids,
      emitted_ids: HashSet::new(),
      pending_by_raw: HashMap::new(),
      last_by_raw: HashMap::new(),
    }
  }

  fn allocate_unique(&mut self, raw_id: &str) -> String {
    if is_valid_tool_call_id(raw_id) && !self.emitted_ids.contains(raw_id) {
      let id = raw_id.to_string();
      self.emitted_ids.insert(id.clone());
      return id;
    }

    let prefix = sanitize_tool_call_id_prefix(raw_id);
    if !prefix.is_empty() && !self.reserved_valid_ids.contains(&prefix) && !self.emitted_ids.contains(&prefix) {
      self.emitted_ids.insert(prefix.clone());
      return prefix;
    }

    let (base, mut suffix) = if prefix.is_empty() {
      ("call", 0usize)
    } else {
      (prefix.as_str(), 1usize)
    };
    loop {
      let candidate = format!("{base}_{suffix}");
      if !self.reserved_valid_ids.contains(&candidate) && !self.emitted_ids.contains(&candidate) {
        self.emitted_ids.insert(candidate.clone());
        return candidate;
      }
      suffix += 1;
    }
  }

  fn normalize_tool_call(&mut self, raw_id: &str) -> String {
    let id = self.allocate_unique(raw_id);
    self
      .pending_by_raw
      .entry(raw_id.to_string())
      .or_default()
      .push_back(id.clone());
    self.last_by_raw.insert(raw_id.to_string(), id.clone());
    id
  }

  fn normalize_tool_result(&mut self, raw_id: &str) -> String {
    if let Some(id) = self.pending_by_raw.get_mut(raw_id).and_then(VecDeque::pop_front) {
      return id;
    }
    if let Some(id) = self.last_by_raw.get(raw_id) {
      return id.clone();
    }
    let id = self.allocate_unique(raw_id);
    self.last_by_raw.insert(raw_id.to_string(), id.clone());
    id
  }

  fn encode_content(&mut self, content: &CoreContent) -> Value {
    let override_id = match content {
      CoreContent::ToolCall { call_id, .. } => Some(self.normalize_tool_call(call_id)),
      CoreContent::ToolResult { call_id, .. } => Some(self.normalize_tool_result(call_id)),
      _ => None,
    };
    core_content_to_anthropic(content, false, override_id.as_deref())
  }
}

fn core_message_to_anthropic(message: &CoreMessage, id_normalizer: &mut AnthropicToolCallIdNormalizer) -> Value {
  let role = if message.role == CoreRole::Tool {
    "user"
  } else {
    core_role_to_string(&message.role)
  };
  let content = message
    .content
    .iter()
    .filter(|content| is_replayable_content(content))
    .map(|content| id_normalizer.encode_content(content))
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
  ["fable", "mythos", "opus", "sonnet", "haiku"].iter().any(|family| {
    normalized
      .strip_prefix("claude-")
      .and_then(|rest| rest.strip_prefix(family))
      .and_then(|rest| rest.strip_prefix("-5"))
      .is_some_and(|rest| rest.is_empty() || rest.starts_with('-') || rest.starts_with('.') || rest.starts_with('@'))
  })
}

fn is_claude_mythos_preview(normalized: &str) -> bool {
  has_version_prefix(normalized, "claude-mythos-preview")
}

fn is_claude_4_6_family(normalized: &str) -> bool {
  [
    "claude-opus-4-6",
    "claude-opus-4.6",
    "claude-sonnet-4-6",
    "claude-sonnet-4.6",
  ]
  .iter()
  .any(|prefix| has_version_prefix(normalized, prefix))
}

fn is_claude_4_7_or_4_8(normalized: &str) -> bool {
  [
    "claude-opus-4-7",
    "claude-opus-4.7",
    "claude-opus-4-8",
    "claude-opus-4.8",
  ]
  .iter()
  .any(|prefix| has_version_prefix(normalized, prefix))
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
  is_claude_5_family(&normalized)
    || is_claude_mythos_preview(&normalized)
    || is_claude_4_7_or_4_8(&normalized)
    || is_claude_4_6_family(&normalized)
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

/// Encode Anthropic `thinking` (and optional `output_config`) after applying
/// model reasoning capability & policy gating and checking tool-choice
/// compatibility.
///
/// Manual extended thinking (`thinking: {"type": "enabled", ...}`, used on
/// models without adaptive thinking such as Claude 4.5 / 3.7) is incompatible
/// with forced `tool_choice` (`any` / `tool`) on the Anthropic Messages API
/// (HTTP 400). When the effective `tool_choice` is forced and the model uses
/// manual extended thinking, `thinking` is suppressed. Adaptive thinking
/// models (and models whose forced `tool_choice` is downgraded to `auto` by
/// [`encode_tool_choice`]) keep their encoded thinking parameters intact.
#[must_use]
pub fn encode_thinking_for_tool_choice(
  model: &str,
  reasoning: Option<&Value>,
  tool_choice: Option<&CoreToolChoice>,
) -> Option<AnthropicThinkingParams> {
  if !uses_adaptive_thinking(model) && model_supports_forced_tool_choice(model) && is_forced_tool_choice(tool_choice) {
    return None;
  }
  encode_thinking(model, reasoning)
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
  let mut id_normalizer = AnthropicToolCallIdNormalizer::from_messages(&request.messages);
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
          .map(|content| core_content_to_anthropic(content, false, None)),
      );
    } else {
      if request
        .prompt_cache
        .as_ref()
        .is_some_and(|cache| cache.breakpoints.contains(&index))
      {
        message_breakpoints.push(messages.len());
      }
      messages.push(core_message_to_anthropic(message, &mut id_normalizer));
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
  if let Some(tool_choice) = encode_tool_choice(&request.model, request.tool_choice.as_ref()) {
    payload.insert("tool_choice".to_string(), tool_choice);
  }
  if let Some(params) =
    encode_thinking_for_tool_choice(&request.model, request.reasoning.as_ref(), request.tool_choice.as_ref())
  {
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
  !is_claude_5_family(&normalized) && !is_claude_mythos_preview(&normalized) && !is_claude_4_7_or_4_8(&normalized)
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
      "claude-mythos-5",
      "claude-mythos-5-1",
      "claude-mythos-5-2",
      "anthropic/claude-mythos-5.2",
      "claude-mythos-preview",
      "claude-opus-5",
      "claude-opus-5-5",
      "anthropic/claude-opus-5.5",
      "claude-opus-5-5@20260801",
      "claude-sonnet-5",
      "claude-haiku-5",
      "claude-sonnet-5-5",
      "claude-haiku-5-5",
      "anthropic/claude-sonnet-5.5",
      "anthropic/claude-haiku-5.5",
      "claude-opus-4-8",
      "claude-opus-4-8@20260801",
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

  #[test]
  fn encode_tool_choice_and_thinking_follow_anthropic_forced_tool_rules() {
    use crate::core::ReasoningConfig;

    let default_only_minimal = Some(ReasoningConfig::default_only_effort("minimal").to_value());
    let explicit_medium = Some(ReasoningConfig::explicit_effort("medium").to_value());
    let explicit_budget = Some(ReasoningConfig::explicit_budget(8000).to_value());

    let forced_required = Some(CoreToolChoice::Mode(CoreToolChoiceMode::Required));
    let forced_specific = Some(CoreToolChoice::Specific {
      name: "byok_probe".to_string(),
    });
    let auto_choice = Some(CoreToolChoice::Mode(CoreToolChoiceMode::Auto));
    let none_choice = Some(CoreToolChoice::Mode(CoreToolChoiceMode::None));

    // 1. Models that unconditionally reject forced tool_choice downgrade
    //    Required/Specific -> {"type":"auto"} while preserving Auto/None and
    //    adaptive thinking.
    for model in [
      "claude-opus-5-5",
      "claude-opus-5.5",
      "anthropic/claude-opus-5.5",
      "claude-opus-5-5@20260801",
      "claude-opus-5-5-20260801",
      "claude-sonnet-5-5",
      "claude-sonnet-5.5",
      "anthropic/claude-sonnet-5.5",
      "claude-sonnet-5-5@20260801",
      "claude-fable-5-2",
      "claude-fable-5.2",
      "anthropic/claude-fable-5.2",
      "claude-fable-5-2@20260801",
      "claude-mythos-5-2",
      "claude-mythos-5.2",
      "anthropic/claude-mythos-5.2",
      "claude-mythos-5-2@20260801",
      "claude-fable-5-1",
      "claude-fable-5.1",
      "claude-mythos-5-1",
      "claude-mythos-5.1",
    ] {
      assert!(!model_supports_forced_tool_choice(model), "{model}");
      assert_eq!(
        encode_tool_choice(model, forced_required.as_ref()),
        Some(json!({ "type": "auto" })),
        "required downgraded for {model}"
      );
      assert_eq!(
        encode_tool_choice(model, forced_specific.as_ref()),
        Some(json!({ "type": "auto" })),
        "specific downgraded for {model}"
      );
      assert_eq!(
        encode_tool_choice(model, auto_choice.as_ref()),
        Some(json!({ "type": "auto" })),
        "auto preserved for {model}"
      );
      assert_eq!(
        encode_tool_choice(model, none_choice.as_ref()),
        Some(json!({ "type": "none" })),
        "none preserved for {model}"
      );
      assert_eq!(encode_tool_choice(model, None), None, "absent preserved for {model}");

      let payload = encode(
        &CoreRequest {
          model: model.to_string(),
          tool_choice: forced_specific.clone(),
          reasoning: default_only_minimal.clone(),
          ..request_with_single_content(
            CoreRole::User,
            CoreContent::Text {
              text: "Call byok_probe.".to_string(),
            },
          )
        },
        false,
      );
      assert_eq!(payload["tool_choice"], json!({ "type": "auto" }), "{model}");
      assert_eq!(payload["thinking"], json!({ "type": "adaptive" }), "{model}");
      assert_eq!(payload["output_config"], json!({ "effort": "low" }), "{model}");
    }

    // 2. Adaptive models that support forced tool_choice keep any/tool AND keep
    //    adaptive thinking (API skips thinking block on forced tool turn).
    for (model, reasoning, expected_effort) in [
      ("claude-haiku-5-5", default_only_minimal.clone(), "low"),
      ("anthropic/claude-haiku-5.5", default_only_minimal.clone(), "low"),
      ("claude-opus-5", default_only_minimal.clone(), "low"),
      ("claude-opus-5@20260501", default_only_minimal.clone(), "low"),
      ("claude-sonnet-5", default_only_minimal.clone(), "low"),
      ("claude-fable-5", default_only_minimal.clone(), "low"),
      ("claude-mythos-5", default_only_minimal.clone(), "low"),
      ("claude-mythos-preview", default_only_minimal.clone(), "low"),
      ("claude-opus-4-8", explicit_medium.clone(), "medium"),
      ("claude-opus-4-7", explicit_medium.clone(), "medium"),
      ("claude-opus-4-6", explicit_medium.clone(), "medium"),
      ("claude-sonnet-4-6", explicit_medium.clone(), "medium"),
      ("anthropic/claude-sonnet-4.6", explicit_medium.clone(), "medium"),
    ] {
      assert!(model_supports_forced_tool_choice(model), "{model}");
      assert_eq!(
        encode_tool_choice(model, forced_required.as_ref()),
        Some(json!({ "type": "any" })),
        "required kept for {model}"
      );
      assert_eq!(
        encode_tool_choice(model, forced_specific.as_ref()),
        Some(json!({ "type": "tool", "name": "byok_probe" })),
        "specific kept for {model}"
      );

      let payload = encode(
        &CoreRequest {
          model: model.to_string(),
          tool_choice: forced_specific.clone(),
          reasoning,
          ..request_with_single_content(
            CoreRole::User,
            CoreContent::Text {
              text: "Call byok_probe.".to_string(),
            },
          )
        },
        false,
      );
      assert_eq!(
        payload["tool_choice"],
        json!({ "type": "tool", "name": "byok_probe" }),
        "{model}"
      );
      assert_eq!(payload["thinking"], json!({ "type": "adaptive" }), "{model}");
      assert_eq!(
        payload["output_config"],
        json!({ "effort": expected_effort }),
        "{model}"
      );
    }

    // 3. Manual extended-thinking models (non-adaptive) suppress thinking when
    //    tool_choice is forced (any/tool), and preserve thinking when
    //    tool_choice is auto/none/absent.
    for model in [
      "claude-haiku-4-5-20251001",
      "claude-haiku-4-5@20251001",
      "claude-sonnet-4-5-20250929",
      "claude-opus-4-5-20251101",
      "claude-3-7-sonnet-20250219",
    ] {
      assert!(model_supports_forced_tool_choice(model), "{model}");
      // Legacy encode_thinking stays 100% backwards compatible.
      assert_eq!(
        encode_thinking(model, explicit_budget.as_ref()),
        Some(AnthropicThinkingParams {
          thinking: json!({ "type": "enabled", "budget_tokens": 8000 }),
          output_config: None,
        }),
        "encode_thinking unchanged for {model}"
      );

      for (choice, expected_tool_choice) in [
        (&forced_required, json!({ "type": "any" })),
        (&forced_specific, json!({ "type": "tool", "name": "byok_probe" })),
      ] {
        assert_eq!(
          encode_thinking_for_tool_choice(model, explicit_budget.as_ref(), choice.as_ref()),
          None,
          "manual thinking suppressed on forced tool_choice for {model}"
        );
        let payload = encode(
          &CoreRequest {
            model: model.to_string(),
            tool_choice: choice.clone(),
            reasoning: explicit_budget.clone(),
            ..request_with_single_content(
              CoreRole::User,
              CoreContent::Text {
                text: "Call byok_probe.".to_string(),
              },
            )
          },
          false,
        );
        assert_eq!(payload["tool_choice"], expected_tool_choice, "{model}");
        assert!(payload.get("thinking").is_none(), "thinking omitted for {model}");
      }

      for choice in [&auto_choice, &none_choice, &None] {
        let payload = encode(
          &CoreRequest {
            model: model.to_string(),
            tool_choice: choice.clone(),
            reasoning: explicit_budget.clone(),
            ..request_with_single_content(
              CoreRole::User,
              CoreContent::Text {
                text: "Think first.".to_string(),
              },
            )
          },
          false,
        );
        assert_eq!(
          payload["thinking"],
          json!({ "type": "enabled", "budget_tokens": 8000 }),
          "manual thinking preserved on non-forced tool_choice for {model}"
        );
      }
    }
  }

  #[test]
  fn encode_should_normalize_tool_call_ids_for_anthropic_pattern() {
    let is_valid = |id: &str| !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');

    // 1. Valid IDs preserved verbatim; invalid IDs sanitized and paired 1:1
    //    with tool_result
    let cases = [
      ("valid_anthropic_id", "toolu_01ABC-xyz_123", Some("toolu_01ABC-xyz_123")),
      ("gemini_colon_id", "doc_search:0", None),
      ("dotted_gateway_id", "functions.doc_search:1", None),
      ("spaces_and_symbols", "mcp/doc search|2", None),
      ("empty_id", "", None),
      ("symbols_only", ":::", None),
    ];

    for (label, raw_id, expected_exact) in cases {
      let request = CoreRequest {
        model: "claude-sonnet-5".to_string(),
        messages: vec![
          CoreMessage {
            role: CoreRole::User,
            content: vec![CoreContent::Text {
              text: "search docs".to_string(),
            }],
          },
          CoreMessage {
            role: CoreRole::Assistant,
            content: vec![CoreContent::ToolCall {
              call_id: raw_id.to_string(),
              name: "doc_search".to_string(),
              arguments: json!({ "query": "test" }),
              thought: None,
            }],
          },
          CoreMessage {
            role: CoreRole::Tool,
            content: vec![CoreContent::ToolResult {
              call_id: raw_id.to_string(),
              output: json!({ "hits": 1 }),
              is_error: Some(false),
            }],
          },
        ],
        stream: false,
        max_tokens: Some(256),
        temperature: None,
        tools: vec![],
        tool_choice: None,
        include: None,
        reasoning: None,
        response_schema: None,
        prompt_cache: None,
        parallel_tool_calls: None,
      };

      let payload = encode(&request, false);
      let tool_use_id = payload["messages"][1]["content"][0]["id"].as_str().unwrap();
      let tool_result_id = payload["messages"][2]["content"][0]["tool_use_id"].as_str().unwrap();

      assert!(is_valid(tool_use_id), "{label}: invalid tool_use.id `{tool_use_id}`");
      assert_eq!(tool_use_id, tool_result_id, "{label}: mismatched pair");
      if let Some(expected) = expected_exact {
        assert_eq!(tool_use_id, expected, "{label}: valid id must be preserved verbatim");
      }
    }

    // 2. Collision avoidance between sanitized invalid IDs and existing valid
    //    IDs + repeated multi-turn IDs
    let request = CoreRequest {
      model: "claude-sonnet-5".to_string(),
      messages: vec![
        CoreMessage {
          role: CoreRole::User,
          content: vec![CoreContent::Text {
            text: "How many docs?".to_string(),
          }],
        },
        CoreMessage {
          role: CoreRole::Assistant,
          content: vec![
            CoreContent::ToolCall {
              call_id: "doc_search:0".to_string(),
              name: "doc_search".to_string(),
              arguments: json!({ "query": "a" }),
              thought: None,
            },
            CoreContent::ToolCall {
              call_id: "doc_search.0".to_string(),
              name: "doc_search".to_string(),
              arguments: json!({ "query": "b" }),
              thought: None,
            },
            CoreContent::ToolCall {
              call_id: "doc_search_0".to_string(),
              name: "doc_search".to_string(),
              arguments: json!({ "query": "c" }),
              thought: None,
            },
          ],
        },
        CoreMessage {
          role: CoreRole::Tool,
          content: vec![CoreContent::ToolResult {
            call_id: "doc_search.0".to_string(),
            output: json!({ "which": "b" }),
            is_error: None,
          }],
        },
        CoreMessage {
          role: CoreRole::Tool,
          content: vec![CoreContent::ToolResult {
            call_id: "doc_search:0".to_string(),
            output: json!({ "which": "a" }),
            is_error: None,
          }],
        },
        CoreMessage {
          role: CoreRole::Tool,
          content: vec![CoreContent::ToolResult {
            call_id: "doc_search_0".to_string(),
            output: json!({ "which": "c" }),
            is_error: None,
          }],
        },
        // Repeated tool call in a second round reusing the same raw call_id
        CoreMessage {
          role: CoreRole::Assistant,
          content: vec![CoreContent::ToolCall {
            call_id: "doc_search:0".to_string(),
            name: "doc_search".to_string(),
            arguments: json!({ "query": "d" }),
            thought: None,
          }],
        },
        CoreMessage {
          role: CoreRole::Tool,
          content: vec![CoreContent::ToolResult {
            call_id: "doc_search:0".to_string(),
            output: json!({ "which": "d" }),
            is_error: None,
          }],
        },
      ],
      stream: false,
      max_tokens: Some(256),
      temperature: None,
      tools: vec![],
      tool_choice: None,
      include: None,
      reasoning: None,
      response_schema: None,
      prompt_cache: None,
      parallel_tool_calls: None,
    };

    let payload = encode(&request, false);
    let id_colon = payload["messages"][1]["content"][0]["id"].as_str().unwrap();
    let id_dot = payload["messages"][1]["content"][1]["id"].as_str().unwrap();
    let id_valid = payload["messages"][1]["content"][2]["id"].as_str().unwrap();
    let id_round2 = payload["messages"][5]["content"][0]["id"].as_str().unwrap();

    let res_dot = payload["messages"][2]["content"][0]["tool_use_id"].as_str().unwrap();
    let res_colon = payload["messages"][3]["content"][0]["tool_use_id"].as_str().unwrap();
    let res_valid = payload["messages"][4]["content"][0]["tool_use_id"].as_str().unwrap();
    let res_round2 = payload["messages"][6]["content"][0]["tool_use_id"].as_str().unwrap();

    for id in [id_colon, id_dot, id_valid, id_round2] {
      assert!(is_valid(id), "invalid normalized id: `{id}`");
    }
    assert_eq!(id_valid, "doc_search_0", "existing valid id must stay intact");
    assert_eq!(
      std::collections::HashSet::from([id_colon, id_dot, id_valid, id_round2]).len(),
      4,
      "all tool_use.id values must be unique"
    );
    assert_eq!(res_colon, id_colon);
    assert_eq!(res_dot, id_dot);
    assert_eq!(res_valid, id_valid);
    assert_eq!(res_round2, id_round2);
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
