use serde_json::Value;

use super::{
  CoreAttachmentKind, CoreContent, CoreMessage, CoreRole, CoreTimings, CoreUsage, ProtocolError, get_cached_tokens,
  get_detail_tokens, get_u32_or, stringify_json,
};
use crate::core::{is_media_type_token, parse_base64_data_uri};

pub(crate) fn parse_role(role: &str, field: &'static str) -> Result<CoreRole, ProtocolError> {
  match role {
    "system" | "developer" => Ok(CoreRole::System),
    "user" => Ok(CoreRole::User),
    "assistant" => Ok(CoreRole::Assistant),
    "tool" => Ok(CoreRole::Tool),
    _ => Err(ProtocolError::InvalidRequest {
      field,
      message: format!("unsupported role `{role}`"),
    }),
  }
}

pub(crate) fn parse_role_lossy(role: &str) -> CoreRole {
  match role {
    "system" | "developer" => CoreRole::System,
    "user" => CoreRole::User,
    "tool" => CoreRole::Tool,
    _ => CoreRole::Assistant,
  }
}

pub(crate) fn core_role_to_string(role: &CoreRole) -> &'static str {
  match role {
    CoreRole::System => "system",
    CoreRole::User => "user",
    CoreRole::Assistant => "assistant",
    CoreRole::Tool => "tool",
  }
}

pub(crate) fn infer_media_type_from_url(url: &str) -> &'static str {
  let normalized = url.split('?').next().unwrap_or(url).to_ascii_lowercase();

  if normalized.ends_with(".png") {
    "image/png"
  } else if normalized.ends_with(".jpg") || normalized.ends_with(".jpeg") {
    "image/jpeg"
  } else if normalized.ends_with(".webp") {
    "image/webp"
  } else if normalized.ends_with(".gif") {
    "image/gif"
  } else if normalized.ends_with(".bmp") {
    "image/bmp"
  } else if normalized.ends_with(".svg") {
    "image/svg+xml"
  } else if normalized.ends_with(".mp3") {
    "audio/mpeg"
  } else if normalized.ends_with(".opus") {
    "audio/opus"
  } else if normalized.ends_with(".wav") {
    "audio/wav"
  } else if normalized.ends_with(".m4a") {
    "audio/mp4"
  } else if normalized.ends_with(".ogg") || normalized.ends_with(".oga") {
    "audio/ogg"
  } else if normalized.ends_with(".aac") {
    "audio/aac"
  } else if normalized.ends_with(".flac") {
    "audio/flac"
  } else if normalized.ends_with(".pdf") {
    "application/pdf"
  } else {
    "application/octet-stream"
  }
}

pub(crate) fn message_token_estimate(message: &CoreMessage) -> u32 {
  let mut text = String::new();
  for content in &message.content {
    match content {
      CoreContent::Text { text: value } => text.push_str(value),
      CoreContent::Reasoning { text: value, .. } => text.push_str(value),
      CoreContent::ToolCall { name, arguments, .. } => {
        text.push_str(name);
        text.push_str(&stringify_json(arguments));
      }
      CoreContent::ToolResult { output, .. } => text.push_str(&stringify_json(output)),
      CoreContent::Image { .. } | CoreContent::Audio { .. } | CoreContent::File { .. } => {}
    }
  }
  let chars = text.chars().count() as u32;
  (chars / 4).max(1)
}

fn source_media_type(source: &Value) -> Option<String> {
  if let Some(media_type) = source
    .as_object()
    .and_then(|object| {
      object
        .get("media_type")
        .or_else(|| object.get("mime_type"))
        .or_else(|| object.get("mimeType"))
    })
    .and_then(Value::as_str)
  {
    return Some(
      media_type
        .split(';')
        .next()
        .unwrap_or(media_type)
        .trim()
        .to_ascii_lowercase(),
    );
  }

  let url = match source {
    Value::String(url) => Some(url.as_str()),
    Value::Object(object) => object.get("url").and_then(Value::as_str),
    _ => None,
  }?;
  let data_url = url.strip_prefix("data:")?;
  let (meta, _) = data_url.split_once(',')?;
  Some(
    meta
      .split(';')
      .next()
      .unwrap_or("application/octet-stream")
      .trim()
      .to_ascii_lowercase(),
  )
}

fn kind_from_url(url: &str) -> Option<CoreAttachmentKind> {
  let normalized = url.split('?').next().unwrap_or(url).to_ascii_lowercase();
  let media_type = infer_media_type_from_url(url);

  if media_type.starts_with("image/") {
    Some(CoreAttachmentKind::Image)
  } else if media_type.starts_with("audio/") {
    Some(CoreAttachmentKind::Audio)
  } else if normalized.contains('.') {
    Some(CoreAttachmentKind::File)
  } else {
    None
  }
}

fn attachment_kind_from_source(source: &Value, default_kind: CoreAttachmentKind) -> CoreAttachmentKind {
  if let Some(media_type) = source_media_type(source) {
    if media_type.starts_with("image/") {
      return CoreAttachmentKind::Image;
    }
    if media_type.starts_with("audio/") {
      return CoreAttachmentKind::Audio;
    }
    return CoreAttachmentKind::File;
  }

  let url = match source {
    Value::String(url) => Some(url.as_str()),
    Value::Object(object) => object.get("url").and_then(Value::as_str),
    _ => None,
  };
  url.and_then(kind_from_url).unwrap_or(default_kind)
}

pub(crate) fn attachment_content_from_source(source: Value, default_kind: CoreAttachmentKind) -> CoreContent {
  CoreContent::from_attachment(attachment_kind_from_source(&source, default_kind), source)
}

/// Inline base64 payload of an attachment source as `(media_type, data)`:
/// an object with `data` (raw base64 or a base64 data URI) and
/// `media_type`/`mime_type`/`mimeType`, an object whose `url` is a base64
/// data URI, or a bare base64 data URI string. An empty payload or a malformed
/// media type yields `None`.
pub(crate) fn inline_base64_source(source: &Value) -> Option<(String, String)> {
  match source {
    Value::String(url) => parse_base64_data_uri(url),
    Value::Object(object) => {
      if let Some(Value::String(data)) = object.get("data") {
        if data.starts_with("data:") {
          return parse_base64_data_uri(data);
        }
        let media_type = ["media_type", "mime_type", "mimeType"]
          .iter()
          .find_map(|key| object.get(*key).and_then(Value::as_str))?;
        return (!data.is_empty() && is_media_type_token(media_type)).then(|| (media_type.to_string(), data.clone()));
      }
      object
        .get("url")
        .and_then(Value::as_str)
        .and_then(parse_base64_data_uri)
    }
    _ => None,
  }
}

pub(crate) fn attachment_source(content: &CoreContent) -> Option<(&Value, CoreAttachmentKind)> {
  Some((content.attachment_source()?, content.attachment_kind()?))
}

fn timings_from_openai(usage: &Value) -> Option<CoreTimings> {
  let object = usage.get("vf_timings")?.as_object()?;
  let get_f64 = |key: &str| {
    object
      .get(key)
      .and_then(Value::as_f64)
      .filter(|value| value.is_finite())
  };
  let timings = CoreTimings {
    queue_ms: get_f64("queue_ms"),
    prefill_ms: get_f64("prefill_ms"),
    decode_ms: get_f64("decode_ms"),
    prefill_tokens: object
      .get("prefill_tokens")
      .and_then(Value::as_u64)
      .and_then(|raw| u32::try_from(raw).ok()),
    prefill_tok_s: get_f64("prefill_tok_s"),
    decode_tok_s: get_f64("decode_tok_s"),
  };
  (timings != CoreTimings::default()).then_some(timings)
}

pub(crate) fn usage_from_openai(usage: Option<&Value>, prompt_estimate: u32, completion_estimate: u32) -> CoreUsage {
  let reported = usage.is_some_and(|usage| !usage.is_null());
  let usage = usage.unwrap_or(&Value::Null);
  let prompt_tokens = get_u32_or(usage, "prompt_tokens", prompt_estimate);
  let completion_tokens = get_u32_or(usage, "completion_tokens", completion_estimate);
  let total_tokens = get_u32_or(usage, "total_tokens", prompt_tokens.saturating_add(completion_tokens));
  let cached_tokens = get_cached_tokens(usage, &["prompt_tokens_details", "input_tokens_details"]);
  let cache_write_tokens = get_detail_tokens(
    usage,
    &["prompt_tokens_details", "input_tokens_details"],
    "cache_write_tokens",
  );
  let reasoning_tokens = get_detail_tokens(
    usage,
    &["completion_tokens_details", "output_tokens_details"],
    "reasoning_tokens",
  );
  let timings = timings_from_openai(usage);

  CoreUsage {
    prompt_tokens,
    completion_tokens,
    total_tokens,
    cached_tokens,
    cache_write_tokens,
    reasoning_tokens,
    timings,
    reported,
    final_reported: false,
  }
}

pub(crate) fn map_anthropic_finish_reason(reason: &str) -> String {
  match reason {
    "end_turn" | "stop_sequence" => "stop".to_string(),
    "max_tokens" => "length".to_string(),
    other => other.to_string(),
  }
}

pub(crate) fn map_responses_finish_reason(status: Option<&str>, finish_reason: Option<&str>) -> String {
  if let Some(reason) = finish_reason {
    return match reason {
      "max_output_tokens" => "length".to_string(),
      other => other.to_string(),
    };
  }

  match status {
    Some("requires_action") => "tool_calls".to_string(),
    Some("incomplete") => "length".to_string(),
    _ => "stop".to_string(),
  }
}

pub(crate) fn usage_from_responses(usage: Option<&Value>, prompt_estimate: u32, completion_estimate: u32) -> CoreUsage {
  let reported = usage.is_some_and(|usage| !usage.is_null());
  let usage = usage.unwrap_or(&Value::Null);
  let prompt_tokens = get_u32_or(usage, "input_tokens", prompt_estimate);
  let completion_tokens = get_u32_or(usage, "output_tokens", completion_estimate);
  let total_tokens = get_u32_or(usage, "total_tokens", prompt_tokens.saturating_add(completion_tokens));
  let cached_tokens = get_cached_tokens(usage, &["input_tokens_details"]);
  let cache_write_tokens = get_detail_tokens(usage, &["input_tokens_details"], "cache_write_tokens");
  let reasoning_tokens = get_detail_tokens(usage, &["output_tokens_details"], "reasoning_tokens");
  let timings = timings_from_openai(usage);

  CoreUsage {
    prompt_tokens,
    completion_tokens,
    total_tokens,
    cached_tokens,
    cache_write_tokens,
    reasoning_tokens,
    timings,
    reported,
    final_reported: false,
  }
}

pub(crate) fn usage_from_anthropic(usage: Option<&Value>, prompt_estimate: u32, completion_estimate: u32) -> CoreUsage {
  let reported = usage.is_some_and(|usage| !usage.is_null());
  let usage = usage.unwrap_or(&Value::Null);
  let input_tokens = get_u32_or(usage, "input_tokens", prompt_estimate);
  let output_tokens = get_u32_or(usage, "output_tokens", completion_estimate);
  let cache_read_input_tokens = get_u32_or(usage, "cache_read_input_tokens", 0);
  let cache_creation_input_tokens = get_u32_or(usage, "cache_creation_input_tokens", 0);
  let prompt_tokens = input_tokens
    .saturating_add(cache_read_input_tokens)
    .saturating_add(cache_creation_input_tokens);
  let completion_tokens = output_tokens;
  let total_tokens = prompt_tokens.saturating_add(completion_tokens);

  CoreUsage {
    prompt_tokens,
    completion_tokens,
    total_tokens,
    cached_tokens: (cache_read_input_tokens > 0).then_some(cache_read_input_tokens),
    cache_write_tokens: (cache_creation_input_tokens > 0).then_some(cache_creation_input_tokens),
    reasoning_tokens: None,
    timings: None,
    reported,
    final_reported: false,
  }
}

pub(crate) fn map_gemini_finish_reason(reason: &str) -> String {
  match reason {
    "FINISH_REASON_MAX_TOKENS" => "length".to_string(),
    "FINISH_REASON_STOP" | "STOP" | "MAX_TOKENS" => {
      if reason == "MAX_TOKENS" {
        "length".to_string()
      } else {
        "stop".to_string()
      }
    }
    "FINISH_REASON_UNSPECIFIED" | "FINISH_REASON_OTHER" => "stop".to_string(),
    "FINISH_REASON_MALFORMED_FUNCTION_CALL" => "tool_calls".to_string(),
    other => other
      .strip_prefix("FINISH_REASON_")
      .unwrap_or(other)
      .to_ascii_lowercase(),
  }
}

pub(crate) fn usage_from_gemini(usage: Option<&Value>, prompt_estimate: u32, completion_estimate: u32) -> CoreUsage {
  let reported = usage.is_some_and(|usage| !usage.is_null());
  let usage = usage.unwrap_or(&Value::Null);
  let prompt_tokens = get_u32_or(usage, "promptTokenCount", prompt_estimate);
  let completion_tokens = get_u32_or(usage, "candidatesTokenCount", completion_estimate);
  let reasoning_tokens = get_u32_or(usage, "thoughtsTokenCount", 0);
  let total_tokens = get_u32_or(
    usage,
    "totalTokenCount",
    prompt_tokens
      .saturating_add(completion_tokens)
      .saturating_add(reasoning_tokens),
  );
  let cached_tokens = get_u32_or(usage, "cachedContentTokenCount", 0);

  CoreUsage {
    prompt_tokens,
    completion_tokens,
    total_tokens,
    cached_tokens: (cached_tokens > 0).then_some(cached_tokens),
    cache_write_tokens: None,
    reasoning_tokens: (reasoning_tokens > 0).then_some(reasoning_tokens),
    timings: None,
    reported,
    final_reported: false,
  }
}

/// Why the tool calls of one response can not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ToolBatchError {
  /// Two calls share an id, so their results could not be told apart.
  RepeatedId(String),
  /// A call states JSON `null` as its arguments.
  NullArguments(String),
}

impl ToolBatchError {
  pub(crate) fn code(&self) -> &'static str {
    match self {
      Self::RepeatedId(_) => "duplicate_tool_call",
      Self::NullArguments(_) => "invalid_tool_arguments",
    }
  }
}

impl std::fmt::Display for ToolBatchError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::RepeatedId(id) => write!(f, "tool call id `{id}` appears more than once in one response"),
      Self::NullArguments(call) => write!(f, "tool call `{call}` has null arguments"),
    }
  }
}

/// Checks the tool calls of one response before any of them can run: no two
/// calls share an id and no call states `null` arguments. Each call is its id
/// and its decoded arguments. Response decoders apply it to the decoded
/// message, stream parsers to every batch they publish, so one rule decides.
pub(crate) fn check_tool_batch<'a>(
  calls: impl IntoIterator<Item = (&'a str, &'a Value)>,
) -> Result<(), ToolBatchError> {
  let mut ids = std::collections::HashSet::new();
  for (id, arguments) in calls {
    if !ids.insert(id) {
      return Err(ToolBatchError::RepeatedId(id.to_string()));
    }
    if arguments.is_null() {
      return Err(ToolBatchError::NullArguments(id.to_string()));
    }
  }
  Ok(())
}

/// [`check_tool_batch`] over the tool calls of a decoded response message.
pub(crate) fn check_response_tool_calls(message: &CoreMessage, field: &'static str) -> Result<(), ProtocolError> {
  check_tool_batch(message.content.iter().filter_map(|content| match content {
    CoreContent::ToolCall { call_id, arguments, .. } => Some((call_id.as_str(), arguments)),
    _ => None,
  }))
  .map_err(|error| ProtocolError::InvalidResponse {
    field,
    message: error.to_string(),
  })
}

#[cfg(test)]
mod tests {
  use serde_json::json;

  use super::*;

  #[test]
  fn should_infer_attachment_kind_from_media_type_and_url() {
    let pdf = attachment_content_from_source(
      json!({ "url": "https://example.com/manual.pdf" }),
      CoreAttachmentKind::Image,
    );
    let audio = attachment_content_from_source(
      json!({ "data": "Zm9v", "media_type": "audio/wav" }),
      CoreAttachmentKind::File,
    );

    assert!(matches!(pdf, CoreContent::File { .. }));
    assert!(matches!(audio, CoreContent::Audio { .. }));
  }

  #[test]
  fn should_extract_inline_base64_sources() {
    let expected = Some(("image/png".to_string(), "iVBORw0KGgo=".to_string()));
    assert_eq!(
      inline_base64_source(&json!({ "data": "iVBORw0KGgo=", "media_type": "image/png" })),
      expected
    );
    assert_eq!(
      inline_base64_source(&json!({ "data": "iVBORw0KGgo=", "mime_type": "image/png" })),
      expected
    );
    assert_eq!(
      inline_base64_source(&json!({ "data": "data:image/png;base64,iVBORw0KGgo=" })),
      expected
    );
    assert_eq!(
      inline_base64_source(&json!({ "url": "data:image/png;base64,iVBORw0KGgo=" })),
      expected
    );
    assert_eq!(
      inline_base64_source(&json!("data:image/png;base64,iVBORw0KGgo=")),
      expected
    );
    assert_eq!(
      inline_base64_source(&json!({ "url": "https://example.com/a.png" })),
      None
    );
    assert_eq!(inline_base64_source(&json!("data:text/plain,hello")), None);
    assert_eq!(inline_base64_source(&json!({ "data": "iVBORw0KGgo=" })), None);
    assert_eq!(inline_base64_source(&json!("data:image/png;base64,")), None);
    assert_eq!(
      inline_base64_source(&json!({ "data": "data:;base64,iVBORw0KGgo=" })),
      None
    );
    assert_eq!(
      inline_base64_source(&json!({ "data": "", "media_type": "image/png" })),
      None
    );
    assert_eq!(
      inline_base64_source(&json!({ "data": "iVBORw0KGgo=", "media_type": "image/png;x=1" })),
      None
    );
    assert_eq!(
      inline_base64_source(&json!({ "data": "iVBORw0KGgo=", "media_type": "image/png\r\nX: 1" })),
      None
    );
  }

  #[test]
  fn should_map_cache_write_and_reasoning_usage() {
    let anthropic = usage_from_anthropic(
      Some(&json!({
        "input_tokens": 5,
        "output_tokens": 7,
        "cache_read_input_tokens": 11,
        "cache_creation_input_tokens": 13
      })),
      0,
      0,
    );
    assert_eq!(anthropic.prompt_tokens, 29);
    assert_eq!(anthropic.cached_tokens, Some(11));
    assert_eq!(anthropic.cache_write_tokens, Some(13));
    assert_eq!(anthropic.reasoning_tokens, None);

    let chat = usage_from_openai(
      Some(&json!({
        "prompt_tokens": 20,
        "completion_tokens": 9,
        "total_tokens": 29,
        "prompt_tokens_details": { "cached_tokens": 4, "cache_write_tokens": 6 },
        "completion_tokens_details": { "reasoning_tokens": 3 }
      })),
      0,
      0,
    );
    assert_eq!(chat.cached_tokens, Some(4));
    assert_eq!(chat.cache_write_tokens, Some(6));
    assert_eq!(chat.reasoning_tokens, Some(3));

    let responses = usage_from_responses(
      Some(&json!({
        "input_tokens": 20,
        "output_tokens": 9,
        "total_tokens": 29,
        "input_tokens_details": { "cached_tokens": 4 },
        "output_tokens_details": { "reasoning_tokens": 5 }
      })),
      0,
      0,
    );
    assert_eq!(responses.cached_tokens, Some(4));
    assert_eq!(responses.cache_write_tokens, None);
    assert_eq!(responses.reasoning_tokens, Some(5));

    let gemini = usage_from_gemini(
      Some(&json!({
        "promptTokenCount": 20,
        "candidatesTokenCount": 9,
        "thoughtsTokenCount": 8,
        "totalTokenCount": 37,
        "cachedContentTokenCount": 4
      })),
      0,
      0,
    );
    assert_eq!(gemini.cached_tokens, Some(4));
    assert_eq!(gemini.reasoning_tokens, Some(8));
    assert_eq!(gemini.completion_tokens, 9);
    assert_eq!(gemini.total_tokens, 37);

    let legacy: CoreUsage = serde_json::from_value(json!({
      "prompt_tokens": 1,
      "completion_tokens": 2,
      "total_tokens": 3,
      "cached_tokens": 1
    }))
    .unwrap();
    assert_eq!(legacy.cache_write_tokens, None);
    assert_eq!(legacy.reasoning_tokens, None);
    let encoded = serde_json::to_value(&legacy).unwrap();
    assert!(encoded.get("cache_write_tokens").is_none());
    assert!(encoded.get("reasoning_tokens").is_none());
    assert!(encoded.get("timings").is_none());
  }

  #[test]
  fn should_parse_vf_timings_from_openai_and_responses_usage() {
    let raw_timings = json!({
      "queue_ms": 1.5,
      "prefill_ms": 42.25,
      "decode_ms": 180.5,
      "prefill_tokens": 512,
      "prefill_tok_s": 12118.3,
      "decode_tok_s": 95.2
    });
    let expected = Some(CoreTimings {
      queue_ms: Some(1.5),
      prefill_ms: Some(42.25),
      decode_ms: Some(180.5),
      prefill_tokens: Some(512),
      prefill_tok_s: Some(12118.3),
      decode_tok_s: Some(95.2),
    });

    let chat = usage_from_openai(
      Some(&json!({
        "prompt_tokens": 512,
        "completion_tokens": 18,
        "total_tokens": 530,
        "vf_timings": raw_timings
      })),
      0,
      0,
    );
    assert_eq!(chat.timings, expected);

    let responses = usage_from_responses(
      Some(&json!({
        "input_tokens": 512,
        "output_tokens": 18,
        "total_tokens": 530,
        "vf_timings": raw_timings
      })),
      0,
      0,
    );
    assert_eq!(responses.timings, expected);

    let empty_timings = usage_from_responses(
      Some(&json!({
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "vf_timings": {}
      })),
      0,
      0,
    );
    assert_eq!(empty_timings.timings, None);
  }
}
