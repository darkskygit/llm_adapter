#[cfg(feature = "schema")]
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::protocol::ProtocolError;

#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoreRole {
  System,
  User,
  Assistant,
  Tool,
}

#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CoreContent {
  Text {
    text: String,
  },
  Reasoning {
    text: String,
    /// Opaque provider continuation state that must be sent back verbatim:
    /// the Anthropic thinking `signature` (the `redacted_thinking` `data` when
    /// `redacted`), the Gemini `thoughtSignature`, or the OpenAI Responses
    /// `encrypted_content`. A Gemini signature carried by a non-thought part
    /// is kept as an empty-text block right after that part.
    #[serde(skip_serializing_if = "Option::is_none")]
    signature: Option<String>,
    /// Provider item id of the reasoning block (OpenAI Responses `rs_*`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    /// Anthropic `redacted_thinking` block: `text` is empty and `signature`
    /// holds the encrypted `data`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    redacted: bool,
    /// Protocol that produced `signature`/`id`. Request encoders replay
    /// continuation state only to the protocol it came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    origin: Option<ReasoningOrigin>,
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
  Image {
    source: Value,
  },
  Audio {
    source: Value,
  },
  File {
    source: Value,
  },
}

/// Source of opaque reasoning continuation state.
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningOrigin {
  /// Anthropic `thinking` signature or `redacted_thinking` data.
  Anthropic,
  /// OpenAI Responses `reasoning` item (`id` / `encrypted_content`).
  OpenaiResponses,
  /// Gemini `thought: true` part and its `thoughtSignature`.
  GeminiThought,
  /// Gemini `thoughtSignature` carried by a non-thought part (text, function
  /// call or a signature-only part); replayed on the part it followed.
  GeminiPartSignature,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreAttachmentKind {
  Image,
  Audio,
  File,
}

impl CoreContent {
  #[must_use]
  pub fn from_attachment(kind: CoreAttachmentKind, source: Value) -> Self {
    match kind {
      CoreAttachmentKind::Image => Self::Image { source },
      CoreAttachmentKind::Audio => Self::Audio { source },
      CoreAttachmentKind::File => Self::File { source },
    }
  }

  #[must_use]
  pub fn attachment_kind(&self) -> Option<CoreAttachmentKind> {
    match self {
      Self::Image { .. } => Some(CoreAttachmentKind::Image),
      Self::Audio { .. } => Some(CoreAttachmentKind::Audio),
      Self::File { .. } => Some(CoreAttachmentKind::File),
      _ => None,
    }
  }

  #[must_use]
  pub fn attachment_source(&self) -> Option<&Value> {
    match self {
      Self::Image { source } | Self::Audio { source } | Self::File { source } => Some(source),
      _ => None,
    }
  }

  pub(crate) fn attachment_source_mut(&mut self) -> Option<&mut Value> {
    match self {
      Self::Image { source } | Self::Audio { source } | Self::File { source } => Some(source),
      _ => None,
    }
  }
}

#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoreToolDefinition {
  pub name: String,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub description: Option<String>,
  pub parameters: Value,
}

#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoreToolChoiceMode {
  Auto,
  None,
  Required,
}

#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CoreToolChoice {
  Mode(CoreToolChoiceMode),
  Specific { name: String },
}

#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoreMessage {
  pub role: CoreRole,
  pub content: Vec<CoreContent>,
}

#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoreRequest {
  pub model: String,
  #[serde(default)]
  pub messages: Vec<CoreMessage>,
  #[serde(default)]
  pub stream: bool,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub max_tokens: Option<u32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub temperature: Option<f64>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub tools: Vec<CoreToolDefinition>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub tool_choice: Option<CoreToolChoice>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub include: Option<Vec<String>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub reasoning: Option<Value>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub response_schema: Option<Value>,
  /// Provider neutral prompt cache hints. Protocols without explicit prompt
  /// caching ignore them.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub prompt_cache: Option<CorePromptCache>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub parallel_tool_calls: Option<bool>,
}

/// Provider neutral prompt cache hints for a [`CoreRequest`].
///
/// Anthropic Messages marks the last tool definition, the last system block
/// and the last cacheable block of each breakpoint message with
/// `cache_control: {"type": "ephemeral"}`, keeping the latest breakpoints
/// within the four breakpoint limit. OpenAI Chat Completions and Responses send
/// `key` as `prompt_cache_key`. Gemini caches prefixes implicitly and ignores
/// both.
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct CorePromptCache {
  /// Cache routing key, sent as OpenAI `prompt_cache_key`.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub key: Option<String>,
  /// Indices into [`CoreRequest::messages`] whose last block closes a
  /// cacheable prefix. Out of range indices are ignored.
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub breakpoints: Vec<usize>,
}

impl CoreRequest {
  pub fn validate(&self) -> Result<(), ProtocolError> {
    validate_messages(&self.messages)?;
    Ok(())
  }
}

#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CoreTimings {
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub queue_ms: Option<f64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub prefill_ms: Option<f64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub decode_ms: Option<f64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub prefill_tokens: Option<u32>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub prefill_tok_s: Option<f64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub decode_tok_s: Option<f64>,
}

#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CoreUsage {
  pub prompt_tokens: u32,
  pub completion_tokens: u32,
  pub total_tokens: u32,
  /// Prompt tokens served from the provider prompt cache (OpenAI
  /// `cached_tokens`, Anthropic `cache_read_input_tokens`, Gemini
  /// `cachedContentTokenCount`). Included in `prompt_tokens`.
  #[serde(skip_serializing_if = "Option::is_none")]
  pub cached_tokens: Option<u32>,
  /// Prompt tokens written to the provider prompt cache (Anthropic
  /// `cache_creation_input_tokens`). Included in `prompt_tokens`.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub cache_write_tokens: Option<u32>,
  /// Reasoning tokens (OpenAI `reasoning_tokens`, Gemini
  /// `thoughtsTokenCount`). OpenAI counts them in `completion_tokens`, Gemini
  /// reports them apart from `candidatesTokenCount`.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub reasoning_tokens: Option<u32>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub timings: Option<CoreTimings>,
  #[serde(skip)]
  pub reported: bool,
  /// Provider usage covers a terminal result, including a length-limited
  /// result.
  #[serde(default)]
  pub final_reported: bool,
}

impl CoreUsage {
  pub fn into_final(mut self) -> Self {
    self.final_reported = self.reported;
    self
  }

  /// Prompt tokens that were neither read from nor written to the prompt
  /// cache: `prompt_tokens - cached_tokens - cache_write_tokens`, saturating at
  /// zero.
  #[must_use]
  pub fn uncached_prompt_tokens(&self) -> u32 {
    self
      .prompt_tokens
      .saturating_sub(self.cached_tokens.unwrap_or_default())
      .saturating_sub(self.cache_write_tokens.unwrap_or_default())
  }
}

#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoreResponse {
  pub id: String,
  pub model: String,
  pub message: CoreMessage,
  pub usage: CoreUsage,
  pub finish_reason: String,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub reasoning_details: Option<Value>,
}

pub(super) fn validate_messages(messages: &[CoreMessage]) -> Result<(), ProtocolError> {
  for message in messages {
    for content in &message.content {
      if let (Some(kind), Some(source)) = (content.attachment_kind(), content.attachment_source()) {
        validate_attachment_source(kind, source)?;
      }
    }
  }

  Ok(())
}

/// Whether `value` is a bare `type/subtype` media type: no parameters,
/// separators, whitespace or control characters.
pub(crate) fn is_media_type_token(value: &str) -> bool {
  value
    .split_once('/')
    .is_some_and(|(kind, subtype)| !kind.is_empty() && !subtype.is_empty() && !subtype.contains('/'))
    && !value
      .chars()
      .any(|c| matches!(c, ',' | ';') || c.is_whitespace() || c.is_control())
}

/// Splits a base64 `data:` URI into `(media_type, payload)`. A URI without the
/// `base64` marker, without a payload or with a malformed media type yields
/// `None`.
pub(crate) fn parse_base64_data_uri(uri: &str) -> Option<(String, String)> {
  let (meta, data) = uri.strip_prefix("data:")?.split_once(',')?;
  let mut parts = meta.split(';');
  let media_type = parts.next().unwrap_or_default();
  if data.is_empty()
    || !is_media_type_token(media_type)
    || !parts.any(|part| part.trim().eq_ignore_ascii_case("base64"))
  {
    return None;
  }
  Some((media_type.to_string(), data.to_string()))
}

/// Checks a `data:` URI source: it must be base64 with a media type that fits
/// `kind`.
fn validate_data_uri(kind: CoreAttachmentKind, uri: &str) -> Result<(), ProtocolError> {
  let Some((media_type, _)) = parse_base64_data_uri(uri) else {
    return Err(invalid_attachment_source(
      kind,
      "`data:` URI must be base64 with a `type/subtype` media type and a payload",
    ));
  };
  validate_media_type_kind(kind, &media_type)
}

fn validate_media_type_kind(kind: CoreAttachmentKind, media_type: &str) -> Result<(), ProtocolError> {
  match kind {
    CoreAttachmentKind::Image if !media_type.starts_with("image/") => {
      Err(invalid_attachment_source(kind, "`media_type` must start with `image/`"))
    }
    CoreAttachmentKind::Audio if !media_type.starts_with("audio/") => {
      Err(invalid_attachment_source(kind, "`media_type` must start with `audio/`"))
    }
    _ => Ok(()),
  }
}

fn validate_attachment_source(kind: CoreAttachmentKind, source: &Value) -> Result<(), ProtocolError> {
  match source {
    Value::String(uri) if uri.starts_with("data:") => validate_data_uri(kind, uri),
    Value::String(_) => Ok(()),
    Value::Object(object) => {
      for key in ["url", "data"] {
        if let Some(Value::String(uri)) = object.get(key)
          && uri.starts_with("data:")
        {
          validate_data_uri(kind, uri)?;
        }
      }
      if object.contains_key("url") && !matches!(object.get("url"), Some(Value::String(_))) {
        return Err(invalid_attachment_source(kind, "`url` must be a string"));
      }
      if object.contains_key("data") && !matches!(object.get("data"), Some(Value::String(_))) {
        return Err(invalid_attachment_source(kind, "`data` must be a string"));
      }
      if object.contains_key("bytes") && !matches!(object.get("bytes"), Some(Value::String(_) | Value::Array(_))) {
        return Err(invalid_attachment_source(
          kind,
          "`bytes` must be a base64 string or array",
        ));
      }
      if object.contains_key("file_handle")
        && !matches!(object.get("file_handle"), Some(Value::String(_) | Value::Object(_)))
      {
        return Err(invalid_attachment_source(
          kind,
          "`file_handle` must be a string or object",
        ));
      }
      if object.contains_key("file_id") && !matches!(object.get("file_id"), Some(Value::String(_))) {
        return Err(invalid_attachment_source(kind, "`file_id` must be a string"));
      }

      let has_known_source = ["url", "data", "bytes", "file_handle", "file_id"]
        .iter()
        .any(|key| object.contains_key(*key));
      if !has_known_source {
        return Err(invalid_attachment_source(
          kind,
          "expected one of `url`, `data`, `bytes`, `file_handle`, or `file_id`",
        ));
      }

      let media_type = object
        .get("media_type")
        .or_else(|| object.get("mime_type"))
        .or_else(|| object.get("mimeType"));
      let media_type = match media_type {
        Some(Value::String(media_type)) if is_media_type_token(media_type) => Some(media_type.as_str()),
        Some(Value::String(_)) => {
          return Err(invalid_attachment_source(
            kind,
            "`media_type` must be a bare `type/subtype` token",
          ));
        }
        Some(_) => return Err(invalid_attachment_source(kind, "`media_type` must be a string")),
        None => None,
      };

      let data_is_data_uri = object
        .get("data")
        .and_then(Value::as_str)
        .is_some_and(|data| data.starts_with("data:"));
      if matches!(kind, CoreAttachmentKind::Image | CoreAttachmentKind::Audio)
        && media_type.is_none()
        && !data_is_data_uri
        && (object.contains_key("data") || object.contains_key("bytes"))
      {
        return Err(invalid_attachment_source(
          kind,
          "`media_type` is required for inline data or bytes sources",
        ));
      }

      media_type.map_or(Ok(()), |media_type| validate_media_type_kind(kind, media_type))
    }
    _ => Err(invalid_attachment_source(kind, "expected string or object source")),
  }
}

fn invalid_attachment_source(kind: CoreAttachmentKind, message: &str) -> ProtocolError {
  let kind = match kind {
    CoreAttachmentKind::Image => "image",
    CoreAttachmentKind::Audio => "audio",
    CoreAttachmentKind::File => "file",
  };
  ProtocolError::InvalidRequest {
    field: "messages.content.source",
    message: format!("{kind} source {message}"),
  }
}

#[cfg(test)]
mod tests {
  use serde_json::json;

  use super::*;

  #[test]
  fn should_round_trip_core_request() {
    let request = CoreRequest {
      model: "gpt-4.1".to_string(),
      messages: vec![CoreMessage {
        role: CoreRole::User,
        content: vec![CoreContent::Text {
          text: "hello".to_string(),
        }],
      }],
      stream: true,
      max_tokens: Some(1024),
      temperature: Some(0.5),
      tools: vec![CoreToolDefinition {
        name: "doc_read".to_string(),
        description: Some("Read a document".to_string()),
        parameters: json!({
          "type": "object",
          "properties": {
            "docId": { "type": "string" }
          }
        }),
      }],
      tool_choice: Some(CoreToolChoice::Mode(CoreToolChoiceMode::Auto)),
      include: Some(vec!["reasoning".to_string()]),
      reasoning: Some(json!({ "effort": "medium" })),
      response_schema: None,
      prompt_cache: None,
      parallel_tool_calls: None,
    };

    let serialized = serde_json::to_value(&request).unwrap();
    let parsed: CoreRequest = serde_json::from_value(serialized).unwrap();
    assert_eq!(parsed, request);
  }

  #[test]
  fn should_support_tool_choice_string_and_object_forms() {
    let as_string = json!("required");
    let parsed_string: CoreToolChoice = serde_json::from_value(as_string).unwrap();
    assert_eq!(parsed_string, CoreToolChoice::Mode(CoreToolChoiceMode::Required));

    let as_object = json!({ "name": "doc_update" });
    let parsed_object: CoreToolChoice = serde_json::from_value(as_object).unwrap();
    assert_eq!(
      parsed_object,
      CoreToolChoice::Specific {
        name: "doc_update".to_string(),
      }
    );
  }

  #[test]
  fn should_round_trip_attachment_variants() {
    let content = vec![
      CoreContent::Image {
        source: json!({ "url": "https://example.com/a.png", "media_type": "image/png" }),
      },
      CoreContent::Audio {
        source: json!({ "data": "Zm9v", "media_type": "audio/wav" }),
      },
      CoreContent::File {
        source: json!({ "url": "https://example.com/a.pdf", "media_type": "application/pdf" }),
      },
    ];

    let serialized = serde_json::to_value(&content).unwrap();
    let parsed: Vec<CoreContent> = serde_json::from_value(serialized).unwrap();

    assert_eq!(parsed, content);
    assert_eq!(content[0].attachment_kind(), Some(CoreAttachmentKind::Image));
    assert_eq!(content[1].attachment_kind(), Some(CoreAttachmentKind::Audio));
    assert_eq!(content[2].attachment_kind(), Some(CoreAttachmentKind::File));
  }

  #[test]
  fn should_validate_attachment_sources() {
    let request = CoreRequest {
      model: "gemini-2.5-flash".to_string(),
      messages: vec![CoreMessage {
        role: CoreRole::User,
        content: vec![
          CoreContent::Audio {
            source: json!({ "data": "Zm9v", "media_type": "audio/wav" }),
          },
          CoreContent::File {
            source: json!({ "file_handle": "file_1" }),
          },
        ],
      }],
      stream: false,
      max_tokens: None,
      temperature: None,
      tools: Vec::new(),
      tool_choice: None,
      include: None,
      reasoning: None,
      response_schema: None,
      prompt_cache: None,
      parallel_tool_calls: None,
    };

    assert!(request.validate().is_ok());

    let invalid = CoreRequest {
      messages: vec![CoreMessage {
        role: CoreRole::User,
        content: vec![CoreContent::Audio {
          source: json!({ "url": "https://example.com/a.mp3", "media_type": "application/pdf" }),
        }],
      }],
      ..request
    };

    assert!(matches!(
      invalid.validate(),
      Err(ProtocolError::InvalidRequest {
        field: "messages.content.source",
        ..
      })
    ));
  }

  #[test]
  fn should_validate_data_uri_sources() {
    let image = |source: Value| validate_attachment_source(CoreAttachmentKind::Image, &source);
    assert!(image(json!("data:image/png;base64,iVBORw0KGgo=")).is_ok());
    assert!(image(json!({ "url": "data:image/png;base64,iVBORw0KGgo=" })).is_ok());
    assert!(image(json!({ "data": "data:image/png;base64,iVBORw0KGgo=" })).is_ok());
    for bad in [
      json!("data:image/png,iVBORw0KGgo="),
      json!("data:image/png;base64,"),
      json!("data:;base64,iVBORw0KGgo="),
      json!("data:image png;base64,iVBORw0KGgo="),
      json!("data:audio/wav;base64,Zm9v"),
      json!({ "url": "data:text/plain;base64,Zm9v" }),
      json!({ "data": "data:image/png;base64," }),
      json!({ "data": "Zm9v", "media_type": "image/png;charset=x" }),
      json!({ "data": "Zm9v", "media_type": "image/png\n" }),
    ] {
      assert!(image(bad.clone()).is_err(), "{bad}");
    }
    assert!(validate_attachment_source(CoreAttachmentKind::File, &json!("data:application/pdf;base64,JVBE")).is_ok());
  }

  #[test]
  fn uncached_prompt_tokens_subtracts_cache_reads_and_writes_saturating() {
    let usage = |prompt_tokens, cached_tokens, cache_write_tokens| CoreUsage {
      prompt_tokens,
      cached_tokens,
      cache_write_tokens,
      ..CoreUsage::default()
    };
    assert_eq!(usage(100, Some(30), Some(10)).uncached_prompt_tokens(), 60);
    assert_eq!(usage(100, None, None).uncached_prompt_tokens(), 100);
    assert_eq!(usage(20, Some(15), Some(10)).uncached_prompt_tokens(), 0);
  }
}
