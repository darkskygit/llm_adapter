use std::collections::HashMap;

use serde_json::{Map, Value, json};

use super::{
  CoreAttachmentKind, CoreContent, CoreUsage, ReasoningOrigin, attachment_content_from_source,
  infer_media_type_from_url, inline_base64_source,
};
use crate::{
  backend::{AttachmentReferenceMode, AttachmentReferencePlan},
  utils::synthesize_tool_call_id,
};

pub(crate) fn get_value<'a>(value: &'a Value, keys: &[&str]) -> Option<&'a Value> {
  keys.iter().find_map(|key| value.get(*key))
}

pub(crate) fn get_string<'a>(value: &'a Value, keys: &[&str]) -> Option<&'a str> {
  get_value(value, keys).and_then(Value::as_str)
}

fn get_non_empty_string<'a>(value: &'a Value, keys: &[&str]) -> Option<&'a str> {
  keys
    .iter()
    .find_map(|key| value.get(*key).and_then(Value::as_str).filter(|text| !text.is_empty()))
}

pub(crate) fn tool_call_part(name: &str, arguments: &Value, thought: Option<&str>) -> Value {
  let mut part = Map::from_iter([(
    "functionCall".to_string(),
    json!({
      "name": name,
      "args": arguments,
    }),
  )]);
  if let Some(signature) = thought.filter(|value| !value.is_empty()) {
    part.insert("thoughtSignature".to_string(), Value::String(signature.to_string()));
  }
  Value::Object(part)
}

pub(crate) fn parse_function_response_output(value: &Value) -> (Value, Option<bool>) {
  let Some(object) = value.as_object() else {
    return (value.clone(), None);
  };

  match (object.get("output"), object.get("is_error").and_then(Value::as_bool)) {
    (Some(output), is_error) => (output.clone(), is_error),
    (None, is_error) => (Value::Object(object.clone()), is_error),
  }
}

pub(crate) fn attachment_source_to_part(source: &Value, plan: AttachmentReferencePlan) -> Value {
  let inline_part = || {
    inline_base64_source(source).map(|(media_type, data)| {
      json!({
        "inlineData": {
          "mimeType": media_type,
          "data": data,
        }
      })
    })
  };
  match source {
    Value::Object(object) => {
      let remote_part = || {
        let url = object.get("url").and_then(Value::as_str)?;
        // A data URI is never a fetchable `fileUri`: `inline_part` sends it.
        (!url.starts_with("data:")).then(|| {
          json!({
            "fileData": {
              "mimeType": object
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or_else(|| infer_media_type_from_url(url)),
              "fileUri": url,
            }
          })
        })
      };

      match plan.mode {
        AttachmentReferenceMode::Inline => {
          if let Some(part) = inline_part().or_else(remote_part) {
            return part;
          }
        }
        AttachmentReferenceMode::Remote => {
          if let Some(part) = remote_part().or_else(inline_part) {
            return part;
          }
        }
      }

      if let Some(Value::String(url)) = object.get("url")
        && !url.starts_with("data:")
      {
        return json!({
          "fileData": {
            "mimeType": object
              .get("media_type")
              .and_then(Value::as_str)
              .unwrap_or_else(|| infer_media_type_from_url(url)),
            "fileUri": url,
          }
        });
      }

      Value::Object(object.clone())
    }
    Value::String(url) if url.starts_with("data:") => inline_part().unwrap_or_else(|| source.clone()),
    Value::String(url) => json!({
      "fileData": {
        "mimeType": infer_media_type_from_url(url),
        "fileUri": url,
      }
    }),
    _ => Value::Null,
  }
}

/// The `thoughtSignature` a part carries. A function call part may also carry
/// it inside `functionCall`. Empty signatures are ignored.
pub(crate) fn thought_signature(part: &Value) -> Option<&str> {
  get_non_empty_string(part, &["thoughtSignature", "thought_signature"]).or_else(|| {
    get_value(part, &["functionCall", "function_call"])
      .and_then(|function_call| get_non_empty_string(function_call, &["thoughtSignature", "thought_signature"]))
  })
}

pub(crate) fn is_thought_part(part: &Value) -> bool {
  part.get("thought").and_then(Value::as_bool).unwrap_or(false)
}

/// Signature-only reasoning block that carries the `thoughtSignature` of the
/// preceding non-thought part.
pub(crate) fn detached_thought_signature(signature: &str) -> CoreContent {
  CoreContent::Reasoning {
    text: String::new(),
    signature: Some(signature.to_string()),
    id: None,
    redacted: false,
    origin: Some(ReasoningOrigin::GeminiPartSignature),
  }
}

/// The Gemini `thoughtSignature` a reasoning block may replay: only state that
/// Gemini produced itself is sent back.
pub(crate) fn gemini_thought_signature(content: &CoreContent) -> Option<&str> {
  match content {
    CoreContent::Reasoning {
      signature: Some(signature),
      redacted: false,
      origin: Some(ReasoningOrigin::GeminiThought | ReasoningOrigin::GeminiPartSignature),
      ..
    } => Some(signature.as_str()),
    _ => None,
  }
}

/// Gemini part for a reasoning block that was not re-attached to its
/// preceding part: a thought part, or a signature-only part for a detached
/// signature. Foreign signatures are dropped, and a block left with neither
/// text nor a Gemini signature produces no part.
pub(crate) fn reasoning_part(content: &CoreContent) -> Option<Value> {
  let CoreContent::Reasoning { text, origin, .. } = content else {
    return None;
  };
  let signature = gemini_thought_signature(content);
  if text.is_empty() && signature.is_none() {
    return None;
  }
  let mut part = Map::from_iter([("text".to_string(), Value::String(text.clone()))]);
  if *origin != Some(ReasoningOrigin::GeminiPartSignature) {
    part.insert("thought".to_string(), Value::Bool(true));
  }
  if let Some(signature) = signature {
    part.insert("thoughtSignature".to_string(), Value::String(signature.to_string()));
  }
  Some(Value::Object(part))
}

/// Re-attaches a detached Gemini part signature to the part it was detached
/// from. Returns `false` when `content` is not such a block or there is no
/// preceding non-thought part to carry it. A part that already carries a
/// signature (one replayed from a legacy `ToolCall.thought`) takes the detached
/// signature in its place, so the signature is sent once.
pub(crate) fn attach_detached_thought_signature(parts: &mut [Value], content: &CoreContent) -> bool {
  let CoreContent::Reasoning {
    text,
    origin: Some(ReasoningOrigin::GeminiPartSignature),
    ..
  } = content
  else {
    return false;
  };
  let Some(signature) = gemini_thought_signature(content) else {
    return false;
  };
  if !text.is_empty() {
    return false;
  }
  let Some(Value::Object(part)) = parts.last_mut() else {
    return false;
  };
  if part.get("thought").and_then(Value::as_bool).unwrap_or(false) {
    return false;
  }
  part.insert("thoughtSignature".to_string(), Value::String(signature.to_string()));
  true
}

pub(crate) fn parse_parts(parts: &[Value]) -> Vec<CoreContent> {
  let mut call_ids_by_name = HashMap::new();
  let mut parse_part = |index: usize, part: &Value| -> Option<CoreContent> {
    if let Some(text) = get_string(part, &["text"]) {
      return Some(if is_thought_part(part) {
        CoreContent::Reasoning {
          text: text.to_string(),
          signature: thought_signature(part).map(ToString::to_string),
          id: None,
          redacted: false,
          origin: Some(ReasoningOrigin::GeminiThought),
        }
      } else {
        CoreContent::Text { text: text.to_string() }
      });
    }

    if let Some(function_call) = get_value(part, &["functionCall", "function_call"]) {
      let name = get_string(function_call, &["name"]).unwrap_or_default().to_string();
      let call_id = get_non_empty_string(function_call, &["id", "callId", "call_id"])
        .map(ToString::to_string)
        .unwrap_or_else(|| synthesize_tool_call_id(&name, index));
      call_ids_by_name.insert(name.clone(), call_id.clone());
      // The part's signature follows the call as a detached reasoning block.
      return Some(CoreContent::ToolCall {
        call_id,
        name,
        arguments: function_call
          .get("args")
          .cloned()
          .unwrap_or_else(|| Value::Object(Map::new())),
        thought: None,
      });
    }

    if let Some(function_response) = get_value(part, &["functionResponse", "function_response"]) {
      let name = get_string(function_response, &["name"]).unwrap_or("call");
      let raw_response = function_response
        .get("response")
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));
      let call_id = get_non_empty_string(&raw_response, &["call_id", "callId"])
        .map(ToString::to_string)
        .or_else(|| call_ids_by_name.get(name).cloned())
        .unwrap_or_else(|| synthesize_tool_call_id(name, index));
      let (output, is_error) = parse_function_response_output(&raw_response);
      return Some(CoreContent::ToolResult {
        call_id,
        output,
        is_error,
      });
    }

    if let Some(inline_data) = get_value(part, &["inlineData", "inline_data"]) {
      return Some(attachment_content_from_source(
        json!({
          "media_type": get_string(inline_data, &["mimeType", "mime_type"]).unwrap_or("application/octet-stream"),
          "data": get_string(inline_data, &["data"]).unwrap_or_default(),
        }),
        CoreAttachmentKind::File,
      ));
    }

    if let Some(file_data) = get_value(part, &["fileData", "file_data"]) {
      return Some(attachment_content_from_source(
        json!({
          "url": get_string(file_data, &["fileUri", "file_uri"]).unwrap_or_default(),
          "media_type": get_string(file_data, &["mimeType", "mime_type"]).unwrap_or("application/octet-stream"),
        }),
        CoreAttachmentKind::File,
      ));
    }

    None
  };

  let mut content = Vec::new();
  for (index, part) in parts.iter().enumerate() {
    let parsed = parse_part(index, part);
    let carries_own_signature = matches!(parsed, Some(CoreContent::Reasoning { .. }));
    content.extend(parsed);
    if !carries_own_signature && let Some(signature) = thought_signature(part) {
      content.push(detached_thought_signature(signature));
    }
  }
  content
}

pub(crate) fn tool_result_response(output: &Value, is_error: Option<bool>) -> Value {
  match (output, is_error) {
    (Value::Object(object), None) => Value::Object(object.clone()),
    _ => {
      let mut response = Map::from_iter([("output".to_string(), output.clone())]);
      if let Some(is_error) = is_error {
        response.insert("is_error".to_string(), Value::Bool(is_error));
      }
      Value::Object(response)
    }
  }
}

pub(crate) fn usage_to_gemini_json(usage: &CoreUsage) -> Value {
  let mut payload = Map::from_iter([
    ("promptTokenCount".to_string(), json!(usage.prompt_tokens)),
    ("candidatesTokenCount".to_string(), json!(usage.completion_tokens)),
    ("totalTokenCount".to_string(), json!(usage.total_tokens)),
  ]);
  if let Some(cached_tokens) = usage.cached_tokens {
    payload.insert("cachedContentTokenCount".to_string(), json!(cached_tokens));
  }
  if let Some(reasoning_tokens) = usage.reasoning_tokens {
    payload.insert("thoughtsTokenCount".to_string(), json!(reasoning_tokens));
  }
  Value::Object(payload)
}
