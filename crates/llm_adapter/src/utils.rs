use serde_json::Value;

pub(crate) fn parse_json_string(text: &str) -> Value {
  serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()))
}

pub(crate) fn parse_json(value: Value) -> Value {
  match value {
    Value::String(text) => parse_json_string(&text),
    other => other,
  }
}

pub(crate) fn parse_json_ref(value: &Value) -> Value {
  match value {
    Value::String(text) => parse_json_string(text),
    other => other.clone(),
  }
}

pub(crate) fn stringify_json(value: &Value) -> String {
  match value {
    Value::String(text) => text.clone(),
    _ => serde_json::to_string(value).unwrap_or_else(|_| "null".to_string()),
  }
}

fn value_as_u64(value: &Value) -> Option<u64> {
  match value {
    Value::Number(number) => number.as_u64(),
    Value::String(text) => text.parse::<u64>().ok(),
    _ => None,
  }
}

pub(crate) fn get_str<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
  value.get(key).and_then(Value::as_str)
}

pub(crate) fn get_str_or<'a>(value: &'a Value, key: &str, default: &'a str) -> &'a str {
  get_str(value, key).unwrap_or(default)
}

pub(crate) fn get_u64(value: &Value, key: &str) -> Option<u64> {
  value.get(key).and_then(value_as_u64)
}

pub(crate) fn get_u32(value: &Value, key: &str) -> Option<u32> {
  get_u64(value, key).and_then(|raw| u32::try_from(raw).ok())
}

pub(crate) fn get_u32_or(value: &Value, key: &str, default: u32) -> u32 {
  get_u32(value, key).unwrap_or(default)
}

pub(crate) fn get_nested_value<'a>(value: &'a Value, path: &[&str]) -> Option<&'a Value> {
  let mut current = value;
  for segment in path {
    current = current.get(*segment)?;
  }
  Some(current)
}

pub(crate) fn get_nested_u64(value: &Value, path: &[&str]) -> Option<u64> {
  get_nested_value(value, path).and_then(value_as_u64)
}

pub(crate) fn get_cached_tokens(value: &Value, detail_keys: &[&str]) -> Option<u32> {
  get_detail_tokens(value, detail_keys, "cached_tokens")
}

/// First `field` count found under one of the OpenAI style usage detail
/// objects in `detail_keys` (for example `prompt_tokens_details`).
pub(crate) fn get_detail_tokens(value: &Value, detail_keys: &[&str], field: &str) -> Option<u32> {
  detail_keys
    .iter()
    .find_map(|key| get_nested_u64(value, &[*key, field]))
    .and_then(|tokens| u32::try_from(tokens).ok())
}

pub(crate) fn get_first_str<'a>(value: &'a Value, keys: &[&str]) -> Option<&'a str> {
  keys.iter().find_map(|key| get_str(value, key))
}

pub(crate) fn get_first_non_empty_str<'a>(value: &'a Value, keys: &[&str]) -> Option<&'a str> {
  keys
    .iter()
    .find_map(|key| get_str(value, key).filter(|text| !text.is_empty()))
}

pub(crate) fn get_first_str_or<'a>(value: &'a Value, keys: &[&str], default: &'a str) -> &'a str {
  get_first_str(value, keys).unwrap_or(default)
}

pub(crate) fn is_valid_tool_call_id(id: &str) -> bool {
  !id.is_empty()
    && id
      .bytes()
      .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

pub(crate) fn sanitize_tool_call_id_prefix(raw: &str) -> String {
  let mut sanitized = String::with_capacity(raw.len());
  let mut previous_underscore = false;

  for ch in raw.trim().chars() {
    if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
      sanitized.push(ch);
      previous_underscore = ch == '_';
    } else if !previous_underscore {
      sanitized.push('_');
      previous_underscore = true;
    }
  }

  sanitized.trim_matches('_').to_string()
}

pub(crate) fn synthesize_tool_call_id(name: &str, index: usize) -> String {
  let prefix = sanitize_tool_call_id_prefix(name);
  if prefix.is_empty() {
    format!("call_{index}")
  } else {
    format!("{prefix}_{index}")
  }
}
