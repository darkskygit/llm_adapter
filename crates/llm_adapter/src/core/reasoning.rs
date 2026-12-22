#[cfg(feature = "schema")]
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::model::catalog_entries;

/// How a model handles reasoning/thinking parameters on its upstream API.
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelReasoningMode {
  /// The model does not support reasoning/thinking parameters (sending them
  /// causes HTTP 400).
  None,
  /// Reasoning is off by default and must be explicitly requested (e.g. Claude
  /// 3.7/4.x, GPT-5.2, DeepSeek, Kimi).
  OptIn,
  /// Reasoning/thinking is enabled by default on the upstream model (e.g.
  /// Gemini 2.5/3.x/4.x, Claude 5.x, OpenAI o-series, GPT-5/6).
  AlwaysOn,
}

impl ModelReasoningMode {
  #[must_use]
  pub const fn supports_reasoning(self) -> bool {
    matches!(self, Self::OptIn | Self::AlwaysOn)
  }

  #[must_use]
  pub const fn is_always_on(self) -> bool {
    matches!(self, Self::AlwaysOn)
  }
}

/// Policy controlling when a request's reasoning parameters are emitted to
/// upstream protocols.
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningPolicy {
  /// Explicitly enable reasoning (user toggled Reasoning on, or legacy
  /// `reasoning` JSON without `policy`). Emits for `AlwaysOn`, `OptIn`, and
  /// unknown custom models; suppresses for known `None` models.
  #[default]
  Explicit,
  /// Only emit reasoning parameters to lower/cap models explicitly marked as
  /// default-thinking (`AlwaysOn`) in the built-in catalog. Emits nothing for
  /// `OptIn`, `None`, or unknown custom models.
  DefaultOnly,
}

impl ReasoningPolicy {
  #[must_use]
  pub const fn is_explicit(self) -> bool {
    matches!(self, Self::Explicit)
  }

  /// Returns whether reasoning parameters should be encoded for a model with
  /// `mode`. `mode == None` represents an unknown / custom model not in the
  /// built-in catalog.
  #[must_use]
  pub const fn allows_encoding(self, mode: Option<ModelReasoningMode>) -> bool {
    match (self, mode) {
      (Self::Explicit, Some(ModelReasoningMode::AlwaysOn | ModelReasoningMode::OptIn) | None) => true,
      (Self::Explicit, Some(ModelReasoningMode::None)) => false,
      (Self::DefaultOnly, Some(ModelReasoningMode::AlwaysOn)) => true,
      (Self::DefaultOnly, Some(ModelReasoningMode::OptIn | ModelReasoningMode::None) | None) => false,
    }
  }
}

fn is_explicit_policy(policy: &ReasoningPolicy) -> bool {
  policy.is_explicit()
}

/// Typed representation of `CoreRequest::reasoning` /
/// `StructuredRequest::reasoning`.
///
/// Serializes into the existing `Option<Value>` field without breaking 0.4.x
/// JSON compatibility (`policy` is omitted when `ReasoningPolicy::Explicit`).
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ReasoningConfig {
  #[serde(default, skip_serializing_if = "is_explicit_policy")]
  pub policy: ReasoningPolicy,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub effort: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub level: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub budget_tokens: Option<u32>,
}

impl ReasoningConfig {
  /// Explicitly enable reasoning with the given effort (e.g. `"low"`,
  /// `"medium"`, `"high"`).
  #[must_use]
  pub fn explicit_effort(effort: impl Into<String>) -> Self {
    Self {
      policy: ReasoningPolicy::Explicit,
      effort: Some(effort.into()),
      level: None,
      budget_tokens: None,
    }
  }

  /// Explicitly enable reasoning with an explicit thinking token budget (e.g.
  /// `12000`).
  #[must_use]
  pub const fn explicit_budget(budget_tokens: u32) -> Self {
    Self {
      policy: ReasoningPolicy::Explicit,
      effort: None,
      level: None,
      budget_tokens: Some(budget_tokens),
    }
  }

  /// Lower or cap reasoning effort only when the target model thinks by default
  /// (`AlwaysOn`). Emits nothing for opt-in models, non-reasoning models, or
  /// unknown custom models.
  #[must_use]
  pub fn default_only_effort(effort: impl Into<String>) -> Self {
    Self {
      policy: ReasoningPolicy::DefaultOnly,
      effort: Some(effort.into()),
      level: None,
      budget_tokens: None,
    }
  }

  /// Convert into a `serde_json::Value` for `CoreRequest::reasoning` or
  /// `StructuredRequest::reasoning`.
  #[must_use]
  pub fn to_value(&self) -> Value {
    let mut object = Map::new();
    if !self.policy.is_explicit() {
      object.insert("policy".to_string(), Value::String("default_only".to_string()));
    }
    if let Some(effort) = &self.effort {
      object.insert("effort".to_string(), Value::String(effort.clone()));
    }
    if let Some(level) = &self.level {
      object.insert("level".to_string(), Value::String(level.clone()));
    }
    if let Some(budget_tokens) = self.budget_tokens {
      object.insert("budget_tokens".to_string(), Value::from(budget_tokens));
    }
    Value::Object(object)
  }
}

impl From<ReasoningConfig> for Value {
  fn from(config: ReasoningConfig) -> Self {
    config.to_value()
  }
}

/// Extract the `ReasoningPolicy` from a `CoreRequest::reasoning` /
/// `StructuredRequest::reasoning` value. Defaults to
/// `ReasoningPolicy::Explicit` when `"policy"` is absent.
#[must_use]
pub fn parse_reasoning_policy(reasoning: &Value) -> ReasoningPolicy {
  match reasoning
    .get("policy")
    .and_then(Value::as_str)
    .map(|value| value.trim().to_ascii_lowercase())
    .as_deref()
  {
    Some("default_only") => ReasoningPolicy::DefaultOnly,
    _ => ReasoningPolicy::Explicit,
  }
}

/// Strip one well-known provider/resource namespace prefix (`models/`,
/// `google/`, `openai/`, `anthropic/`).
pub(crate) fn strip_known_model_prefix(model: &str) -> (&str, bool) {
  for prefix in ["models/", "google/", "openai/", "anthropic/"] {
    if let Some(stripped) = model.strip_prefix(prefix) {
      return (stripped, true);
    }
  }
  (model, false)
}

fn id_matches(candidate: &str, target: &str) -> bool {
  candidate.eq_ignore_ascii_case(target)
}

fn id_matches_stripped(candidate: &str, target: &str) -> bool {
  let candidate_lower = candidate.to_ascii_lowercase();
  let (candidate_stripped, _) = strip_known_model_prefix(&candidate_lower);
  candidate_stripped == target
}

fn catalog_entry_matches(entry: &super::model::CatalogEntry, target: &str, match_stripped: bool) -> bool {
  let matcher = if match_stripped {
    id_matches_stripped
  } else {
    id_matches
  };
  let variant = &entry.variant;
  matcher(&variant.raw_model_id, target)
    || matcher(&variant.canonical_key, target)
    || variant.aliases.iter().any(|alias| matcher(alias, target))
    || variant
      .legacy_aliases
      .as_ref()
      .is_some_and(|aliases| aliases.iter().any(|alias| matcher(alias, target)))
}

fn lookup_catalog_reasoning_mode(backend_kind: Option<&str>, normalized: &str) -> Option<ModelReasoningMode> {
  let entries = catalog_entries();
  let find_in = |scoped_backend: Option<&str>, target: &str, match_stripped: bool| {
    entries
      .iter()
      .filter(|entry| scoped_backend.is_none_or(|kind| entry.variant.backend_kind == kind))
      .filter_map(|entry| {
        let mode = entry.reasoning_mode?;
        catalog_entry_matches(entry, target, match_stripped).then_some(mode)
      })
      .next()
  };

  if let Some(kind) = backend_kind {
    if let Some(mode) = find_in(Some(kind), normalized, false) {
      return Some(mode);
    }
    let (stripped, had_known_prefix) = strip_known_model_prefix(normalized);
    if (had_known_prefix || !normalized.contains('/'))
      && let Some(mode) = find_in(Some(kind), stripped, true)
    {
      return Some(mode);
    }
  }

  if let Some(mode) = find_in(None, normalized, false) {
    return Some(mode);
  }

  let (stripped, had_known_prefix) = strip_known_model_prefix(normalized);
  if had_known_prefix || !normalized.contains('/') {
    return find_in(None, stripped, true);
  }

  None
}

fn has_family_prefix(id: &str, prefix: &str) -> bool {
  id == prefix
    || id
      .strip_prefix(prefix)
      .is_some_and(|rest| rest.starts_with('-') || rest.starts_with('.') || rest.starts_with('@'))
}

fn lookup_legacy_reasoning_mode(normalized: &str) -> Option<ModelReasoningMode> {
  let (id, had_known_prefix) = strip_known_model_prefix(normalized);
  if !had_known_prefix && normalized.contains('/') {
    return None;
  }

  // Known retired/legacy always-on reasoning models (OpenAI o-series, Gemini
  // 2.5 Flash/Pro text models, Claude 5 / Mythos snapshots not explicitly
  // listed in the built-in catalog). Keep image, flash-lite, and TTS variants
  // out of AlwaysOn.
  if has_family_prefix(id, "o1")
    || has_family_prefix(id, "o3")
    || has_family_prefix(id, "o4-mini")
    || has_family_prefix(id, "claude-fable-5")
    || has_family_prefix(id, "claude-mythos-5")
    || has_family_prefix(id, "claude-mythos-preview")
    || has_family_prefix(id, "claude-opus-5")
    || has_family_prefix(id, "claude-sonnet-5")
    || has_family_prefix(id, "claude-haiku-5")
    || ((has_family_prefix(id, "gemini-2.5-flash") || has_family_prefix(id, "gemini-2.5-pro"))
      && !id.contains("image")
      && !id.contains("flash-lite")
      && !id.contains("tts")
      && !id.contains("audio"))
  {
    return Some(ModelReasoningMode::AlwaysOn);
  }

  // Known retired/legacy opt-in reasoning models (Claude 3.7 / 4.0 / 4.1 /
  // 4.5, Gemini 2.5 Flash-Lite).
  for prefix in [
    "claude-3-7-sonnet",
    "claude-3.7-sonnet",
    "claude-haiku-4-5",
    "claude-haiku-4.5",
    "claude-sonnet-4-5",
    "claude-sonnet-4.5",
    "claude-opus-4-5",
    "claude-opus-4.5",
    "claude-opus-4-1",
    "claude-opus-4.1",
    "claude-sonnet-4",
    "claude-opus-4",
    "gemini-2.5-flash-lite",
  ] {
    if has_family_prefix(id, prefix) {
      return Some(ModelReasoningMode::OptIn);
    }
  }

  // Known legacy non-reasoning Gemini families (excluding thinking preview
  // models).
  if has_family_prefix(id, "gemini-1.0")
    || has_family_prefix(id, "gemini-1.5")
    || (has_family_prefix(id, "gemini-2.0") && !id.contains("thinking"))
  {
    return Some(ModelReasoningMode::None);
  }

  // Known legacy non-reasoning Anthropic families.
  for prefix in [
    "claude-3-5-haiku",
    "claude-3.5-haiku",
    "claude-3-5-sonnet",
    "claude-3.5-sonnet",
    "claude-3-opus",
    "claude-3-sonnet",
    "claude-3-haiku",
    "claude-2",
    "claude-instant",
  ] {
    if has_family_prefix(id, prefix) {
      return Some(ModelReasoningMode::None);
    }
  }

  // Known legacy non-reasoning OpenAI families.
  if has_family_prefix(id, "gpt-3.5")
    || has_family_prefix(id, "gpt-4")
    || has_family_prefix(id, "gpt-4o")
    || has_family_prefix(id, "chatgpt-4o")
    || id.starts_with("text-embedding-")
    || id.starts_with("dall-e-")
    || id.starts_with("gpt-image-")
  {
    return Some(ModelReasoningMode::None);
  }

  None
}

/// Look up the reasoning capability mode for a model ID across the built-in
/// catalog and known legacy families.
///
/// Returns `None` for unknown / custom models not present in the built-in
/// catalog or known legacy families.
#[must_use]
pub fn model_reasoning_mode(model: &str) -> Option<ModelReasoningMode> {
  model_reasoning_mode_for_backend(None, model)
}

/// Look up the reasoning capability mode for a model ID, preferring entries for
/// `backend_kind` when provided.
#[must_use]
pub fn model_reasoning_mode_for_backend(backend_kind: Option<&str>, model: &str) -> Option<ModelReasoningMode> {
  let normalized = model.trim().to_ascii_lowercase();
  if normalized.is_empty() {
    return None;
  }

  lookup_catalog_reasoning_mode(backend_kind, &normalized).or_else(|| lookup_legacy_reasoning_mode(&normalized))
}

/// Returns whether a request's `reasoning` config should be encoded for
/// `model`.
#[must_use]
pub fn should_encode_reasoning_for_model(model: &str, reasoning: Option<&Value>) -> bool {
  let Some(reasoning) = reasoning.filter(|value| !value.is_null()) else {
    return false;
  };
  parse_reasoning_policy(reasoning).allows_encoding(model_reasoning_mode(model))
}

/// Returns whether reasoning-inclusion flags (such as `include: ["reasoning"]`
/// or `includeThoughts`) are allowed for `model`. Suppresses known
/// non-reasoning models while allowing reasoning and unknown custom models.
#[must_use]
pub fn should_include_reasoning_for_model(model: &str) -> bool {
  model_reasoning_mode(model) != Some(ModelReasoningMode::None)
}

/// Apply model reasoning gating to `reasoning` and strip internal control
/// fields (such as `"policy"`).
///
/// Returns `None` if `reasoning` is absent, gated out by policy/capability, or
/// empty after stripping control fields.
#[must_use]
pub fn resolve_reasoning_for_model(model: &str, reasoning: Option<&Value>) -> Option<Value> {
  let reasoning = reasoning.filter(|value| !value.is_null())?;
  if !parse_reasoning_policy(reasoning).allows_encoding(model_reasoning_mode(model)) {
    return None;
  }
  match reasoning {
    Value::Object(map) => {
      let mut sanitized = map.clone();
      sanitized.remove("policy");
      (!sanitized.is_empty()).then_some(Value::Object(sanitized))
    }
    other => Some(other.clone()),
  }
}

fn is_official_vertex_host(host: &str) -> bool {
  if host == "aiplatform.googleapis.com" {
    return true;
  }
  host.strip_suffix("-aiplatform.googleapis.com").is_some_and(|region| {
    !region.is_empty()
      && !region.starts_with('-')
      && !region.ends_with('-')
      && region
        .bytes()
        .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
  })
}

/// Returns whether `endpoint` targets a known official provider host where
/// built-in catalog `ReasoningPolicy::DefaultOnly` assumptions are safe to
/// apply.
///
/// Recognizes official HTTPS endpoints for OpenAI (`api.openai.com`),
/// Anthropic (`api.anthropic.com`), Google Gemini
/// (`generativelanguage.googleapis.com`), Google Vertex AI
/// (`aiplatform.googleapis.com` and regional
/// `<location>-aiplatform.googleapis.com`), OpenRouter (`openrouter.ai`),
/// Cloudflare Workers AI (`api.cloudflare.com`), Perplexity
/// (`api.perplexity.ai`), and Fal (`fal.run`).
///
/// Custom or third-party endpoints (such as OpenAI-compatible reverse proxies
/// or self-hosted gateways) return `false`.
#[must_use]
pub fn is_official_provider_endpoint(endpoint: &str) -> bool {
  let Ok(url) = url::Url::parse(endpoint.trim()) else {
    return false;
  };
  if url.scheme() != "https" || url.port().is_some() || !url.username().is_empty() || url.password().is_some() {
    return false;
  }
  let Some(host) = url.host_str() else {
    return false;
  };
  matches!(
    host,
    "api.openai.com"
      | "api.anthropic.com"
      | "generativelanguage.googleapis.com"
      | "openrouter.ai"
      | "api.cloudflare.com"
      | "api.perplexity.ai"
      | "fal.run"
  ) || is_official_vertex_host(host)
}

/// Apply endpoint-level gating to a request's `reasoning` configuration.
///
/// - Official provider endpoints pass `reasoning` through unchanged.
/// - Custom / third-party endpoints suppress `ReasoningPolicy::DefaultOnly`
///   (returning `None`) so non-reasoning proxy models aliased to official model
///   names do not receive unsolicited reasoning parameters, while preserving
///   `ReasoningPolicy::Explicit`.
///
/// The returned reference keeps the original `"policy"` field intact so callers
/// can pass it directly into protocol encoders (`encode_chat_reasoning`,
/// `encode_responses_reasoning`, `encode_thinking_for_tool_choice`,
/// `encode_thinking_config`).
#[must_use]
pub fn apply_endpoint_reasoning_gating<'a>(endpoint: &str, reasoning: Option<&'a Value>) -> Option<&'a Value> {
  let reasoning = reasoning.filter(|value| !value.is_null())?;
  if parse_reasoning_policy(reasoning) == ReasoningPolicy::DefaultOnly && !is_official_provider_endpoint(endpoint) {
    return None;
  }
  Some(reasoning)
}

/// Returns whether a request's `reasoning` config should be encoded for
/// `(endpoint, model)`.
#[must_use]
pub fn should_encode_reasoning_for_endpoint(endpoint: &str, model: &str, reasoning: Option<&Value>) -> bool {
  let Some(gated) = apply_endpoint_reasoning_gating(endpoint, reasoning) else {
    return false;
  };
  should_encode_reasoning_for_model(model, Some(gated))
}

/// Apply both endpoint-level and model-level reasoning gating and strip
/// internal control fields (such as `"policy"`).
#[must_use]
pub fn resolve_reasoning_for_endpoint(endpoint: &str, model: &str, reasoning: Option<&Value>) -> Option<Value> {
  let gated = apply_endpoint_reasoning_gating(endpoint, reasoning)?;
  resolve_reasoning_for_model(model, Some(gated))
}

#[cfg(test)]
mod tests {
  use std::collections::BTreeMap;

  use serde_json::json;

  use super::*;

  #[test]
  fn catalog_entries_agree_on_reasoning_mode_for_shared_models() {
    let mut seen: BTreeMap<String, ModelReasoningMode> = BTreeMap::new();
    for entry in catalog_entries() {
      let Some(mode) = entry.reasoning_mode else {
        continue;
      };
      let mut ids = vec![
        entry.variant.raw_model_id.as_str(),
        entry.variant.canonical_key.as_str(),
      ];
      ids.extend(entry.variant.aliases.iter().map(String::as_str));
      if let Some(legacy) = &entry.variant.legacy_aliases {
        ids.extend(legacy.iter().map(String::as_str));
      }
      for id in ids {
        let lower = id.to_ascii_lowercase();
        let (stripped, _) = strip_known_model_prefix(&lower);
        if let Some(previous) = seen.insert(stripped.to_string(), mode) {
          assert_eq!(
            previous, mode,
            "conflicting reasoning mode for `{stripped}` (backend `{}`)",
            entry.variant.backend_kind
          );
        }
      }
    }
  }

  #[test]
  fn classifies_catalog_legacy_and_custom_models() {
    for (model, expected) in [
      // Always-on Gemini models (catalog + retired 2.5 legacy fallback)
      ("gemini-4-neon", Some(ModelReasoningMode::AlwaysOn)),
      ("google/gemini-4-neon", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-4-carbon", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-4-argon", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-4-hydrogen", Some(ModelReasoningMode::AlwaysOn)),
      ("models/gemini-4-hydrogen", Some(ModelReasoningMode::AlwaysOn)),
      ("google/gemini-4-hydrogen", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-3.8-flash", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-3.7-flash", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-3.6-flash", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-3.5-flash-lite", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-3.5-flash", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-3.1-pro-preview", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-3.1-flash-lite", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-3.1-flash-lite-preview", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-nano-banana-2.1", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-3.1-flash-image", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-3.1-flash-lite-image", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-2.5-flash", Some(ModelReasoningMode::AlwaysOn)),
      ("gemini-2.5-pro", Some(ModelReasoningMode::AlwaysOn)),
      // Always-on Claude 5 models (adaptive thinking on by default)
      ("claude-fable-5-2", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-fable-5.2", Some(ModelReasoningMode::AlwaysOn)),
      ("anthropic/claude-fable-5.2", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-fable-5-1", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-fable-5", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-mythos-5-2", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-mythos-5.2", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-mythos-5-1", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-mythos-5", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-mythos-preview", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-opus-5-5", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-opus-5-5@20260801", Some(ModelReasoningMode::AlwaysOn)),
      ("anthropic/claude-opus-5.5", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-opus-5", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-sonnet-5-5", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-sonnet-5.5", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-sonnet-5-5@20260801", Some(ModelReasoningMode::AlwaysOn)),
      ("anthropic/claude-sonnet-5.5", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-sonnet-5", Some(ModelReasoningMode::AlwaysOn)),
      ("claude-haiku-5-5", Some(ModelReasoningMode::AlwaysOn)),
      // Always-on OpenAI models (catalog + retired o1/o4-mini legacy fallback)
      ("gpt-6.2-astra", Some(ModelReasoningMode::AlwaysOn)),
      ("openai/gpt-6.2-astra", Some(ModelReasoningMode::AlwaysOn)),
      ("gpt-6.2-sol", Some(ModelReasoningMode::AlwaysOn)),
      ("gpt-6-astra", Some(ModelReasoningMode::AlwaysOn)),
      ("gpt-6-sol", Some(ModelReasoningMode::AlwaysOn)),
      ("gpt-6.1-sol", Some(ModelReasoningMode::AlwaysOn)),
      ("gpt-6.1-terra", Some(ModelReasoningMode::AlwaysOn)),
      ("gpt-6-luna", Some(ModelReasoningMode::AlwaysOn)),
      ("openai/gpt-6-luna", Some(ModelReasoningMode::AlwaysOn)),
      ("gpt-5.6-sol", Some(ModelReasoningMode::AlwaysOn)),
      ("gpt-5.6", Some(ModelReasoningMode::AlwaysOn)),
      ("gpt-5", Some(ModelReasoningMode::AlwaysOn)),
      ("gpt-5-2025-08-07", Some(ModelReasoningMode::AlwaysOn)),
      ("gpt-5-mini", Some(ModelReasoningMode::AlwaysOn)),
      ("gpt-5-nano", Some(ModelReasoningMode::AlwaysOn)),
      ("o1", Some(ModelReasoningMode::AlwaysOn)),
      ("o1-2024-12-17", Some(ModelReasoningMode::AlwaysOn)),
      ("o3", Some(ModelReasoningMode::AlwaysOn)),
      ("o4-mini", Some(ModelReasoningMode::AlwaysOn)),
      // Opt-in models (Claude 3.7/4.x, GPT-5.2, Gemini 2.5 Flash-Lite,
      // DeepSeek, Kimi, CF reasoning, Perplexity Deep Research)
      ("claude-opus-4-8", Some(ModelReasoningMode::OptIn)),
      ("anthropic/claude-opus-4.8", Some(ModelReasoningMode::OptIn)),
      ("claude-opus-4-7", Some(ModelReasoningMode::OptIn)),
      ("claude-opus-4-6", Some(ModelReasoningMode::OptIn)),
      ("claude-sonnet-4-6", Some(ModelReasoningMode::OptIn)),
      ("anthropic/claude-sonnet-4.6", Some(ModelReasoningMode::OptIn)),
      ("claude-haiku-4-5-20251001", Some(ModelReasoningMode::OptIn)),
      ("claude-sonnet-4-5-20250929", Some(ModelReasoningMode::OptIn)),
      ("claude-sonnet-4-5@20250929", Some(ModelReasoningMode::OptIn)),
      ("claude-opus-4-20250514", Some(ModelReasoningMode::OptIn)),
      ("claude-sonnet-4-20250514", Some(ModelReasoningMode::OptIn)),
      ("claude-3-7-sonnet-20250219", Some(ModelReasoningMode::OptIn)),
      ("claude-3-7-sonnet@20250219", Some(ModelReasoningMode::OptIn)),
      ("gemini-2.5-flash-lite", Some(ModelReasoningMode::OptIn)),
      ("gpt-5.2", Some(ModelReasoningMode::OptIn)),
      ("gpt-5.2-2025-12-11", Some(ModelReasoningMode::OptIn)),
      ("deepseek-v4-pro", Some(ModelReasoningMode::OptIn)),
      ("deepseek-flash", Some(ModelReasoningMode::OptIn)),
      ("kimi-k3", Some(ModelReasoningMode::OptIn)),
      ("kimi-k3.1-pro", Some(ModelReasoningMode::OptIn)),
      ("sonar-deep-research", Some(ModelReasoningMode::OptIn)),
      ("@cf/zai-org/glm-5.3", Some(ModelReasoningMode::OptIn)),
      (
        "@cf/deepseek-ai/deepseek-v4.1-flash-1017",
        Some(ModelReasoningMode::OptIn),
      ),
      // Known non-reasoning models (catalog + legacy)
      ("gpt-4o", Some(ModelReasoningMode::None)),
      ("gpt-4o-mini", Some(ModelReasoningMode::None)),
      ("openai/gpt-4o", Some(ModelReasoningMode::None)),
      ("gpt-4.1", Some(ModelReasoningMode::None)),
      ("gpt-4.1-mini", Some(ModelReasoningMode::None)),
      ("gpt-4.1-nano", Some(ModelReasoningMode::None)),
      ("gpt-4-turbo", Some(ModelReasoningMode::None)),
      ("gpt-3.5-turbo", Some(ModelReasoningMode::None)),
      ("dall-e-3", Some(ModelReasoningMode::None)),
      ("gpt-image-1", Some(ModelReasoningMode::None)),
      ("gpt-image-2.6-flare", Some(ModelReasoningMode::None)),
      ("claude-3-5-haiku", Some(ModelReasoningMode::None)),
      ("claude-3-5-haiku-20241022", Some(ModelReasoningMode::None)),
      ("claude-3-5-haiku@20241022", Some(ModelReasoningMode::None)),
      ("claude-3-5-sonnet-20241022", Some(ModelReasoningMode::None)),
      ("claude-3-opus-20240229", Some(ModelReasoningMode::None)),
      ("gemini-2.0-flash", Some(ModelReasoningMode::None)),
      ("gemini-2.0-flash-lite", Some(ModelReasoningMode::None)),
      ("gemini-1.5-pro", Some(ModelReasoningMode::None)),
      ("gemini-3-pro-image", Some(ModelReasoningMode::None)),
      ("gemini-2.5-flash-image", Some(ModelReasoningMode::None)),
      ("gemini-embedding-001", Some(ModelReasoningMode::None)),
      ("gemini-embedding-2", Some(ModelReasoningMode::None)),
      ("sonar", Some(ModelReasoningMode::None)),
      ("sonar-pro", Some(ModelReasoningMode::None)),
      ("morph-v3-fast", Some(ModelReasoningMode::None)),
      ("@cf/cloudflare/clairic", Some(ModelReasoningMode::None)),
      ("@cf/baai/bge-reranker-base", Some(ModelReasoningMode::None)),
      // Unknown / custom models
      ("my-custom-openai-model", None),
      ("vllm/qwen-3-custom", None),
      ("gemini-2.0-flash-thinking-exp", None),
      ("glm-5.4", None),
    ] {
      assert_eq!(model_reasoning_mode(model), expected, "model `{model}`");
    }
  }

  #[test]
  fn policy_truth_table_and_config_serialization() {
    let explicit = ReasoningConfig::explicit_effort("medium").to_value();
    assert_eq!(explicit, json!({ "effort": "medium" }));
    assert_eq!(parse_reasoning_policy(&explicit), ReasoningPolicy::Explicit);

    let default_only = ReasoningConfig::default_only_effort("minimal").to_value();
    assert_eq!(default_only, json!({ "policy": "default_only", "effort": "minimal" }));
    assert_eq!(parse_reasoning_policy(&default_only), ReasoningPolicy::DefaultOnly);

    assert_eq!(
      resolve_reasoning_for_model("gemini-4-hydrogen", Some(&default_only)),
      Some(json!({ "effort": "minimal" }))
    );
    assert_eq!(
      resolve_reasoning_for_model("claude-sonnet-5-5", Some(&default_only)),
      Some(json!({ "effort": "minimal" }))
    );
    assert_eq!(
      resolve_reasoning_for_model("claude-sonnet-4-6", Some(&default_only)),
      None
    );
    assert_eq!(resolve_reasoning_for_model("gpt-4o", Some(&default_only)), None);
    assert_eq!(
      resolve_reasoning_for_model("my-custom-model", Some(&default_only)),
      None
    );

    assert_eq!(
      resolve_reasoning_for_model("gemini-4-hydrogen", Some(&explicit)),
      Some(json!({ "effort": "medium" }))
    );
    assert_eq!(
      resolve_reasoning_for_model("claude-sonnet-4-6", Some(&explicit)),
      Some(json!({ "effort": "medium" }))
    );
    assert_eq!(resolve_reasoning_for_model("gpt-4o", Some(&explicit)), None);
    assert_eq!(
      resolve_reasoning_for_model("my-custom-model", Some(&explicit)),
      Some(json!({ "effort": "medium" }))
    );

    assert_eq!(
      resolve_reasoning_for_model("gemini-4-hydrogen", Some(&json!({ "policy": "default_only" }))),
      None
    );
  }

  #[test]
  fn classifies_official_vs_custom_endpoints_and_gates_default_only_reasoning() {
    for endpoint in [
      "https://api.openai.com/v1",
      "https://api.openai.com",
      "https://API.OPENAI.COM:443/v1",
      "https://api.anthropic.com",
      "https://api.anthropic.com/v1",
      "https://generativelanguage.googleapis.com/v1beta",
      "https://generativelanguage.googleapis.com/v1beta/openai",
      "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/anthropic",
      "https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5/publishers/anthropic",
      "https://europe-west4-aiplatform.googleapis.com/v1/projects/p/locations/europe-west4/publishers/google",
      "https://openrouter.ai/api/v1",
      "https://api.cloudflare.com/client/v4/accounts/acc/ai",
      "https://api.perplexity.ai",
      "https://fal.run",
    ] {
      assert!(is_official_provider_endpoint(endpoint), "expected official: {endpoint}");
    }

    for endpoint in [
      "https://gateway.example/v1",
      "https://my-openai-proxy.internal/v1",
      "http://127.0.0.1:8080/v1",
      "http://localhost:11434/v1",
      "http://api.openai.com/v1",
      "https://api.openai.com:8443/v1",
      "https://user:pass@api.openai.com/v1",
      "https://api.openai.com.evil.example/v1",
      "https://evil.com-aiplatform.googleapis.com/v1",
      "https://-aiplatform.googleapis.com/v1",
      "https://foo--aiplatform.googleapis.com/v1",
      "",
      "not-a-url",
    ] {
      assert!(!is_official_provider_endpoint(endpoint), "expected custom: {endpoint}");
    }

    let default_only = ReasoningConfig::default_only_effort("minimal").to_value();
    let explicit = ReasoningConfig::explicit_effort("medium").to_value();

    for (endpoint, model) in [
      ("https://api.openai.com/v1", "gpt-6-luna"),
      ("https://api.openai.com/v1", "gpt-5"),
      ("https://generativelanguage.googleapis.com/v1beta", "gemini-4-hydrogen"),
      ("https://api.anthropic.com", "claude-sonnet-5-5"),
      (
        "https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5/publishers/anthropic",
        "claude-sonnet-5-5",
      ),
      ("https://openrouter.ai/api/v1", "openai/gpt-6-luna"),
    ] {
      assert_eq!(
        apply_endpoint_reasoning_gating(endpoint, Some(&default_only)),
        Some(&default_only),
        "official endpoint keeps default_only ({endpoint})"
      );
      assert!(
        should_encode_reasoning_for_endpoint(endpoint, model, Some(&default_only)),
        "official endpoint allows default_only ({endpoint}, {model})"
      );
      assert_eq!(
        resolve_reasoning_for_endpoint(endpoint, model, Some(&default_only)),
        Some(json!({ "effort": "minimal" })),
        "official endpoint resolves default_only ({endpoint}, {model})"
      );
    }

    for custom_endpoint in ["https://gateway.example/v1", "http://127.0.0.1:8080/v1"] {
      for model in ["gpt-6-luna", "gpt-5", "gemini-4-hydrogen", "claude-sonnet-5-5"] {
        assert_eq!(
          apply_endpoint_reasoning_gating(custom_endpoint, Some(&default_only)),
          None,
          "custom endpoint suppresses default_only ({custom_endpoint}, {model})"
        );
        assert!(
          !should_encode_reasoning_for_endpoint(custom_endpoint, model, Some(&default_only)),
          "custom endpoint blocks default_only ({custom_endpoint}, {model})"
        );
        assert_eq!(
          resolve_reasoning_for_endpoint(custom_endpoint, model, Some(&default_only)),
          None,
          "custom endpoint resolves default_only to None ({custom_endpoint}, {model})"
        );
        assert_eq!(
          apply_endpoint_reasoning_gating(custom_endpoint, Some(&explicit)),
          Some(&explicit),
          "custom endpoint preserves explicit ({custom_endpoint}, {model})"
        );
        assert!(
          should_encode_reasoning_for_endpoint(custom_endpoint, model, Some(&explicit)),
          "custom endpoint allows explicit ({custom_endpoint}, {model})"
        );
        assert_eq!(
          resolve_reasoning_for_endpoint(custom_endpoint, model, Some(&explicit)),
          Some(json!({ "effort": "medium" })),
          "custom endpoint resolves explicit ({custom_endpoint}, {model})"
        );
      }
    }
  }
}
