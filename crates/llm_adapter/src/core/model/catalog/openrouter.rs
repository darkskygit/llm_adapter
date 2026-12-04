use std::collections::BTreeMap;

use super::{
  BackendRequestLayer, CapabilityAttachmentContract, CatalogEntry, ModelRegistryRouteContract,
  capability_with_attachments, entry, variant,
};
use crate::core::ModelReasoningMode;

pub(super) fn openrouter_variants(image_attachment: &CapabilityAttachmentContract) -> Vec<CatalogEntry> {
  [
    (
      "claude-fable-5-2",
      "anthropic/claude-fable-5.2",
      &["claude-fable-5.2"][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "claude-fable-5-1",
      "anthropic/claude-fable-5.1",
      &["claude-fable-5.1"][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "claude-opus-5-5",
      "anthropic/claude-opus-5.5",
      &["claude-opus-5.5"][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "claude-sonnet-5-5",
      "anthropic/claude-sonnet-5.5",
      &["claude-sonnet-5.5"][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "claude-haiku-5-5",
      "anthropic/claude-haiku-5.5",
      &["claude-haiku-5.5"][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "gpt-6.2-astra",
      "openai/gpt-6.2-astra",
      &[][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "gpt-6.2-sol",
      "openai/gpt-6.2-sol",
      &[][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "gpt-6.1-sol",
      "openai/gpt-6.1-sol",
      &[][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "gpt-6.1-terra",
      "openai/gpt-6.1-terra",
      &[][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "gpt-6-astra",
      "openai/gpt-6-astra",
      &[][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "gpt-6-sol",
      "openai/gpt-6-sol",
      &[][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "gpt-6-luna",
      "openai/gpt-6-luna",
      &[][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "gemini-4-neon",
      "google/gemini-4-neon",
      &[][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "gemini-4-hydrogen",
      "google/gemini-4-hydrogen",
      &[][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "gemini-4-carbon",
      "google/gemini-4-carbon",
      &[][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "gemini-4-argon",
      "google/gemini-4-argon",
      &[][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "gemini-3.8-flash",
      "google/gemini-3.8-flash",
      &[][..],
      ModelReasoningMode::AlwaysOn,
      false,
    ),
    (
      "claude-opus-4.8",
      "anthropic/claude-opus-4.8",
      &["claude-opus-4-8"][..],
      ModelReasoningMode::OptIn,
      false,
    ),
    (
      "claude-sonnet-4.6",
      "anthropic/claude-sonnet-4.6",
      &["claude-sonnet-4-6"][..],
      ModelReasoningMode::OptIn,
      false,
    ),
    ("gpt-4.1", "openai/gpt-4.1", &[][..], ModelReasoningMode::None, true),
    (
      "gpt-4.1-mini",
      "openai/gpt-4.1-mini",
      &[][..],
      ModelReasoningMode::None,
      true,
    ),
    ("gpt-4o", "openai/gpt-4o", &[][..], ModelReasoningMode::None, false),
    (
      "gpt-4o-mini",
      "openai/gpt-4o-mini",
      &[][..],
      ModelReasoningMode::None,
      true,
    ),
  ]
  .into_iter()
  .map(|(logical, wire, aliases, reasoning_mode, rerank)| {
    let mut outputs = vec!["text", "object", "structured"];
    if rerank {
      outputs.push("rerank");
    }
    let flags = if reasoning_mode.supports_reasoning() {
      &["tool_calling_supported", "reasoning_supported"][..]
    } else {
      &["tool_calling_supported"][..]
    };
    let mut model = variant(
      "openrouter",
      logical,
      wire,
      aliases,
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &outputs,
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      None,
      flags,
      None,
    );
    model.route_overrides = Some(
      ["text", "structured", "rerank"]
        .into_iter()
        .map(|operation| {
          (
            operation.to_string(),
            ModelRegistryRouteContract {
              request_layers: vec![
                BackendRequestLayer::OpenrouterResponses,
                BackendRequestLayer::OpenrouterChatCompletions,
                BackendRequestLayer::OpenrouterAnthropic,
              ],
            },
          )
        })
        .collect::<BTreeMap<_, _>>(),
    );
    entry(model, Some(reasoning_mode))
  })
  .collect()
}
