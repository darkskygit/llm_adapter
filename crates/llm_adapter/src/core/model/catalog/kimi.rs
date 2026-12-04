use super::helpers::{
  CapabilityAttachmentContract, CatalogEntry, capability, capability_with_attachments, entry, variant,
};
use crate::core::ModelReasoningMode;

pub(super) fn kimi_variants(image_attachment: &CapabilityAttachmentContract) -> Vec<CatalogEntry> {
  vec![
    variant(
      "kimi",
      "kimi-k3.1-pro",
      "kimi-k3.1-pro",
      &["kimi-k3.1-pro"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("chat_completions"),
      &["reasoning_supported"],
      Some("Kimi K3.1 Pro"),
    ),
    variant(
      "kimi",
      "kimi-k3.1-pro-highspeed",
      "kimi-k3.1-pro-highspeed",
      &["kimi-k3.1-pro-highspeed"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("chat_completions"),
      &["reasoning_supported"],
      Some("Kimi K3.1 Pro Highspeed"),
    ),
    variant(
      "kimi",
      "kimi-k3",
      "kimi-k3",
      &["kimi-k3"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        true,
      )],
      Some("chat_completions"),
      &["omit_tool_choice", "reasoning_supported"],
      Some("Kimi K3"),
    ),
    variant(
      "kimi",
      "kimi-k2.7-code-highspeed",
      "kimi-k2.7-code-highspeed",
      &["kimi-k2.7-code-highspeed"],
      &[],
      vec![capability(&["text"], &["text", "object", "structured"], false)],
      Some("chat_completions"),
      &["omit_tool_choice", "reasoning_supported"],
      Some("Kimi K2.7 Code Highspeed"),
    ),
    variant(
      "kimi",
      "kimi-k2.7-code",
      "kimi-k2.7-code",
      &["kimi-k2.7-code"],
      &[],
      vec![capability(&["text"], &["text", "object", "structured"], false)],
      Some("chat_completions"),
      &["omit_tool_choice", "reasoning_supported"],
      Some("Kimi K2.7 Code"),
    ),
    variant(
      "kimi",
      "kimi-k2.6",
      "kimi-k2.6",
      &["kimi-k2.6"],
      &[],
      vec![capability(&["text"], &["text", "object", "structured"], false)],
      Some("chat_completions"),
      &["omit_tool_choice", "reasoning_supported"],
      Some("Kimi K2.6"),
    ),
  ]
  .into_iter()
  .map(|item| entry(item, Some(ModelReasoningMode::OptIn)))
  .collect()
}
