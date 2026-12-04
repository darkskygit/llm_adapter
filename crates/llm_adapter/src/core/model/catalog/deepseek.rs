use super::helpers::{
  CapabilityAttachmentContract, CatalogEntry, capability, capability_with_attachments, entry, variant,
};
use crate::core::ModelReasoningMode;

pub(super) fn deepseek_variants(image_attachment: &CapabilityAttachmentContract) -> Vec<CatalogEntry> {
  vec![
    variant(
      "deepseek",
      "deepseek-v4-pro",
      "deepseek-v4-pro",
      &["deepseek-v4-pro"],
      &[],
      vec![capability(&["text"], &["text", "object", "structured"], true)],
      Some("chat_completions"),
      &["reasoning_supported"],
      Some("DeepSeek V4 Pro"),
    ),
    variant(
      "deepseek",
      "deepseek-flash",
      "deepseek-flash",
      &["deepseek-flash"],
      &["deepseek-v4-flash", "deepseek-v4-flash-vision-exp"],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("chat_completions"),
      &["reasoning_supported"],
      Some("DeepSeek V4.1 Flash"),
    ),
  ]
  .into_iter()
  .map(|item| entry(item, Some(ModelReasoningMode::OptIn)))
  .collect()
}
