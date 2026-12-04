use super::helpers::{CapabilityAttachmentContract, CatalogEntry, capability_with_attachments, entry, variant};
use crate::core::ModelReasoningMode;

pub(super) fn openai_image_variants(image_attachment: &CapabilityAttachmentContract) -> Vec<CatalogEntry> {
  vec![
    variant(
      "openai_responses",
      "gpt-image-2.6-flare",
      "gpt-image-2.6-flare",
      &["gpt-image-2.6-flare"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["image"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        true,
      )],
      Some("openai_images"),
      &[],
      Some("GPT Image 2.6 Flare"),
    ),
    variant(
      "openai_responses",
      "gpt-image-2.6-sunburst",
      "gpt-image-2.6-sunburst",
      &["gpt-image-2.6-sunburst"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["image"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("openai_images"),
      &[],
      Some("GPT Image 2.6 Sunburst"),
    ),
    variant(
      "openai_responses",
      "gpt-image-2.5-flare",
      "gpt-image-2.5-flare",
      &["gpt-image-2.5-flare"],
      &["gpt-image-2.5-flare-2026-09-08"],
      vec![capability_with_attachments(
        &["text", "image"],
        &["image"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("openai_images"),
      &[],
      Some("GPT Image 2.5 Flare"),
    ),
    variant(
      "openai_responses",
      "gpt-image-2.5-sunburst",
      "gpt-image-2.5-sunburst",
      &["gpt-image-2.5-sunburst"],
      &["gpt-image-2.5-sunburst-2026-09-08"],
      vec![capability_with_attachments(
        &["text", "image"],
        &["image"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("openai_images"),
      &[],
      Some("GPT Image 2.5 Sunburst"),
    ),
    variant(
      "openai_responses",
      "gpt-image-2",
      "gpt-image-2",
      &["gpt-image-2"],
      &["gpt-image-2-2026-04-21"],
      vec![capability_with_attachments(
        &["text", "image"],
        &["image"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("openai_images"),
      &[],
      Some("GPT Image 2"),
    ),
  ]
  .into_iter()
  .map(|item| entry(item, Some(ModelReasoningMode::None)))
  .collect()
}
