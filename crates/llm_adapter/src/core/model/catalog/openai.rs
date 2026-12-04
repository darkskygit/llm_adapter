use std::collections::BTreeMap;

use super::{
  BackendRequestLayer,
  helpers::{
    CapabilityAttachmentContract, CatalogEntry, ModelRegistryVariantContract, capability, capability_with_attachments,
    entry, route, variant,
  },
};
use crate::core::ModelReasoningMode;

pub(super) fn openai_variants(image_attachment: &CapabilityAttachmentContract) -> Vec<CatalogEntry> {
  let always_on = [
    variant(
      "openai_responses",
      "gpt-6.2-astra",
      "gpt-6.2-astra",
      &["gpt-6.2-astra"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("responses"),
      &["reasoning_supported"],
      Some("GPT-6.2 Astra"),
    ),
    variant(
      "openai_responses",
      "gpt-6.2-sol",
      "gpt-6.2-sol",
      &["gpt-6.2-sol"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("responses"),
      &["reasoning_supported"],
      Some("GPT-6.2 Sol"),
    ),
    variant(
      "openai_responses",
      "gpt-6-astra",
      "gpt-6-astra",
      &["gpt-6-astra"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("responses"),
      &["reasoning_supported"],
      Some("GPT-6 Astra"),
    ),
    variant(
      "openai_responses",
      "gpt-6-sol",
      "gpt-6-sol",
      &["gpt-6-sol"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("responses"),
      &["reasoning_supported"],
      Some("GPT-6 Sol"),
    ),
    variant(
      "openai_responses",
      "gpt-6.1-sol",
      "gpt-6.1-sol",
      &["gpt-6.1-sol"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("responses"),
      &["reasoning_supported"],
      Some("GPT-6.1 Sol"),
    ),
    variant(
      "openai_responses",
      "gpt-6.1-terra",
      "gpt-6.1-terra",
      &["gpt-6.1-terra"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("responses"),
      &["reasoning_supported"],
      Some("GPT-6.1 Terra"),
    ),
    variant(
      "openai_responses",
      "gpt-6-luna",
      "gpt-6-luna",
      &["gpt-6-luna"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("responses"),
      &["reasoning_supported"],
      Some("GPT-6 Luna"),
    ),
    variant(
      "openai_responses",
      "gpt-5.6-sol",
      "gpt-5.6-sol",
      &["gpt-5.6-sol", "gpt-5.6"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        true,
      )],
      Some("responses"),
      &["reasoning_supported"],
      Some("GPT 5.6 Sol"),
    ),
    variant(
      "openai_responses",
      "gpt-5.6-terra",
      "gpt-5.6-terra",
      &["gpt-5.6-terra"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("responses"),
      &["reasoning_supported"],
      Some("GPT 5.6 Terra"),
    ),
    variant(
      "openai_responses",
      "gpt-5.6-luna",
      "gpt-5.6-luna",
      &["gpt-5.6-luna"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("responses"),
      &["reasoning_supported"],
      Some("GPT 5.6 Luna"),
    ),
    variant(
      "openai_responses",
      "gpt-5",
      "gpt-5",
      &["gpt-5"],
      &["gpt-5-2025-08-07"],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("responses"),
      &[],
      Some("GPT 5"),
    ),
    variant(
      "openai_responses",
      "gpt-5-mini",
      "gpt-5-mini",
      &["gpt-5-mini"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("responses"),
      &[],
      Some("GPT 5 Mini"),
    ),
    variant(
      "openai_responses",
      "gpt-5-nano",
      "gpt-5-nano",
      &["gpt-5-nano"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("responses"),
      &[],
      Some("GPT 5 Nano"),
    ),
    variant(
      "openai_chat",
      "o3",
      "o3",
      &["o3"],
      &[],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("chat_completions"),
      &[],
      Some("GPT O3"),
    ),
  ];

  let opt_in = [ModelRegistryVariantContract {
    route_overrides: Some(BTreeMap::from([(
      "rerank".to_string(),
      route(BackendRequestLayer::ChatCompletions),
    )])),
    ..variant(
      "openai_responses",
      "gpt-5.2",
      "gpt-5.2",
      &["gpt-5.2"],
      &["gpt-5.2-2025-12-11"],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object", "rerank", "structured"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("responses"),
      &[],
      Some("GPT 5.2"),
    )
  }];

  let non_reasoning = [
    variant(
      "openai_responses",
      "gpt-4o",
      "gpt-4o",
      &["gpt-4o"],
      &["gpt-4o-2024-08-06"],
      vec![capability_with_attachments(
        &["text", "image"],
        &["text", "object"],
        image_attachment.clone(),
        Some(image_attachment.clone()),
        false,
      )],
      Some("responses"),
      &[],
      Some("GPT 4o"),
    ),
    ModelRegistryVariantContract {
      route_overrides: Some(BTreeMap::from([(
        "rerank".to_string(),
        route(BackendRequestLayer::ChatCompletions),
      )])),
      ..variant(
        "openai_responses",
        "gpt-4o-mini",
        "gpt-4o-mini",
        &["gpt-4o-mini"],
        &["gpt-4o-mini-2024-07-18"],
        vec![capability_with_attachments(
          &["text", "image"],
          &["text", "object", "rerank"],
          image_attachment.clone(),
          Some(image_attachment.clone()),
          false,
        )],
        Some("responses"),
        &[],
        Some("GPT 4o Mini"),
      )
    },
    ModelRegistryVariantContract {
      route_overrides: Some(BTreeMap::from([(
        "rerank".to_string(),
        route(BackendRequestLayer::ChatCompletions),
      )])),
      ..variant(
        "openai_responses",
        "gpt-4.1",
        "gpt-4.1",
        &["gpt-4.1"],
        &["gpt-4.1-2025-04-14"],
        vec![capability_with_attachments(
          &["text", "image"],
          &["text", "object", "rerank", "structured"],
          image_attachment.clone(),
          Some(image_attachment.clone()),
          true,
        )],
        Some("responses"),
        &[],
        Some("GPT 4.1"),
      )
    },
    ModelRegistryVariantContract {
      route_overrides: Some(BTreeMap::from([(
        "rerank".to_string(),
        route(BackendRequestLayer::ChatCompletions),
      )])),
      ..variant(
        "openai_responses",
        "gpt-4.1-mini",
        "gpt-4.1-mini",
        &["gpt-4.1-mini"],
        &[],
        vec![capability_with_attachments(
          &["text", "image"],
          &["text", "object", "rerank", "structured"],
          image_attachment.clone(),
          Some(image_attachment.clone()),
          false,
        )],
        Some("responses"),
        &[],
        Some("GPT 4.1 Mini"),
      )
    },
    variant(
      "openai_responses",
      "text-embedding-3-large",
      "text-embedding-3-large",
      &["text-embedding-3-large"],
      &[],
      vec![capability(&["text"], &["embedding"], true)],
      Some("openai_embeddings"),
      &[],
      None,
    ),
    variant(
      "openai_responses",
      "text-embedding-3-small",
      "text-embedding-3-small",
      &["text-embedding-3-small"],
      &[],
      vec![capability(&["text"], &["embedding"], false)],
      Some("openai_embeddings"),
      &[],
      None,
    ),
  ];

  always_on
    .into_iter()
    .map(|item| entry(item, Some(ModelReasoningMode::AlwaysOn)))
    .chain(
      opt_in
        .into_iter()
        .map(|item| entry(item, Some(ModelReasoningMode::OptIn))),
    )
    .chain(
      non_reasoning
        .into_iter()
        .map(|item| entry(item, Some(ModelReasoningMode::None))),
    )
    .collect()
}
