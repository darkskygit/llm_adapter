mod chat;
mod embedding;
mod image;
mod model;
mod prompt;
pub mod prompt_template;
mod reasoning;
mod request_builder;
mod rerank;
mod stream;
mod structured;

pub use chat::{
  CoreAttachmentKind, CoreContent, CoreMessage, CorePromptCache, CoreRequest, CoreResponse, CoreRole, CoreTimings,
  CoreToolChoice, CoreToolChoiceMode, CoreToolDefinition, CoreUsage, ReasoningOrigin,
};
pub(crate) use chat::{is_media_type_token, parse_base64_data_uri};
pub use embedding::{EmbeddingRequest, EmbeddingResponse, EmbeddingUsage};
pub(crate) use image::image_data_url_parts;
pub use image::{
  ImageArtifact, ImageEditRequest, ImageFormat, ImageGenerateRequest, ImageInput, ImageOptions, ImageProviderOptions,
  ImageRequest, ImageResponse, ImageUsage,
};
pub use model::{
  CandidateModel, CapabilityAttachment, ModelCapability, ModelConditions, ModelRegistryRoute, ModelRegistryVariant,
  ResolvedModelRegistryRoute, default_model_registry_variants, matches_model_capability, matches_requested_model_list,
  normalize_requested_model_id, resolve_model_registry_variant, select_model_id, select_model_registry_variant,
};
pub use prompt::{
  AttachmentCapability, CanonicalPromptAttachment, CanonicalPromptMessage, PromptAttachmentAliasInput,
  PromptAttachmentInput, PromptAttachmentInputKind, PromptAttachmentKind, PromptAttachmentProviderHint,
  PromptAttachmentSourceKind, PromptDataAttachmentInput, PromptFileHandleAttachmentInput, PromptMessageInput,
  PromptModelConditions, PromptRole, PromptUrlAttachmentInput, canonicalize_prompt_messages,
  infer_model_conditions_from_prompt_messages, materialize_core_messages, parse_data_url,
  validate_attachment_capability,
};
pub use reasoning::{
  ModelReasoningMode, ReasoningConfig, ReasoningPolicy, apply_endpoint_reasoning_gating, is_official_provider_endpoint,
  model_reasoning_mode, model_reasoning_mode_for_backend, parse_reasoning_policy, resolve_reasoning_for_endpoint,
  resolve_reasoning_for_model, should_encode_reasoning_for_endpoint, should_encode_reasoning_for_model,
  should_include_reasoning_for_model,
};
pub use request_builder::{
  CanonicalChatRequest, CanonicalStructuredRequest, ImageRequestBuildOptions, ImageRequestFromMessages,
  build_canonical_chat_request, build_canonical_structured_request, build_image_request_from_prompt_messages,
};
pub use rerank::{RerankCandidate, RerankRequest, RerankResponse};
pub use stream::StreamEvent;
pub use structured::{StructuredRequest, StructuredResponse};
