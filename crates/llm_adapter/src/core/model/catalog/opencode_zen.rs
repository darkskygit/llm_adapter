use super::helpers::{CatalogEntry, capability, entry, variant};

pub(super) fn opencode_zen_variants() -> Vec<CatalogEntry> {
  [
    ("kimi-k3", "OpenCode Zen Kimi K3", true),
    ("kimi-k3.1-pro", "OpenCode Zen Kimi K3.1 Pro", false),
    ("deepseek-v4-pro", "OpenCode Zen DeepSeek V4 Pro", false),
    ("deepseek-v4.1-flash", "OpenCode Zen DeepSeek V4.1 Flash", false),
    (
      "deepseek-v4.1-flash-free",
      "OpenCode Zen DeepSeek V4.1 Flash Free",
      false,
    ),
    ("glm-5.3", "OpenCode Zen GLM 5.3", false),
    ("glm-5.3-flash", "OpenCode Zen GLM 5.3 Flash", false),
    ("gemini-4-neon", "OpenCode Zen Gemini 4 Neon", false),
    ("gemini-4-hydrogen", "OpenCode Zen Gemini 4 Hydrogen", false),
    ("gemini-4-carbon", "OpenCode Zen Gemini 4 Carbon", false),
    ("gemini-4-argon", "OpenCode Zen Gemini 4 Argon", false),
    ("gemini-3.8-flash", "OpenCode Zen Gemini 3.8 Flash", false),
    ("gpt-6.2-astra", "OpenCode Zen GPT-6.2 Astra", false),
    ("gpt-6.2-sol", "OpenCode Zen GPT-6.2 Sol", false),
    ("gpt-6.1-sol", "OpenCode Zen GPT-6.1 Sol", false),
    ("gpt-6-astra", "OpenCode Zen GPT-6 Astra", false),
    ("gpt-6-sol", "OpenCode Zen GPT-6 Sol", false),
    ("gpt-6-luna", "OpenCode Zen GPT-6 Luna", false),
    ("claude-fable-5-2", "OpenCode Zen Claude Fable 5.2", false),
    ("claude-opus-5-5", "OpenCode Zen Claude Opus 5.5", false),
    ("claude-sonnet-5-5", "OpenCode Zen Claude Sonnet 5.5", false),
    ("claude-haiku-5-5", "OpenCode Zen Claude Haiku 5.5", false),
    ("qwen3.8-max", "OpenCode Zen Qwen3.8 Max", false),
    ("qwen3.8-flash", "OpenCode Zen Qwen3.8 Flash", false),
    ("qwen3.6-plus", "OpenCode Zen Qwen3.6 Plus", false),
    ("qwen3.5-plus", "OpenCode Zen Qwen3.5 Plus", false),
    ("minimax-m3", "OpenCode Zen MiniMax M3", false),
    ("minimax-m2.7", "OpenCode Zen MiniMax M2.7", false),
    ("minimax-m2.5", "OpenCode Zen MiniMax M2.5", false),
    ("mimo-v2.6-flash-free", "OpenCode Zen MiMo V2.6 Flash Free", false),
    ("grok-4.7", "OpenCode Zen Grok 4.7", false),
    ("grok-4.6", "OpenCode Zen Grok 4.6", false),
    ("grok-4.5", "OpenCode Zen Grok 4.5", false),
    ("grok-build-0.1", "OpenCode Zen Grok Build 0.1", false),
    ("mistral-large-4", "OpenCode Zen Mistral Large 4", false),
    ("muse-ember-1.0", "OpenCode Zen Muse Ember 1.0", false),
    ("muse-wonder-1.0", "OpenCode Zen Muse Wonder 1.0", false),
    ("muse-spark-1.3", "OpenCode Zen Muse Spark 1.3", false),
    ("jev-1.14", "OpenCode Zen Jev 1.14", false),
    ("jev-1.13-free", "OpenCode Zen Jev 1.13 Free", false),
    ("hy4-flash-free", "OpenCode Zen HY 4 Flash Free", false),
    ("flint-40b-free", "OpenCode Zen Flint 40B Free", false),
    ("iceman-free", "OpenCode Zen Iceman Free", false),
    (
      "nemotron-3.5-super-vl-free",
      "OpenCode Zen Nemotron 3.5 Super VL Free",
      false,
    ),
    (
      "nemotron-3.5-lightning-free",
      "OpenCode Zen Nemotron 3.5 Lightning Free",
      false,
    ),
    ("seaglass-alpha-free", "OpenCode Zen Seaglass Alpha Free", false),
    ("big-pickle", "OpenCode Zen Big Pickle", false),
  ]
  .into_iter()
  .map(|(id, display_name, default_for_output_type)| {
    let prefixed = format!("opencode/{id}");
    entry(
      variant(
        "opencode_zen",
        id,
        id,
        &[prefixed.as_str()],
        &[],
        vec![capability(
          &["text"],
          &["text", "object", "structured"],
          default_for_output_type,
        )],
        Some("chat_completions"),
        &["omit_tool_choice"],
        Some(display_name),
      ),
      None,
    )
  })
  .collect()
}
