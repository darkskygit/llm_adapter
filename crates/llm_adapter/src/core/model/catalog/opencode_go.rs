use super::helpers::{CatalogEntry, capability, entry, variant};

pub(super) fn opencode_go_variants() -> Vec<CatalogEntry> {
  [
    ("kimi-k3", "OpenCode Go Kimi K3", true),
    ("kimi-k3.1-pro", "OpenCode Go Kimi K3.1 Pro", false),
    ("deepseek-v4-pro", "OpenCode Go DeepSeek V4 Pro", false),
    ("deepseek-v4.1-flash", "OpenCode Go DeepSeek V4.1 Flash", false),
    ("glm-5.4", "OpenCode Go GLM 5.4", false),
    ("glm-5.3", "OpenCode Go GLM 5.3", false),
    ("glm-5.3-flash", "OpenCode Go GLM 5.3 Flash", false),
    ("gemini-4-argon", "OpenCode Go Gemini 4 Argon", false),
    ("qwen4-max", "OpenCode Go Qwen4 Max", false),
    ("qwen3.8-max", "OpenCode Go Qwen3.8 Max", false),
    ("qwen3.8-flash", "OpenCode Go Qwen3.8 Flash", false),
    ("qwen3.7-plus", "OpenCode Go Qwen3.7 Plus", false),
    ("grok-4.7", "OpenCode Go Grok 4.7", false),
    ("gpt-6-luna", "OpenCode Go GPT-6 Luna", false),
    ("gpt-5.6-luna", "OpenCode Go GPT-5.6 Luna", false),
    ("claude-haiku-5-5", "OpenCode Go Claude Haiku 5.5", false),
    ("hy4", "OpenCode Go HY 4", false),
    ("hy4-preview", "OpenCode Go HY 4 Preview", false),
    ("hy4-flash", "OpenCode Go HY 4 Flash", false),
    ("hy3", "OpenCode Go HY 3", false),
    ("mimo-v2.6-pro", "OpenCode Go MiMo V2.6 Pro", false),
    ("mimo-v2.6-flash", "OpenCode Go MiMo V2.6 Flash", false),
    ("minimax-m4", "OpenCode Go MiniMax M4", false),
    ("minimax-m3.1-flash", "OpenCode Go MiniMax M3.1 Flash", false),
    ("minimax-m3", "OpenCode Go MiniMax M3", false),
    ("step-5", "OpenCode Go Step 5", false),
    ("longcat-2.5", "OpenCode Go LongCat 2.5", false),
    ("beam-contributor", "OpenCode Go Beam Contributor", false),
    ("iceman-contributor-free", "OpenCode Go Iceman Contributor Free", false),
    (
      "muse-spark-1.3-contributor",
      "OpenCode Go Muse Spark 1.3 Contributor",
      false,
    ),
    (
      "muse-spark-1.2-contributor",
      "OpenCode Go Muse Spark 1.2 Contributor",
      false,
    ),
    ("jev-1.14", "OpenCode Go Jev 1.14", false),
  ]
  .into_iter()
  .map(|(id, display_name, default_for_output_type)| {
    let prefixed = format!("opencode-go/{id}");
    entry(
      variant(
        "opencode_go",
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
