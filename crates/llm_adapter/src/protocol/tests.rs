use serde_json::{Value, json};

use super::{ProtocolError, anthropic, gemini, openai};
use crate::{core::CoreResponse, test_support::sample_response_with_reasoning_tool_call};

#[test]
fn decode_should_support_string_number_and_call_id_fallback_across_providers() {
  struct Case {
    name: &'static str,
    decode: fn(&Value) -> Result<CoreResponse, ProtocolError>,
    input: Value,
    expected_prompt_tokens: u32,
    expected_completion_tokens: u32,
    expected_total_tokens: u32,
    expected_cached_tokens: Option<u32>,
    expected_call_id: &'static str,
    expected_finish_reason: Option<&'static str>,
    expected_tool_result_output: Option<Value>,
  }

  let cases = vec![
    Case {
      name: "openai_chat",
      decode: openai::chat::response::decode,
      input: json!({
        "id": "chat_3",
        "model": "gpt-4.1",
        "choices": [{
          "index": 0,
          "message": {
            "role": "assistant",
            "content": Value::Null,
            "tool_calls": [{
              "call_id": "call_fallback_1",
              "type": "function",
              "function": { "name": "doc_read", "arguments": "{\"docId\":\"a1\"}" }
            }]
          },
          "finish_reason": "tool_calls"
        }],
        "usage": {
          "prompt_tokens": "10",
          "completion_tokens": "2",
          "total_tokens": "12",
          "prompt_tokens_details": { "cached_tokens": "3" }
        }
      }),
      expected_prompt_tokens: 10,
      expected_completion_tokens: 2,
      expected_total_tokens: 12,
      expected_cached_tokens: Some(3),
      expected_call_id: "call_fallback_1",
      expected_finish_reason: None,
      expected_tool_result_output: None,
    },
    Case {
      name: "openai_responses",
      decode: openai::responses::response::decode,
      input: json!({
        "id": "resp_3",
        "model": "gpt-4.1",
        "status": "completed",
        "usage": {
          "input_tokens": "8",
          "output_tokens": "4",
          "total_tokens": "12",
          "input_tokens_details": { "cached_tokens": "2" }
        },
        "output": [{
          "type": "function_call",
          "id": "call_fallback_2",
          "name": "doc_read",
          "arguments": "{\"docId\":\"a2\"}"
        }]
      }),
      expected_prompt_tokens: 8,
      expected_completion_tokens: 4,
      expected_total_tokens: 12,
      expected_cached_tokens: Some(2),
      expected_call_id: "call_fallback_2",
      expected_finish_reason: None,
      expected_tool_result_output: None,
    },
    Case {
      name: "anthropic",
      decode: anthropic::response::decode,
      input: json!({
        "id": "msg_3",
        "model": "claude-sonnet-4-5-20250929",
        "content": [
          { "type": "thinking", "text": "drafting plan" },
          { "type": "tool_use", "name": "doc_read", "input": { "docId": "a3" } },
          { "type": "tool_result", "content": "{\"ok\":true}" }
        ],
        "usage": {
          "input_tokens": "7",
          "output_tokens": "5",
          "cache_read_input_tokens": "2",
          "cache_creation_input_tokens": "1"
        },
        "stop_reason": "max_tokens"
      }),
      expected_prompt_tokens: 10,
      expected_completion_tokens: 5,
      expected_total_tokens: 15,
      expected_cached_tokens: Some(2),
      expected_call_id: "call_0",
      expected_finish_reason: Some("length"),
      expected_tool_result_output: Some(json!({ "ok": true })),
    },
    Case {
      name: "gemini",
      decode: gemini::response::decode,
      input: json!({
        "responseId": "resp_4",
        "modelVersion": "gemini-2.5-flash",
        "candidates": [{
          "content": {
            "role": "model",
            "parts": [
              { "text": "drafting plan", "thought": true, "thoughtSignature": "sig_1" },
              { "functionCall": { "name": "doc_read", "args": { "docId": "a4" } } },
              { "functionResponse": { "name": "doc_read", "response": { "output": { "ok": true } } } }
            ]
          },
          "finishReason": "FINISH_REASON_MAX_TOKENS"
        }],
        "usageMetadata": {
          "promptTokenCount": "6",
          "candidatesTokenCount": "3",
          "totalTokenCount": "9",
          "cachedContentTokenCount": "1"
        }
      }),
      expected_prompt_tokens: 6,
      expected_completion_tokens: 3,
      expected_total_tokens: 9,
      expected_cached_tokens: Some(1),
      expected_call_id: "doc_read_1",
      expected_finish_reason: Some("length"),
      expected_tool_result_output: Some(json!({ "ok": true })),
    },
  ];

  for case in cases {
    let core = (case.decode)(&case.input).unwrap_or_else(|error| panic!("case `{}` failed: {error}", case.name));

    assert_eq!(
      core.usage.prompt_tokens, case.expected_prompt_tokens,
      "{} prompt_tokens",
      case.name
    );
    assert_eq!(
      core.usage.completion_tokens, case.expected_completion_tokens,
      "{} completion_tokens",
      case.name
    );
    assert_eq!(
      core.usage.total_tokens, case.expected_total_tokens,
      "{} total_tokens",
      case.name
    );
    assert_eq!(
      core.usage.cached_tokens, case.expected_cached_tokens,
      "{} cached_tokens",
      case.name
    );

    assert!(
      core.message.content.iter().any(|content| matches!(
        content,
        crate::core::CoreContent::ToolCall { call_id, .. } if call_id == case.expected_call_id
      )),
      "{} call_id fallback",
      case.name
    );

    if let Some(finish_reason) = case.expected_finish_reason {
      assert_eq!(core.finish_reason, finish_reason, "{} finish_reason", case.name);
    }

    if let Some(expected_output) = case.expected_tool_result_output {
      assert!(
        core.message.content.iter().any(|content| matches!(
          content,
          crate::core::CoreContent::ToolResult { call_id, output, .. }
            if call_id == case.expected_call_id && output == &expected_output
        )),
        "{} tool_result output",
        case.name
      );
    }
  }
}

#[test]
fn encode_should_preserve_tool_call_reasoning_and_usage_across_providers() {
  struct Case {
    encode: fn(&CoreResponse) -> Value,
    verify: fn(&Value),
  }

  fn verify_chat(payload: &Value) {
    assert_eq!(payload["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(payload["usage"]["prompt_tokens_details"]["cached_tokens"], 12);
    assert_eq!(
      payload["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
      "doc_read"
    );
  }

  fn verify_responses(payload: &Value) {
    assert_eq!(payload["status"], "requires_action");
    assert_eq!(payload["usage"]["input_tokens_details"]["cached_tokens"], 12);
    assert_eq!(payload["output"][0]["type"], "function_call");
  }

  fn verify_anthropic(payload: &Value) {
    assert_eq!(payload["type"], "message");
    assert_eq!(payload["usage"]["cache_read_input_tokens"], 12);
    assert_eq!(payload["content"][0]["type"], "thinking");
  }

  fn verify_gemini(payload: &Value) {
    assert_eq!(payload["candidates"][0]["finishReason"], "FINISH_REASON_STOP");
    assert_eq!(payload["usageMetadata"]["cachedContentTokenCount"], 12);
    assert_eq!(payload["candidates"][0]["content"]["parts"][0]["thought"], true);
  }

  let cases = [
    Case {
      encode: openai::chat::response::encode,
      verify: verify_chat,
    },
    Case {
      encode: openai::responses::response::encode,
      verify: verify_responses,
    },
    Case {
      encode: anthropic::response::encode,
      verify: verify_anthropic,
    },
    Case {
      encode: gemini::response::encode,
      verify: verify_gemini,
    },
  ];

  let response = sample_response_with_reasoning_tool_call();

  for case in cases {
    let payload = (case.encode)(&response);
    (case.verify)(&payload);
  }
}

#[test]
fn chat_reasoning_uses_one_source_in_streams_and_responses() {
  use crate::core::{CoreContent, StreamEvent};
  for (message, expected) in [
    (
      json!({"reasoning_details":[{"text":"detail"},{"summary":" summary"}],"reasoning_content":"duplicate","reasoning":"duplicate"}),
      "detail summary",
    ),
    (
      json!({"reasoning_details":[{"text":"","summary":"summary"}],"reasoning_content":"duplicate"}),
      "summary",
    ),
    (
      json!({"reasoning_details":[{"data":"opaque"}],"reasoning_content":"content","reasoning":"duplicate"}),
      "content",
    ),
    (
      json!({"reasoning_details":[],"reasoning_content":"","reasoning":"fallback"}),
      "fallback",
    ),
    (json!({"reasoning":"reason"}), "reason"),
    (json!({"reasoning_details":[{"text":""}],"reasoning_content":""}), ""),
  ] {
    let body = json!({"id":"reasoning","model":"model","choices":[{"message":message,"finish_reason":"stop"}]});
    let response = openai::chat::response::decode(&body).unwrap();
    let reasoning: Vec<_> = response
      .message
      .content
      .iter()
      .filter_map(|content| match content {
        CoreContent::Reasoning { text, .. } => Some(text.as_str()),
        _ => None,
      })
      .collect();
    let stream = format!(
      "data: {}\n\ndata: [DONE]\n\n",
      json!({"choices":[{"delta":message,"finish_reason":"stop"}]})
    );
    let events = crate::stream::parse_openai_chat_stream(&stream).unwrap();
    let deltas: Vec<_> = events
      .iter()
      .filter_map(|event| match event {
        StreamEvent::ReasoningDelta { text } => Some(text.as_str()),
        _ => None,
      })
      .collect();
    let expected: Vec<_> = if expected.is_empty() { vec![] } else { vec![expected] };
    assert_eq!(reasoning, expected, "message={message}");
    assert_eq!(deltas, expected, "message={message}");
  }
}

#[test]
fn reasoning_gating_matrix_across_protocols() {
  use crate::{
    backend::BackendRequestLayer,
    core::{CoreContent, CoreMessage, CoreRequest, CoreRole, ReasoningConfig},
  };

  fn request(model: &str, reasoning: Option<Value>, include: Option<Vec<String>>) -> CoreRequest {
    CoreRequest {
      model: model.to_string(),
      messages: vec![CoreMessage {
        role: CoreRole::User,
        content: vec![CoreContent::Text {
          text: "Reply with OK.".to_string(),
        }],
      }],
      stream: false,
      max_tokens: Some(64),
      temperature: None,
      tools: Vec::new(),
      tool_choice: None,
      include,
      reasoning,
      response_schema: None,
      prompt_cache: None,
      parallel_tool_calls: None,
    }
  }

  let explicit_medium = Some(ReasoningConfig::explicit_effort("medium").to_value());
  let explicit_xhigh = Some(ReasoningConfig::explicit_effort("xhigh").to_value());
  let explicit_budget = Some(ReasoningConfig::explicit_budget(8000).to_value());
  let default_only_minimal = Some(ReasoningConfig::default_only_effort("minimal").to_value());
  let default_only_low = Some(ReasoningConfig::default_only_effort("low").to_value());

  // 1. Gemini API & Vertex Gemini: 2 intents x 4 model classes
  for layer in [BackendRequestLayer::GeminiApi, BackendRequestLayer::GeminiVertex] {
    for (label, model, reasoning, include, expected_thinking) in [
      // Always-on + Explicit
      (
        "always_on_neon_explicit_xhigh",
        "gemini-4-neon",
        explicit_xhigh.clone(),
        Some(vec!["reasoning".to_string()]),
        Some(json!({ "includeThoughts": true, "thinkingLevel": "xhigh" })),
      ),
      (
        "always_on_carbon_explicit_xhigh_clamps_to_high",
        "gemini-4-carbon",
        explicit_xhigh.clone(),
        None,
        Some(json!({ "thinkingLevel": "high" })),
      ),
      (
        "always_on_hydrogen_explicit_medium",
        "gemini-4-hydrogen",
        explicit_medium.clone(),
        Some(vec!["reasoning".to_string()]),
        Some(json!({ "includeThoughts": true, "thinkingLevel": "medium" })),
      ),
      (
        "always_on_retired_2_5_explicit_budget",
        "gemini-2.5-flash",
        explicit_medium.clone(),
        None,
        Some(json!({ "thinkingBudget": 4096 })),
      ),
      // Always-on + DefaultOnly
      (
        "always_on_neon_default_only_minimal_clamps_to_low",
        "gemini-4-neon",
        default_only_minimal.clone(),
        None,
        Some(json!({ "thinkingLevel": "low" })),
      ),
      (
        "always_on_hydrogen_default_only_minimal_clamps_to_low",
        "gemini-4-hydrogen",
        default_only_minimal.clone(),
        None,
        Some(json!({ "thinkingLevel": "low" })),
      ),
      (
        "always_on_default_only_minimal_kept_on_3_6_flash",
        "gemini-3.6-flash",
        default_only_minimal.clone(),
        None,
        Some(json!({ "thinkingLevel": "minimal" })),
      ),
      (
        "always_on_default_only_minimal_kept_on_nano_banana_2_1",
        "gemini-nano-banana-2.1",
        default_only_minimal.clone(),
        None,
        Some(json!({ "thinkingLevel": "minimal" })),
      ),
      (
        "always_on_retired_2_5_pro_default_only_low",
        "gemini-2.5-pro",
        default_only_low.clone(),
        None,
        Some(json!({ "thinkingBudget": 1024 })),
      ),
      // Opt-in + Explicit / DefaultOnly
      (
        "opt_in_2_5_flash_lite_explicit",
        "gemini-2.5-flash-lite",
        explicit_medium.clone(),
        None,
        Some(json!({ "thinkingBudget": 4096 })),
      ),
      (
        "opt_in_2_5_flash_lite_default_only",
        "gemini-2.5-flash-lite",
        default_only_low.clone(),
        None,
        None,
      ),
      // Non-reasoning + Explicit (even with include) / DefaultOnly
      (
        "non_reasoning_explicit_suppressed",
        "gemini-2.0-flash",
        explicit_medium.clone(),
        Some(vec!["reasoning".to_string()]),
        None,
      ),
      (
        "non_reasoning_default_only_suppressed",
        "gemini-2.0-flash",
        default_only_minimal.clone(),
        None,
        None,
      ),
      (
        "non_reasoning_image_model_suppressed",
        "gemini-2.5-flash-image",
        explicit_medium.clone(),
        None,
        None,
      ),
      (
        "non_reasoning_3_pro_image_suppressed",
        "gemini-3-pro-image",
        default_only_minimal.clone(),
        None,
        None,
      ),
      // Unknown custom model + Explicit (passthrough) / DefaultOnly
      // (suppressed)
      (
        "unknown_custom_explicit_passthrough",
        "custom-gemini-preview",
        explicit_medium.clone(),
        None,
        Some(json!({ "thinkingBudget": 4096 })),
      ),
      (
        "unknown_custom_default_only_suppressed",
        "custom-gemini-preview",
        default_only_minimal.clone(),
        None,
        None,
      ),
    ] {
      let req = request(model, reasoning, include);
      let payload = gemini::request::encode(&req, false, layer, "https://generativelanguage.googleapis.com/v1beta");
      let actual = payload
        .get("generationConfig")
        .and_then(|config| config.get("thinkingConfig"))
        .cloned();
      assert_eq!(actual, expected_thinking, "gemini {layer:?} {label} ({model})");
    }
  }

  // 2. Anthropic (also shared by Vertex Anthropic & OpenRouter Anthropic): 2
  //    intents x 4 model classes
  for (label, model, reasoning, expected_thinking, expected_output_config) in [
    // Always-on (Claude 5.x default-on adaptive thinking) + Explicit /
    // DefaultOnly
    (
      "always_on_fable_5_2_explicit",
      "claude-fable-5-2",
      explicit_xhigh.clone(),
      Some(json!({ "type": "adaptive" })),
      Some(json!({ "effort": "xhigh" })),
    ),
    (
      "always_on_fable_5_2_default_only_clamps_minimal_to_low",
      "claude-fable-5-2",
      default_only_minimal.clone(),
      Some(json!({ "type": "adaptive" })),
      Some(json!({ "effort": "low" })),
    ),
    (
      "always_on_opus_5_5_default_only",
      "claude-opus-5-5",
      default_only_minimal.clone(),
      Some(json!({ "type": "adaptive" })),
      Some(json!({ "effort": "low" })),
    ),
    (
      "always_on_sonnet_5_5_explicit",
      "claude-sonnet-5-5",
      explicit_medium.clone(),
      Some(json!({ "type": "adaptive" })),
      Some(json!({ "effort": "medium" })),
    ),
    (
      "always_on_sonnet_5_5_default_only",
      "claude-sonnet-5-5",
      default_only_minimal.clone(),
      Some(json!({ "type": "adaptive" })),
      Some(json!({ "effort": "low" })),
    ),
    (
      "always_on_fable_5_1_adaptive_explicit",
      "claude-fable-5-1",
      explicit_medium.clone(),
      Some(json!({ "type": "adaptive" })),
      Some(json!({ "effort": "medium" })),
    ),
    // Opt-in (Claude 4.x / 3.7 thinking off by default) + Explicit
    (
      "opt_in_opus_4_8_adaptive_explicit",
      "claude-opus-4-8",
      explicit_medium.clone(),
      Some(json!({ "type": "adaptive" })),
      Some(json!({ "effort": "medium" })),
    ),
    (
      "opt_in_sonnet_4_6_adaptive_explicit",
      "claude-sonnet-4-6",
      explicit_xhigh.clone(),
      Some(json!({ "type": "adaptive" })),
      Some(json!({ "effort": "high" })),
    ),
    (
      "opt_in_haiku_4_5_enabled_explicit",
      "claude-haiku-4-5-20251001",
      explicit_budget.clone(),
      Some(json!({ "type": "enabled", "budget_tokens": 8000 })),
      None,
    ),
    (
      "opt_in_retired_sonnet_4_5_vertex_explicit",
      "claude-sonnet-4-5@20250929",
      explicit_budget.clone(),
      Some(json!({ "type": "enabled", "budget_tokens": 8000 })),
      None,
    ),
    (
      "opt_in_legacy_3_7_explicit",
      "claude-3-7-sonnet-20250219",
      explicit_medium.clone(),
      Some(json!({ "type": "enabled", "budget_tokens": 6000 })),
      None,
    ),
    // Opt-in + DefaultOnly (must NOT turn Claude 4.x / 3.7 thinking on!)
    (
      "opt_in_opus_4_8_default_only_suppressed",
      "claude-opus-4-8",
      default_only_minimal.clone(),
      None,
      None,
    ),
    (
      "opt_in_sonnet_4_6_default_only_suppressed",
      "claude-sonnet-4-6",
      default_only_minimal.clone(),
      None,
      None,
    ),
    (
      "opt_in_retired_sonnet_4_5_vertex_default_only_suppressed",
      "claude-sonnet-4-5@20250929",
      default_only_low.clone(),
      None,
      None,
    ),
    (
      "opt_in_legacy_3_7_default_only_suppressed",
      "claude-3-7-sonnet-20250219",
      default_only_low.clone(),
      None,
      None,
    ),
    // Non-reasoning + Explicit / DefaultOnly
    (
      "non_reasoning_haiku_3_5_explicit_suppressed",
      "claude-3-5-haiku-20241022",
      explicit_medium.clone(),
      None,
      None,
    ),
    (
      "non_reasoning_haiku_3_5_default_only_suppressed",
      "claude-3-5-haiku",
      default_only_minimal.clone(),
      None,
      None,
    ),
    // Unknown custom model + Explicit (passthrough) / DefaultOnly (suppressed)
    (
      "unknown_custom_explicit_passthrough",
      "my-custom-anthropic-model",
      explicit_medium.clone(),
      Some(json!({ "type": "enabled", "budget_tokens": 6000 })),
      None,
    ),
    (
      "unknown_custom_default_only_suppressed",
      "my-custom-anthropic-model",
      default_only_minimal.clone(),
      None,
      None,
    ),
  ] {
    let req = request(model, reasoning, None);
    let payload = anthropic::request::encode(&req, false);
    assert_eq!(
      payload.get("thinking").cloned(),
      expected_thinking,
      "anthropic thinking {label} ({model})"
    );
    assert_eq!(
      payload.get("output_config").cloned(),
      expected_output_config,
      "anthropic output_config {label} ({model})"
    );
  }

  // 3. OpenAI Responses & Chat Completions: 2 intents x 4 model classes
  for (label, model, reasoning, include, expected_responses_reasoning, expected_chat_effort, expected_include) in [
    // Always-on + Explicit
    (
      "always_on_gpt_6_2_astra_explicit",
      "gpt-6.2-astra",
      explicit_medium.clone(),
      Some(vec!["reasoning".to_string()]),
      Some(json!({ "effort": "medium" })),
      Some(json!("medium")),
      Some(json!(["reasoning.encrypted_content"])),
    ),
    // Always-on + DefaultOnly (minimal kept for gpt-5, normalized to low for
    // o-series / gpt-6 / gpt-6.2)
    (
      "always_on_gpt5_default_only_minimal",
      "gpt-5",
      default_only_minimal.clone(),
      None,
      Some(json!({ "effort": "minimal" })),
      Some(json!("minimal")),
      None,
    ),
    (
      "always_on_o3_default_only_minimal_clamped",
      "o3",
      default_only_minimal.clone(),
      None,
      Some(json!({ "effort": "low" })),
      Some(json!("low")),
      None,
    ),
    (
      "always_on_retired_o1_default_only_minimal_clamped",
      "o1",
      default_only_minimal.clone(),
      None,
      Some(json!({ "effort": "low" })),
      Some(json!("low")),
      None,
    ),
    (
      "always_on_gpt6_2_sol_default_only_minimal_clamped",
      "openai/gpt-6.2-sol",
      default_only_minimal.clone(),
      None,
      Some(json!({ "effort": "low" })),
      Some(json!("low")),
      None,
    ),
    (
      "always_on_gpt6_default_only_minimal_clamped",
      "openai/gpt-6-luna",
      default_only_minimal.clone(),
      None,
      Some(json!({ "effort": "low" })),
      Some(json!("low")),
      None,
    ),
    // Opt-in + Explicit / DefaultOnly
    (
      "opt_in_gpt52_explicit",
      "gpt-5.2",
      explicit_medium.clone(),
      None,
      Some(json!({ "effort": "medium" })),
      Some(json!("medium")),
      None,
    ),
    (
      "opt_in_gpt52_default_only",
      "gpt-5.2",
      default_only_minimal.clone(),
      None,
      None,
      None,
      None,
    ),
    (
      "opt_in_openrouter_claude_4_6_default_only",
      "anthropic/claude-sonnet-4.6",
      default_only_low.clone(),
      None,
      None,
      None,
      None,
    ),
    (
      "opt_in_deepseek_explicit",
      "deepseek-v4-pro",
      explicit_medium.clone(),
      None,
      Some(json!({ "effort": "medium" })),
      Some(json!("medium")),
      None,
    ),
    (
      "opt_in_deepseek_default_only",
      "deepseek-v4-pro",
      default_only_low.clone(),
      None,
      None,
      None,
      None,
    ),
    // Non-reasoning + Explicit (including reasoning include suppression) /
    // DefaultOnly
    (
      "non_reasoning_gpt4o_explicit",
      "gpt-4o",
      explicit_medium.clone(),
      Some(vec!["reasoning".to_string()]),
      None,
      None,
      None,
    ),
    (
      "non_reasoning_gpt41_default_only",
      "gpt-4.1",
      default_only_minimal.clone(),
      None,
      None,
      None,
      None,
    ),
    // Unknown custom model + Explicit (passthrough) / DefaultOnly (suppressed)
    (
      "unknown_custom_explicit_passthrough",
      "vllm/my-custom-reasoner",
      explicit_medium.clone(),
      Some(vec!["reasoning".to_string()]),
      Some(json!({ "effort": "medium" })),
      Some(json!("medium")),
      Some(json!(["reasoning.encrypted_content"])),
    ),
    (
      "unknown_custom_default_only_suppressed",
      "vllm/my-custom-model",
      default_only_minimal.clone(),
      None,
      None,
      None,
      None,
    ),
  ] {
    let req = request(model, reasoning, include);

    let responses_payload = openai::responses::request::encode(&req, false).unwrap();
    assert_eq!(
      responses_payload.get("reasoning").cloned(),
      expected_responses_reasoning,
      "responses reasoning {label} ({model})"
    );
    if let Some(reasoning_obj) = responses_payload.get("reasoning").and_then(Value::as_object) {
      assert!(
        !reasoning_obj.contains_key("policy"),
        "internal policy field must never leak into Responses payload ({label})"
      );
    }
    assert_eq!(
      responses_payload.get("include").cloned(),
      expected_include,
      "responses include {label} ({model})"
    );

    let chat_payload = openai::chat::request::encode(&req, false).unwrap();
    assert_eq!(
      chat_payload.get("reasoning_effort").cloned(),
      expected_chat_effort,
      "chat reasoning_effort {label} ({model})"
    );
    assert!(
      chat_payload.get("reasoning").is_none(),
      "chat payload should not emit raw reasoning object when effort is used ({label})"
    );
  }

  // 4. Gemini direct encode suppresses DefaultOnly on custom third-party
  //    endpoints while preserving Explicit.
  let custom_gemini_url = "https://proxy.example/v1beta";
  let gemini_default_only = gemini::request::encode(
    &request("gemini-4-hydrogen", default_only_minimal.clone(), None),
    false,
    BackendRequestLayer::GeminiApi,
    custom_gemini_url,
  );
  assert!(
    gemini_default_only
      .get("generationConfig")
      .and_then(|cfg| cfg.get("thinkingConfig"))
      .is_none(),
    "custom Gemini endpoint must suppress DefaultOnly thinkingConfig"
  );
  let gemini_explicit = gemini::request::encode(
    &request("gemini-4-hydrogen", explicit_medium.clone(), None),
    false,
    BackendRequestLayer::GeminiApi,
    custom_gemini_url,
  );
  assert_eq!(
    gemini_explicit
      .get("generationConfig")
      .and_then(|cfg| cfg.get("thinkingConfig")),
    Some(&json!({ "thinkingLevel": "medium" })),
    "custom Gemini endpoint must preserve Explicit thinkingConfig"
  );
}

#[test]
fn usage_cache_write_and_reasoning_round_trip_across_protocols() {
  let mut response = sample_response_with_reasoning_tool_call();
  response.usage.cached_tokens = Some(30);
  response.usage.cache_write_tokens = Some(10);
  response.usage.reasoning_tokens = Some(5);

  let chat = openai::chat::response::decode(&openai::chat::response::encode(&response)).unwrap();
  assert_eq!(chat.usage.cached_tokens, Some(30));
  assert_eq!(chat.usage.cache_write_tokens, Some(10));
  assert_eq!(chat.usage.reasoning_tokens, Some(5));

  let responses = openai::responses::response::decode(&openai::responses::response::encode(&response)).unwrap();
  assert_eq!(responses.usage.cached_tokens, Some(30));
  assert_eq!(responses.usage.reasoning_tokens, Some(5));

  let anthropic_payload = anthropic::response::encode(&response);
  assert_eq!(anthropic_payload["usage"]["input_tokens"], 60);
  assert_eq!(anthropic_payload["usage"]["cache_read_input_tokens"], 30);
  assert_eq!(anthropic_payload["usage"]["cache_creation_input_tokens"], 10);
  let anthropic = anthropic::response::decode(&anthropic_payload).unwrap();
  assert_eq!(anthropic.usage.prompt_tokens, 100);
  assert_eq!(anthropic.usage.cached_tokens, Some(30));
  assert_eq!(anthropic.usage.cache_write_tokens, Some(10));

  let gemini_payload = gemini::response::encode(&response);
  assert_eq!(gemini_payload["usageMetadata"]["thoughtsTokenCount"], 5);
  let gemini = gemini::response::decode(&gemini_payload).unwrap();
  assert_eq!(gemini.usage.cached_tokens, Some(30));
  assert_eq!(gemini.usage.reasoning_tokens, Some(5));
}

#[test]
fn encode_prompt_cache_hints_across_protocols() {
  use crate::{
    backend::BackendRequestLayer,
    core::{CoreContent, CoreMessage, CorePromptCache, CoreRequest, CoreRole, CoreToolDefinition, ReasoningOrigin},
  };

  fn request(prompt_cache: Option<CorePromptCache>) -> CoreRequest {
    CoreRequest {
      model: "claude-sonnet-4-5".to_string(),
      messages: vec![
        CoreMessage {
          role: CoreRole::System,
          content: vec![CoreContent::Text {
            text: "Be brief.".to_string(),
          }],
        },
        CoreMessage {
          role: CoreRole::User,
          content: vec![
            CoreContent::Text {
              text: "Describe the doc.".to_string(),
            },
            CoreContent::Text {
              text: "It is short.".to_string(),
            },
          ],
        },
        CoreMessage {
          role: CoreRole::Assistant,
          content: vec![
            CoreContent::Text {
              text: "A note.".to_string(),
            },
            CoreContent::Reasoning {
              text: "looked at it".to_string(),
              signature: Some("sig_1".to_string()),
              id: None,
              redacted: false,
              origin: Some(ReasoningOrigin::Anthropic),
            },
          ],
        },
        CoreMessage {
          role: CoreRole::User,
          content: vec![CoreContent::Text {
            text: "Again.".to_string(),
          }],
        },
      ],
      stream: false,
      max_tokens: Some(64),
      temperature: None,
      tools: vec![CoreToolDefinition {
        name: "doc_read".to_string(),
        description: Some("Read a doc".to_string()),
        parameters: json!({ "type": "object", "properties": {} }),
      }],
      tool_choice: None,
      include: None,
      reasoning: None,
      response_schema: None,
      prompt_cache,
      parallel_tool_calls: None,
    }
  }

  let cache = CorePromptCache {
    key: Some("session-1".to_string()),
    breakpoints: vec![1, 2, 3, 99],
  };
  let req = request(Some(cache.clone()));

  let chat = openai::chat::request::encode(&req, false).unwrap();
  assert_eq!(chat["prompt_cache_key"], "session-1");
  let responses = openai::responses::request::encode(&req, false).unwrap();
  assert_eq!(responses["prompt_cache_key"], "session-1");
  assert!(find_objects(&chat, &|value| value.get("cache_control").is_some()).is_empty());
  assert!(find_objects(&responses, &|value| value.get("cache_control").is_some()).is_empty());

  let anthropic = anthropic::request::encode(&req, false);
  let ephemeral = json!({ "type": "ephemeral" });
  assert_eq!(anthropic["tools"][0]["cache_control"], ephemeral);
  assert_eq!(anthropic["system"][0]["cache_control"], ephemeral);
  // Four breakpoints at most: tools, system and the two latest messages; the
  // out of range index is ignored and thinking blocks are never marked.
  assert!(anthropic["messages"][0]["content"][1].get("cache_control").is_none());
  assert_eq!(anthropic["messages"][1]["content"][0]["cache_control"], ephemeral);
  assert_eq!(anthropic["messages"][1]["content"][1]["type"], "thinking");
  assert!(anthropic["messages"][1]["content"][1].get("cache_control").is_none());
  assert_eq!(anthropic["messages"][2]["content"][0]["cache_control"], ephemeral);
  assert_eq!(
    find_objects(&anthropic, &|value| value.get("cache_control").is_some()).len(),
    4
  );
  assert!(anthropic.get("prompt_cache_key").is_none());

  // A key alone keeps Anthropic marking the prefix and drops empty keys.
  let key_only = request(Some(CorePromptCache {
    key: Some(String::new()),
    breakpoints: Vec::new(),
  }));
  assert!(
    openai::chat::request::encode(&key_only, false)
      .unwrap()
      .get("prompt_cache_key")
      .is_none()
  );
  assert_eq!(
    find_objects(&anthropic::request::encode(&key_only, false), &|value| value
      .get("cache_control")
      .is_some())
    .len(),
    2
  );

  let gemini = gemini::request::encode(
    &req,
    false,
    BackendRequestLayer::GeminiApi,
    "https://generativelanguage.googleapis.com/v1beta",
  );
  let gemini_text = gemini.to_string();
  assert!(!gemini_text.contains("cache_control") && !gemini_text.contains("prompt_cache_key"));

  let uncached = request(None);
  let anthropic = anthropic::request::encode(&uncached, false);
  assert!(find_objects(&anthropic, &|value| value.get("cache_control").is_some()).is_empty());
  assert!(
    openai::chat::request::encode(&uncached, false)
      .unwrap()
      .get("prompt_cache_key")
      .is_none()
  );
  assert!(
    openai::responses::request::encode(&uncached, false)
      .unwrap()
      .get("prompt_cache_key")
      .is_none()
  );

  let round_trip: CoreRequest =
    serde_json::from_value(serde_json::to_value(request(Some(cache.clone()))).unwrap()).unwrap();
  assert_eq!(round_trip.prompt_cache, Some(cache));
  let legacy: CoreRequest = serde_json::from_value(json!({ "model": "m", "messages": [] })).unwrap();
  assert_eq!(legacy.prompt_cache, None);
  assert!(serde_json::to_value(&legacy).unwrap().get("prompt_cache").is_none());
}

fn collect_objects<'a>(value: &'a Value, predicate: &dyn Fn(&Value) -> bool, found: &mut Vec<&'a Value>) {
  if predicate(value) {
    found.push(value);
  }
  match value {
    Value::Array(items) => items.iter().for_each(|item| collect_objects(item, predicate, found)),
    Value::Object(object) => object.values().for_each(|item| collect_objects(item, predicate, found)),
    _ => {}
  }
}

fn find_objects<'a>(value: &'a Value, predicate: &dyn Fn(&Value) -> bool) -> Vec<&'a Value> {
  let mut found = Vec::new();
  collect_objects(value, predicate, &mut found);
  found
}

#[test]
fn encode_inline_base64_images_and_prompt_cache_across_protocols() {
  use crate::{
    backend::BackendRequestLayer,
    core::{CoreContent, CoreMessage, CorePromptCache, CoreRequest, CoreRole, CoreToolDefinition, ReasoningOrigin},
  };

  const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
  let data_uri = format!("data:image/png;base64,{PNG}");

  fn request(image: Value, prompt_cache: Option<CorePromptCache>) -> CoreRequest {
    CoreRequest {
      model: "claude-sonnet-4-5".to_string(),
      messages: vec![
        CoreMessage {
          role: CoreRole::System,
          content: vec![CoreContent::Text {
            text: "Be brief.".to_string(),
          }],
        },
        CoreMessage {
          role: CoreRole::User,
          content: vec![
            CoreContent::Text {
              text: "Describe the image.".to_string(),
            },
            CoreContent::Image { source: image },
          ],
        },
        CoreMessage {
          role: CoreRole::Assistant,
          content: vec![
            CoreContent::Text {
              text: "A dot.".to_string(),
            },
            CoreContent::Reasoning {
              text: "looked at it".to_string(),
              signature: Some("sig_1".to_string()),
              id: None,
              redacted: false,
              origin: Some(ReasoningOrigin::Anthropic),
            },
          ],
        },
        CoreMessage {
          role: CoreRole::User,
          content: vec![CoreContent::Text {
            text: "Again.".to_string(),
          }],
        },
      ],
      stream: false,
      max_tokens: Some(64),
      temperature: None,
      tools: vec![CoreToolDefinition {
        name: "doc_read".to_string(),
        description: Some("Read a doc".to_string()),
        parameters: json!({ "type": "object", "properties": {} }),
      }],
      tool_choice: None,
      include: None,
      reasoning: None,
      response_schema: None,
      prompt_cache,
      parallel_tool_calls: None,
    }
  }

  let sources = [
    json!({ "data": PNG, "media_type": "image/png" }),
    json!({ "data": PNG, "mime_type": "image/png" }),
    json!({ "data": data_uri }),
    json!({ "url": data_uri }),
    json!(data_uri),
  ];
  let cache = CorePromptCache {
    key: Some("session-1".to_string()),
    breakpoints: vec![1, 2, 3, 99],
  };

  for source in sources {
    let label = source.to_string();
    let req = request(source, Some(cache.clone()));
    req.validate().unwrap();

    let chat = openai::chat::request::encode(&req, false).unwrap();
    let chat_images = find_objects(&chat, &|value| value.get("type") == Some(&json!("image_url")));
    assert_eq!(chat_images.len(), 1, "chat image {label}");
    assert_eq!(
      chat_images[0]["image_url"]["url"],
      json!(data_uri),
      "chat image {label}"
    );
    assert_eq!(chat["prompt_cache_key"], "session-1", "chat cache key {label}");

    let responses = openai::responses::request::encode(&req, false).unwrap();
    let responses_images = find_objects(&responses, &|value| value.get("type") == Some(&json!("input_image")));
    assert_eq!(responses_images.len(), 1, "responses image {label}");
    assert_eq!(
      responses_images[0]["image_url"],
      json!(data_uri),
      "responses image {label}"
    );
    assert_eq!(
      responses["prompt_cache_key"], "session-1",
      "responses cache key {label}"
    );

    let anthropic = anthropic::request::encode(&req, false);
    assert_eq!(
      anthropic["messages"][0]["content"][1]["source"],
      json!({ "type": "base64", "media_type": "image/png", "data": PNG }),
      "anthropic image {label}"
    );
    let ephemeral = json!({ "type": "ephemeral" });
    assert_eq!(
      anthropic["tools"][0]["cache_control"], ephemeral,
      "anthropic tools {label}"
    );
    assert_eq!(
      anthropic["system"][0]["cache_control"], ephemeral,
      "anthropic system {label}"
    );
    // Four breakpoints at most: tools, system and the two latest messages.
    assert!(anthropic["messages"][0]["content"][1].get("cache_control").is_none());
    assert_eq!(anthropic["messages"][1]["content"][0]["cache_control"], ephemeral);
    assert_eq!(anthropic["messages"][1]["content"][1]["type"], "thinking");
    assert!(anthropic["messages"][1]["content"][1].get("cache_control").is_none());
    assert_eq!(anthropic["messages"][2]["content"][0]["cache_control"], ephemeral);
    assert_eq!(
      find_objects(&anthropic, &|value| value.get("cache_control").is_some()).len(),
      4
    );
    assert!(anthropic.get("prompt_cache_key").is_none());

    let gemini = gemini::request::encode(
      &req,
      false,
      BackendRequestLayer::GeminiApi,
      "https://generativelanguage.googleapis.com/v1beta",
    );
    let gemini_images = find_objects(&gemini, &|value| value.get("inlineData").is_some());
    assert_eq!(gemini_images.len(), 1, "gemini image {label}");
    assert_eq!(
      gemini_images[0]["inlineData"],
      json!({ "mimeType": "image/png", "data": PNG }),
      "gemini image {label}"
    );
    let gemini_text = gemini.to_string();
    assert!(!gemini_text.contains("cache_control") && !gemini_text.contains("prompt_cache_key"));
  }

  let uncached = request(json!({ "data": PNG, "media_type": "image/png" }), None);
  let anthropic = anthropic::request::encode(&uncached, false);
  assert!(find_objects(&anthropic, &|value| value.get("cache_control").is_some()).is_empty());
  assert!(
    openai::chat::request::encode(&uncached, false)
      .unwrap()
      .get("prompt_cache_key")
      .is_none()
  );
  assert!(
    openai::responses::request::encode(&uncached, false)
      .unwrap()
      .get("prompt_cache_key")
      .is_none()
  );

  let round_trip: CoreRequest =
    serde_json::from_value(serde_json::to_value(request(json!(data_uri), Some(cache.clone()))).unwrap()).unwrap();
  assert_eq!(round_trip.prompt_cache, Some(cache));
  let legacy: CoreRequest = serde_json::from_value(json!({ "model": "m", "messages": [] })).unwrap();
  assert_eq!(legacy.prompt_cache, None);
}

#[test]
fn responses_request_keeps_reasoning_calls_and_text_in_content_order() {
  use crate::core::{CoreContent, CoreMessage, CoreRole, ReasoningOrigin};

  let reasoning = |text: &str, id: &str, signature: &str| CoreContent::Reasoning {
    text: text.to_string(),
    signature: Some(signature.to_string()),
    id: Some(id.to_string()),
    redacted: false,
    origin: Some(ReasoningOrigin::OpenaiResponses),
  };
  let call = |call_id: &str| CoreContent::ToolCall {
    call_id: call_id.to_string(),
    name: "read".to_string(),
    arguments: json!({ "path": call_id }),
    thought: None,
  };
  let mut request = crate::test_support::sample_request();
  request.messages = vec![CoreMessage {
    role: CoreRole::Assistant,
    content: vec![
      CoreContent::Text {
        text: "Looking.".to_string(),
      },
      reasoning("plan a", "rs_1", "enc_1"),
      call("call_1"),
      reasoning("plan b", "rs_2", "enc_2"),
      call("call_2"),
      CoreContent::Text {
        text: "Both read.".to_string(),
      },
    ],
  }];

  let payload = openai::responses::request::encode(&request, false).unwrap();
  assert_eq!(
    payload["input"],
    json!([
      { "role": "assistant", "content": "Looking." },
      { "type": "reasoning", "id": "rs_1", "summary": [{ "type": "summary_text", "text": "plan a" }], "encrypted_content": "enc_1" },
      { "type": "function_call", "call_id": "call_1", "name": "read", "arguments": "{\"path\":\"call_1\"}" },
      { "type": "reasoning", "id": "rs_2", "summary": [{ "type": "summary_text", "text": "plan b" }], "encrypted_content": "enc_2" },
      { "type": "function_call", "call_id": "call_2", "name": "read", "arguments": "{\"path\":\"call_2\"}" },
      { "role": "assistant", "content": "Both read." }
    ])
  );
}

#[test]
fn decoders_reject_tool_batches_that_could_not_run() {
  type Decode = fn(&Value) -> Result<CoreResponse, ProtocolError>;
  type Body = fn(&[(&str, Value)]) -> Value;
  let decoders: [(&str, Decode, Body, Value); 4] = [
    (
      "openai_chat",
      openai::chat::response::decode,
      |calls| {
        let calls: Vec<_> = calls
          .iter()
          .map(|(id, arguments)| json!({"id":id,"type":"function","function":{"name":"read","arguments":arguments}}))
          .collect();
        json!({"id":"c","model":"m","choices":[{"message":{"role":"assistant","tool_calls":calls},"finish_reason":"tool_calls"}]})
      },
      json!("{}"),
    ),
    (
      "openai_responses",
      openai::responses::response::decode,
      |calls| {
        let output: Vec<_> = calls
          .iter()
          .map(|(id, arguments)| json!({"type":"function_call","call_id":id,"name":"read","arguments":arguments}))
          .collect();
        json!({"id":"r","model":"m","status":"completed","output":output})
      },
      json!("{}"),
    ),
    (
      "anthropic",
      anthropic::response::decode,
      |calls| {
        let content: Vec<_> = calls
          .iter()
          .map(|(id, arguments)| json!({"type":"tool_use","id":id,"name":"read","input":arguments}))
          .collect();
        json!({"id":"a","model":"m","role":"assistant","content":content,"stop_reason":"tool_use"})
      },
      json!({}),
    ),
    (
      "gemini",
      gemini::response::decode,
      |calls| {
        let parts: Vec<_> = calls
          .iter()
          .map(|(id, arguments)| json!({"functionCall":{"id":id,"name":"read","args":arguments}}))
          .collect();
        json!({"responseId":"g","candidates":[{"content":{"role":"model","parts":parts},"finishReason":"STOP"}]})
      },
      json!({}),
    ),
  ];

  for (name, decode, body, valid) in decoders {
    let ok = decode(&body(&[("a", valid.clone()), ("b", valid.clone())]));
    assert!(ok.is_ok(), "{name}: {ok:?}");
    for (case, calls) in [
      ("repeated id", vec![("x", valid.clone()), ("x", valid.clone())]),
      ("null arguments", vec![("x", Value::Null)]),
      (
        "null after a valid call",
        vec![("a", valid.clone()), ("x", Value::Null)],
      ),
    ] {
      let result = decode(&body(&calls));
      assert!(
        matches!(result, Err(ProtocolError::InvalidResponse { .. })),
        "{name} {case}: {result:?}"
      );
    }
  }
}
