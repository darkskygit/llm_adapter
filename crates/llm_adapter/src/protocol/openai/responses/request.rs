use serde::Deserialize;
use serde_json::Value;

use super::{
  CoreContent, CoreMessage, CoreRequest, CoreRole, OpenaiDecodeRequestInput, OpenaiRequestFlavor, OpenaiTool,
  ProtocolError, decode_openai_request, encode_openai_request, messages_from_core, parse_message_content, parse_role,
  reasoning_content_from_responses_item, tool_result_content,
};

#[derive(Debug, Deserialize)]
struct ResponsesRequest {
  model: String,
  input: Value,
  stream: Option<bool>,
  max_output_tokens: Option<u32>,
  #[serde(default)]
  tools: Vec<OpenaiTool>,
  tool_choice: Option<Value>,
  include: Option<Vec<String>>,
  reasoning: Option<Value>,
  parallel_tool_calls: Option<bool>,
}

fn parse_input_item(item: Value) -> Result<CoreMessage, ProtocolError> {
  match item {
    Value::String(text) => Ok(CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text { text }],
    }),
    Value::Object(object) => {
      if matches!(object.get("type"), Some(Value::String(typ)) if typ == "function_call") {
        let call_id = match object.get("call_id") {
          Some(Value::String(call_id)) => call_id.clone(),
          _ => return Err(ProtocolError::MissingResponseField("input[].call_id")),
        };
        let name = match object.get("name") {
          Some(Value::String(name)) => name.clone(),
          _ => return Err(ProtocolError::MissingResponseField("input[].name")),
        };
        let arguments = object
          .get("arguments")
          .cloned()
          .map(super::parse_json)
          .unwrap_or(Value::Null);
        return Ok(CoreMessage {
          role: CoreRole::Assistant,
          content: vec![CoreContent::ToolCall {
            call_id,
            name,
            arguments,
            thought: None,
          }],
        });
      }

      if matches!(object.get("type"), Some(Value::String(typ)) if typ == "reasoning") {
        return Ok(CoreMessage {
          role: CoreRole::Assistant,
          content: reasoning_content_from_responses_item(&Value::Object(object))
            .into_iter()
            .collect(),
        });
      }

      if matches!(object.get("type"), Some(Value::String(typ)) if typ == "function_call_output") {
        let call_id = match object.get("call_id") {
          Some(Value::String(call_id)) => call_id.clone(),
          _ => return Err(ProtocolError::MissingResponseField("input[].call_id")),
        };
        return Ok(CoreMessage {
          role: CoreRole::Tool,
          content: vec![tool_result_content(call_id, object.get("output").cloned())],
        });
      }

      let role = match object.get("role") {
        Some(Value::String(role)) => parse_role(role, "role")?,
        _ => return Err(ProtocolError::MissingResponseField("input[].role")),
      };
      let content_field = object.get("content").cloned();
      let content = parse_message_content(
        content_field,
        object
          .get("tool_call_id")
          .and_then(Value::as_str)
          .map(ToString::to_string),
        object.get("tool_calls").cloned(),
        "input[].tool_calls[].id|call_id",
      )?;

      Ok(CoreMessage { role, content })
    }
    _ => Err(ProtocolError::InvalidRequest {
      field: "input",
      message: "unsupported input item".to_string(),
    }),
  }
}

pub fn decode(request: &Value) -> Result<CoreRequest, ProtocolError> {
  let request: ResponsesRequest = serde_json::from_value(request.clone())?;

  let mut messages = Vec::new();
  match request.input {
    Value::Array(items) => {
      for item in items {
        messages.push(parse_input_item(item)?);
      }
    }
    other => {
      messages.push(parse_input_item(other)?);
    }
  }

  let include = request.include.map(|items| {
    items
      .into_iter()
      .map(|item| {
        if item == "reasoning.encrypted_content" {
          "reasoning".to_string()
        } else {
          item
        }
      })
      .collect()
  });

  decode_openai_request(OpenaiDecodeRequestInput {
    model: request.model,
    messages,
    stream: request.stream,
    max_tokens: request.max_output_tokens,
    temperature: None,
    tools: request.tools,
    tool_choice: request.tool_choice,
    include,
    reasoning: request.reasoning,
    reasoning_effort: None,
    parallel_tool_calls: request.parallel_tool_calls,
  })
}

pub fn encode(request: &CoreRequest, stream: bool) -> Result<Value, ProtocolError> {
  Ok(encode_openai_request(
    request,
    stream,
    OpenaiRequestFlavor::Responses,
    messages_from_core(&request.messages, OpenaiRequestFlavor::Responses, &request.model)?,
  ))
}

#[cfg(test)]
mod tests {
  use serde_json::json;

  use super::*;
  use crate::core::{CoreContent, CoreRole, CoreToolChoice, CoreToolDefinition, ReasoningOrigin};

  #[test]
  fn decode_should_match_golden() {
    let input = json!({
      "model": "gpt-4.1",
      "input": [
        {
          "role": "user",
          "content": [
            { "type": "input_text", "text": "hello" },
            {
              "type": "input_image",
              "image_url": "https://example.com/a.png",
              "detail": "high"
            }
          ]
        },
        {
          "type": "function_call",
          "call_id": "call_2",
          "name": "doc_update",
          "arguments": "{\"docId\":\"123\",\"patch\":\"...\"}"
        },
        {
          "type": "function_call_output",
          "call_id": "call_2",
          "output": { "ok": true }
        }
      ],
      "max_output_tokens": 256,
      "tool_choice": { "name": "doc_update" }
    });

    let core = decode(&input).unwrap();
    let actual = serde_json::to_value(core).unwrap();

    let expected = json!({
      "model": "gpt-4.1",
      "messages": [
        {
          "role": "user",
          "content": [
            { "type": "text", "text": "hello" },
            { "type": "image", "source": { "url": "https://example.com/a.png", "detail": "high" } }
          ]
        },
        {
          "role": "assistant",
          "content": [
            {
              "type": "tool_call",
              "call_id": "call_2",
              "name": "doc_update",
              "arguments": { "docId": "123", "patch": "..." }
            }
          ]
        },
        {
          "role": "tool",
          "content": [
            {
              "type": "tool_result",
              "call_id": "call_2",
              "output": { "ok": true }
            }
          ]
        }
      ],
      "stream": false,
      "max_tokens": 256,
      "tool_choice": { "name": "doc_update" }
    });

    assert_eq!(actual, expected);
  }

  #[test]
  fn decode_should_treat_developer_instructions_as_system_messages() {
    let core = decode(&json!({
      "model": "gpt-4.1",
      "input": [
        {"role": "developer", "content": "Follow the output contract."},
        {"role": "user", "content": "Complete the task."}
      ]
    }))
    .unwrap();

    assert_eq!(core.messages[0].role, CoreRole::System);
    assert_eq!(core.messages[1].role, CoreRole::User);
  }

  #[test]
  fn encode_should_match_backend_contract() {
    let core = CoreRequest {
      model: "gpt-6-astra".to_string(),
      messages: vec![
        CoreMessage {
          role: CoreRole::User,
          content: vec![
            CoreContent::Text {
              text: "hello".to_string(),
            },
            CoreContent::Image {
              source: json!({
                "url": "https://example.com/a.png",
                "detail": "high",
                "file_name": "a.png",
                "media_type": "image/png",
                "provider_hint": { "provider": "openai" }
              }),
            },
            CoreContent::Image {
              source: json!({
                "data": "aW1hZ2U=",
                "media_type": "image/webp"
              }),
            },
          ],
        },
        CoreMessage {
          role: CoreRole::Assistant,
          content: vec![CoreContent::ToolCall {
            call_id: "call_42".to_string(),
            name: "doc_read".to_string(),
            arguments: json!({ "docId": "a1" }),
            thought: Some("need context".to_string()),
          }],
        },
        CoreMessage {
          role: CoreRole::Tool,
          content: vec![CoreContent::ToolResult {
            call_id: "call_42".to_string(),
            output: json!({ "markdown": "# a1" }),
            is_error: None,
          }],
        },
      ],
      stream: false,
      max_tokens: Some(256),
      temperature: Some(0.3),
      tools: vec![CoreToolDefinition {
        name: "doc_read".to_string(),
        description: Some("Read a doc".to_string()),
        parameters: json!({
          "type": "object",
          "properties": { "docId": { "type": "string" } }
        }),
      }],
      tool_choice: Some(CoreToolChoice::Specific {
        name: "doc_read".to_string(),
      }),
      include: Some(vec!["reasoning".to_string()]),
      reasoning: Some(json!({ "effort": "medium" })),
      response_schema: None,
      prompt_cache: None,
      parallel_tool_calls: None,
    };

    let payload = encode(&core, true).unwrap();
    assert_eq!(payload["stream"], true);
    assert_eq!(payload["max_output_tokens"], 256);
    assert_eq!(payload["input"][0]["content"][0]["type"], "input_text");
    assert_eq!(payload["input"][0]["content"][1]["type"], "input_image");
    assert_eq!(
      payload["input"][0]["content"][1]["image_url"],
      "https://example.com/a.png"
    );
    assert_eq!(payload["input"][0]["content"][1]["detail"], "high");
    assert!(payload["input"][0]["content"][1].get("file_name").is_none());
    assert!(payload["input"][0]["content"][1].get("media_type").is_none());
    assert!(payload["input"][0]["content"][1].get("provider_hint").is_none());
    assert_eq!(payload["input"][0]["content"][2]["type"], "input_image");
    assert_eq!(
      payload["input"][0]["content"][2]["image_url"],
      "data:image/webp;base64,aW1hZ2U="
    );
    assert!(payload["input"][0]["content"][2].get("data").is_none());
    assert_eq!(payload["tools"][0]["name"], "doc_read");
    assert_eq!(payload["tool_choice"]["name"], Value::String("doc_read".to_string()));
    assert_eq!(payload["reasoning"]["effort"], "medium");
    assert_eq!(payload["include"], json!(["reasoning.encrypted_content"]));
    assert_eq!(
      payload["input"][1],
      json!({
        "type": "function_call",
        "call_id": "call_42",
        "name": "doc_read",
        "arguments": "{\"docId\":\"a1\"}"
      })
    );
    assert_eq!(
      payload["input"][2],
      json!({
        "type": "function_call_output",
        "call_id": "call_42",
        "output": "{\"markdown\":\"# a1\"}"
      })
    );
  }

  #[test]
  fn decode_should_preserve_file_inputs() {
    let core = decode(&json!({
      "model": "gpt-4.1",
      "input": [{
        "role": "user",
        "content": [{
          "type": "input_file",
          "file_url": "https://example.com/manual.pdf",
          "filename": "manual.pdf"
        }]
      }]
    }))
    .unwrap();

    assert!(matches!(
      &core.messages[0].content[0],
      CoreContent::File { source } if source["url"] == "https://example.com/manual.pdf" && source["file_name"] == "manual.pdf"
    ));
  }

  #[test]
  fn encode_should_emit_file_parts_for_responses() {
    let core = CoreRequest {
      model: "gpt-4.1".to_string(),
      messages: vec![CoreMessage {
        role: CoreRole::User,
        content: vec![CoreContent::File {
          source: json!({
            "url": "https://example.com/manual.pdf",
            "file_name": "manual.pdf",
            "media_type": "application/pdf",
            "provider_hint": "openai"
          }),
        }],
      }],
      stream: false,
      max_tokens: None,
      temperature: None,
      tools: vec![],
      tool_choice: None,
      include: None,
      reasoning: None,
      response_schema: None,
      prompt_cache: None,
      parallel_tool_calls: None,
    };

    let payload = encode(&core, false).unwrap();

    assert_eq!(payload["input"][0]["content"][0]["type"], "input_file");
    assert_eq!(
      payload["input"][0]["content"][0]["file_url"],
      "https://example.com/manual.pdf"
    );
    assert_eq!(payload["input"][0]["content"][0]["filename"], "manual.pdf");
    assert!(payload["input"][0]["content"][0].get("file_name").is_none());
    assert!(payload["input"][0]["content"][0].get("media_type").is_none());
    assert!(payload["input"][0]["content"][0].get("provider_hint").is_none());
  }

  #[test]
  fn encode_should_emit_text_format_for_structured_outputs() {
    let payload = encode(
      &CoreRequest {
        model: "gpt-4.1".to_string(),
        messages: vec![CoreMessage {
          role: CoreRole::User,
          content: vec![CoreContent::Text {
            text: "Summarize the document.".to_string(),
          }],
        }],
        stream: false,
        max_tokens: Some(64),
        temperature: None,
        tools: vec![],
        tool_choice: None,
        include: None,
        reasoning: None,
        response_schema: Some(json!({
          "type": "object",
          "properties": {
            "summary": { "type": "string" }
          },
          "required": ["summary"],
          "additionalProperties": false
        })),
        prompt_cache: None,
        parallel_tool_calls: None,
      },
      false,
    )
    .unwrap();

    assert_eq!(payload["text"]["format"]["type"], "json_schema");
    assert_eq!(payload["text"]["format"]["name"], "structured_output");
    assert_eq!(payload["text"]["format"]["schema"]["required"], json!(["summary"]));
  }

  #[test]
  fn encode_keeps_plain_reasoning_and_id_only_items_in_place_for_open_models() {
    let reasoning = |text: &str, id: Option<&str>, origin| CoreContent::Reasoning {
      text: text.to_string(),
      signature: None,
      id: id.map(ToString::to_string),
      redacted: false,
      origin,
    };
    let assistant = CoreMessage {
      role: CoreRole::Assistant,
      content: vec![
        reasoning("", Some("rs_1"), Some(ReasoningOrigin::OpenaiResponses)),
        reasoning("look first", None, None),
        CoreContent::Text {
          text: "Reading.".to_string(),
        },
        CoreContent::ToolCall {
          call_id: "read_0".to_string(),
          name: "read".to_string(),
          arguments: json!({ "path": "a" }),
          thought: None,
        },
        reasoning("then answer", None, Some(ReasoningOrigin::OpenaiResponses)),
        CoreContent::Text {
          text: "Done.".to_string(),
        },
      ],
    };
    let request = |model: &str| CoreRequest {
      model: model.to_string(),
      messages: vec![assistant.clone()],
      stream: false,
      max_tokens: None,
      temperature: None,
      tools: vec![],
      tool_choice: None,
      include: None,
      reasoning: None,
      response_schema: None,
      prompt_cache: None,
      parallel_tool_calls: None,
    };
    let plain = |text: &str| json!({ "type": "reasoning", "content": [{ "type": "reasoning_text", "text": text }] });
    let id_only = json!({ "type": "reasoning", "summary": [], "id": "rs_1" });
    let call = json!({ "type": "function_call", "call_id": "read_0", "name": "read", "arguments": "{\"path\":\"a\"}" });

    let open = encode(&request("qwen3.8-27b"), false).unwrap();
    assert_eq!(
      open["input"],
      json!([
        id_only,
        plain("look first"),
        { "role": "assistant", "content": "Reading." },
        call,
        plain("then answer"),
        { "role": "assistant", "content": "Done." },
      ])
    );

    let cloud = encode(&request("gpt-5.2"), false).unwrap();
    assert_eq!(
      cloud["input"],
      json!([
        id_only,
        { "role": "assistant", "content": "Reading." },
        call,
        { "role": "assistant", "content": "Done." },
      ])
    );
  }

  #[test]
  fn encode_should_round_trip_plain_reasoning_for_open_models_and_skip_for_openai_cloud() {
    let assistant_with_plain_reasoning = CoreMessage {
      role: CoreRole::Assistant,
      content: vec![
        CoreContent::Reasoning {
          text: "inspect file before editing".to_string(),
          signature: None,
          id: None,
          redacted: false,
          origin: None,
        },
        CoreContent::Text {
          text: "Done.".to_string(),
        },
      ],
    };

    let open_request = CoreRequest {
      model: "qwen3.8-27b".to_string(),
      messages: vec![assistant_with_plain_reasoning.clone()],
      stream: false,
      max_tokens: None,
      temperature: None,
      tools: vec![],
      tool_choice: None,
      include: None,
      reasoning: None,
      response_schema: None,
      prompt_cache: None,
      parallel_tool_calls: None,
    };
    let open_payload = encode(&open_request, false).unwrap();
    assert_eq!(
      open_payload["input"][0],
      json!({
        "type": "reasoning",
        "content": [{ "type": "reasoning_text", "text": "inspect file before editing" }]
      })
    );
    assert_eq!(
      open_payload["input"][1],
      json!({ "role": "assistant", "content": "Done." })
    );

    let decoded = decode(&open_payload).unwrap();
    assert!(matches!(
      &decoded.messages[0].content[0],
      CoreContent::Reasoning { text, signature: None, id: None, redacted: false, .. }
        if text == "inspect file before editing"
    ));

    let cloud_request = CoreRequest {
      model: "gpt-4.1".to_string(),
      messages: vec![assistant_with_plain_reasoning],
      ..open_request
    };
    let cloud_payload = encode(&cloud_request, false).unwrap();
    assert_eq!(cloud_payload["input"].as_array().unwrap().len(), 1);
    assert_eq!(
      cloud_payload["input"][0],
      json!({ "role": "assistant", "content": "Done." })
    );
  }

  #[test]
  fn should_round_trip_parallel_tool_calls_in_responses() {
    let request = CoreRequest {
      model: "qwen3.8-27b".to_string(),
      messages: vec![CoreMessage {
        role: CoreRole::User,
        content: vec![CoreContent::Text {
          text: "read files".to_string(),
        }],
      }],
      stream: false,
      max_tokens: None,
      temperature: None,
      tools: vec![CoreToolDefinition {
        name: "read".to_string(),
        description: None,
        parameters: json!({ "type": "object", "properties": {} }),
      }],
      tool_choice: None,
      include: None,
      reasoning: None,
      response_schema: None,
      prompt_cache: None,
      parallel_tool_calls: Some(true),
    };
    let payload = encode(&request, false).unwrap();
    assert_eq!(payload["parallel_tool_calls"], true);
    let decoded = decode(&payload).unwrap();
    assert_eq!(decoded.parallel_tool_calls, Some(true));

    let without_tools = CoreRequest {
      tools: vec![],
      ..request
    };
    let payload_without_tools = encode(&without_tools, false).unwrap();
    assert!(payload_without_tools.get("parallel_tool_calls").is_none());
  }
}
