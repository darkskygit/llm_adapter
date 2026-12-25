use serde_json::{Value, json};

use super::{
  super::{
    core::{
      CoreContent, CoreMessage, CoreRole, EmbeddingRequest, ImageFormat, ImageInput, ImageOptions,
      ImageProviderOptions, ImageRequest, RerankCandidate, RerankRequest, StreamEvent, StructuredRequest,
    },
    protocol::fal::options::{FalImageOptions, FalImageOutputFormat, FalImageSize, FalImageSizePreset},
    stream::StreamEncodingTarget,
    test_support::{
      MockHttpClient, MockHttpResponse, sample_backend_config, sample_backend_config_with_header, sample_request,
      sse_done, sse_event,
    },
  },
  BackendConfig, BackendError, BackendRequestLayer, ChatProtocol, EmbeddingProtocol, HttpBody, HttpMethod,
  HttpRawResponse, HttpResponse, HttpStreamResponse, ImageProtocol, MultipartPart, RerankProtocol, StructuredProtocol,
  collect_stream_events,
  dispatch::dispatch_stream_encoded_with,
  dispatch_embedding_request, dispatch_image_request, dispatch_request, dispatch_rerank_request,
  dispatch_stream_events_with, dispatch_structured_request,
};

#[test]
fn should_parse_protocol_and_request_layer_aliases() {
  assert_eq!(
    "chat-completions".parse::<ChatProtocol>().unwrap(),
    ChatProtocol::OpenaiChatCompletions
  );
  assert_eq!(
    "openai-responses".parse::<StructuredProtocol>().unwrap(),
    StructuredProtocol::OpenaiResponses
  );
  assert_eq!(
    "openai_chat".parse::<EmbeddingProtocol>().unwrap(),
    EmbeddingProtocol::Openai
  );
  assert_eq!(
    "cloudflare-workers-ai".parse::<RerankProtocol>().unwrap(),
    RerankProtocol::CloudflareWorkersAi
  );
  assert_eq!("fal-image".parse::<ImageProtocol>().unwrap(), ImageProtocol::FalImage);
  assert_eq!(
    "gemini-vertex".parse::<BackendRequestLayer>().unwrap(),
    BackendRequestLayer::GeminiVertex
  );
  assert_eq!(
    "perplexity-sonar".parse::<BackendRequestLayer>().unwrap(),
    BackendRequestLayer::PerplexitySonar
  );
}

#[test]
fn should_return_stable_parse_errors() {
  let error = "unknown".parse::<ChatProtocol>().unwrap_err();
  assert!(matches!(error, BackendError::InvalidRequest { field: "protocol", .. }));
}

#[test]
fn should_dispatch_openai_chat_request() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "id": "chat_1",
      "model": "gpt-4.1",
      "choices": [{
        "index": 0,
        "message": {
          "role": "assistant",
          "content": "Hi!"
        },
        "finish_reason": "stop"
      }],
      "usage": {
        "prompt_tokens": 12,
        "completion_tokens": 4,
        "total_tokens": 16,
        "prompt_tokens_details": {
          "cached_tokens": 3
        }
      }
    }),
  }))]);

  let mut config = sample_backend_config_with_header(false);
  config.base_url = "https://api.example.com/v1".to_string();
  let mut request = sample_request();
  request.messages[0].content.push(CoreContent::Audio {
    source: json!({ "data": "Zm9v", "media_type": "audio/m4a" }),
  });
  let response = dispatch_request(&client, &config, ChatProtocol::OpenaiChatCompletions, &request).unwrap();

  assert_eq!(response.id, "chat_1");

  let requests = client.requests();
  assert_eq!(requests.len(), 1);
  assert_eq!(requests[0].url, "https://api.example.com/v1/chat/completions");
  assert_eq!(requests[0].body["stream"], Value::Bool(false));
  assert_eq!(
    requests[0].body["messages"][0]["content"][1]["input_audio"],
    json!({ "data": "Zm9v", "format": "m4a" })
  );
  for protocol in [ChatProtocol::OpenaiResponses, ChatProtocol::OpenaiChatCompletions] {
    if protocol == ChatProtocol::OpenaiChatCompletions {
      request.messages[0].content[1] = CoreContent::Audio {
        source: json!({ "data": "Zm9v", "media_type": "audio/aac" }),
      };
    }
    let rejected = MockHttpClient::with_json_responses(vec![]);
    assert!(matches!(
      dispatch_request(&rejected, &config, protocol, &request),
      Err(BackendError::InvalidRequest { .. })
    ));
    assert!(rejected.requests().is_empty());
    assert!(dispatch_stream_events_with(&rejected, &config, protocol, &request, |_| Ok(())).is_err());
    assert!(rejected.requests().is_empty());
  }
  assert_eq!(
    requests[0].headers,
    vec![
      ("accept".to_string(), "application/json".to_string()),
      ("authorization".to_string(), "Bearer token-1".to_string()),
      ("content-type".to_string(), "application/json".to_string()),
      ("x-test-header".to_string(), "1".to_string()),
    ]
  );
}

#[test]
fn should_reject_a_chat_response_whose_tool_calls_could_not_run() {
  for calls in [
    json!([
      {"id":"x","type":"function","function":{"name":"read","arguments":"{}"}},
      {"id":"x","type":"function","function":{"name":"write","arguments":"{}"}}
    ]),
    json!([{"id":"x","type":"function","function":{"name":"read","arguments":null}}]),
  ] {
    let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
      status: 200,
      body: json!({
        "id": "chat_1",
        "model": "gpt-4.1",
        "choices": [{"index": 0, "message": {"role": "assistant", "tool_calls": calls}, "finish_reason": "tool_calls"}]
      }),
    }))]);
    let result = dispatch_request(
      &client,
      &sample_backend_config(false),
      ChatProtocol::OpenaiChatCompletions,
      &sample_request(),
    );
    assert!(
      matches!(result, Err(BackendError::InvalidResponse { .. })),
      "{result:?}"
    );
  }
}

#[test]
fn should_dispatch_perplexity_sonar_request() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "id": "sonar_1",
      "model": "sonar",
      "choices": [{
        "index": 0,
        "message": { "role": "assistant", "content": "OK" },
        "finish_reason": "stop"
      }],
      "usage": { "prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5 }
    }),
  }))]);
  let mut config = sample_backend_config_with_header(false);
  config.base_url = "https://api.perplexity.ai".to_string();
  config.request_layer = Some(BackendRequestLayer::PerplexitySonar);

  let response = dispatch_request(&client, &config, ChatProtocol::OpenaiChatCompletions, &sample_request()).unwrap();

  assert_eq!(response.model, "sonar");
  assert_eq!(client.requests()[0].url, "https://api.perplexity.ai/v1/sonar");
}

#[test]
fn should_dispatch_openai_image_generate_request() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "data": [{ "b64_json": "aW1n" }],
      "usage": { "input_tokens": 3, "output_tokens": 5, "total_tokens": 8 }
    }),
  }))]);
  let request = ImageRequest::generate(
    "gpt-image-1".to_string(),
    "draw a quiet landscape".to_string(),
    ImageOptions {
      n: Some(1),
      size: Some("1024x1024".to_string()),
      quality: Some("high".to_string()),
      output_format: Some(ImageFormat::Webp),
      ..Default::default()
    },
    ImageProviderOptions::default(),
  );

  let response = dispatch_image_request(
    &client,
    &BackendConfig {
      request_layer: Some(BackendRequestLayer::OpenaiImages),
      ..sample_backend_config(false)
    },
    ImageProtocol::OpenaiImages,
    &request,
  )
  .unwrap();

  assert_eq!(response.images[0].data_base64.as_deref(), Some("aW1n"));
  assert_eq!(response.images[0].media_type, "image/webp");
  assert_eq!(response.usage.unwrap().total_tokens, Some(8));
  let requests = client.requests();
  assert_eq!(requests[0].url, "https://api.example.com/images/generations");
  assert_eq!(requests[0].body["model"], "gpt-image-1");
  assert_eq!(requests[0].body["quality"], "high");
  assert_eq!(requests[0].body["output_format"], "webp");
}

#[test]
fn should_dispatch_openai_image_edit_as_multipart() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({ "data": [{ "url": "https://cdn.example.com/out.png" }] }),
  }))]);
  let request = ImageRequest::edit(
    "gpt-image-1".to_string(),
    "remove background".to_string(),
    vec![ImageInput::Data {
      data_base64: "aW1n".to_string(),
      media_type: "image/png".to_string(),
      file_name: Some("in.png".to_string()),
    }],
    None,
    ImageOptions::default(),
    ImageProviderOptions::default(),
  );

  dispatch_image_request(
    &client,
    &BackendConfig {
      request_layer: Some(BackendRequestLayer::OpenaiImages),
      ..sample_backend_config(false)
    },
    ImageProtocol::OpenaiImages,
    &request,
  )
  .unwrap();

  let requests = client.requests();
  assert_eq!(requests[0].url, "https://api.example.com/images/edits");
  assert!(matches!(
    &requests[0].body,
    HttpBody::Multipart(parts)
      if parts.iter().any(|part| matches!(part, MultipartPart::Text { name, value } if name == "prompt" && value == "remove background"))
        && parts.iter().any(|part| matches!(part, MultipartPart::File { name, file_name, media_type, bytes } if name == "image[]" && file_name == "in.png" && media_type == "image/png" && bytes == b"img"))
  ));
}

#[test]
fn should_reject_fal_workflow_image_request() {
  let client = MockHttpClient::with_json_responses(vec![]);
  let error = dispatch_image_request(
    &client,
    &BackendConfig {
      base_url: "https://fal.run".to_string(),
      request_layer: Some(BackendRequestLayer::Fal),
      ..sample_backend_config(false)
    },
    ImageProtocol::FalImage,
    &ImageRequest::generate(
      "workflows/foo".to_string(),
      "test".to_string(),
      ImageOptions::default(),
      ImageProviderOptions::default(),
    ),
  )
  .unwrap_err();

  assert!(error.to_string().contains("model"));
}

#[test]
fn should_upload_fal_inline_image_input() {
  let client = MockHttpClient::with_json_responses(vec![
    MockHttpResponse::Json(Ok(HttpResponse {
      status: 200,
      body: json!({
        "upload_url": "https://upload.example.com/signed",
        "file_url": "https://cdn.example.com/input.png"
      }),
    })),
    MockHttpResponse::Json(Ok(HttpResponse {
      status: 200,
      body: json!({ "images": [{ "url": "https://cdn.example.com/output.png" }] }),
    })),
  ]);
  let request = ImageRequest::edit(
    "flux-1/schnell".to_string(),
    "sticker".to_string(),
    vec![ImageInput::Data {
      data_base64: "aW1hZ2U=".to_string(),
      media_type: "image/png".to_string(),
      file_name: None,
    }],
    None,
    ImageOptions::default(),
    ImageProviderOptions::default(),
  );

  dispatch_image_request(
    &client,
    &BackendConfig {
      base_url: "https://fal.run".to_string(),
      request_layer: Some(BackendRequestLayer::Fal),
      ..sample_backend_config(false)
    },
    ImageProtocol::FalImage,
    &request,
  )
  .unwrap();

  let requests = client.requests();
  assert_eq!(requests.len(), 2);
  assert_eq!(
    requests[0].url,
    "https://rest.fal.ai/storage/upload/initiate?storage_type=fal-cdn-v3"
  );
  assert_eq!(requests[1].body["image_url"], "https://cdn.example.com/input.png");
  assert_eq!(client.uploads()[0].0, "https://upload.example.com/signed");
  assert_eq!(
    client.uploads()[0].1,
    [("Content-Type".to_string(), "image/png".to_string())]
  );
  assert_eq!(client.uploads()[0].2, b"image");

  let incompatible_client = MockHttpClient::default();
  let error = dispatch_image_request(
    &incompatible_client,
    &BackendConfig {
      base_url: "https://fal.run".to_string(),
      request_layer: Some(BackendRequestLayer::Responses),
      ..sample_backend_config(false)
    },
    ImageProtocol::FalImage,
    &request,
  )
  .unwrap_err();
  assert!(matches!(error, BackendError::InvalidConfig { .. }));
  assert!(incompatible_client.requests().is_empty());
  assert!(incompatible_client.uploads().is_empty());

  let custom_client = MockHttpClient::default();
  let error = dispatch_image_request(
    &custom_client,
    &BackendConfig {
      base_url: "https://images.example.com".to_string(),
      request_layer: Some(BackendRequestLayer::Fal),
      ..sample_backend_config(false)
    },
    ImageProtocol::FalImage,
    &request,
  )
  .unwrap_err();
  assert!(
    error
      .to_string()
      .contains("custom Fal endpoints require URL image inputs")
  );
  assert!(custom_client.requests().is_empty());
  assert!(custom_client.uploads().is_empty());

  let custom_client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({ "images": [{ "url": "https://cdn.example.com/output.png" }] }),
  }))]);
  let url_request = ImageRequest::edit(
    "flux-1/schnell".to_string(),
    "sticker".to_string(),
    vec![ImageInput::Url {
      url: "https://cdn.example.com/input.png".to_string(),
      media_type: Some("image/png".to_string()),
    }],
    None,
    ImageOptions::default(),
    ImageProviderOptions::default(),
  );
  dispatch_image_request(
    &custom_client,
    &BackendConfig {
      base_url: "https://images.example.com".to_string(),
      request_layer: Some(BackendRequestLayer::Fal),
      ..sample_backend_config(false)
    },
    ImageProtocol::FalImage,
    &url_request,
  )
  .unwrap();
  assert_eq!(
    custom_client.requests()[0].url,
    "https://images.example.com/fal-ai/flux-1/schnell"
  );
  assert!(custom_client.uploads().is_empty());
}

#[test]
fn should_dispatch_fal_ordinary_image_request() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "images": [{ "url": "https://fal.example.com/out.webp", "content_type": "image/webp", "width": 512, "height": 512 }]
    }),
  }))]);
  let request = ImageRequest::generate(
    "flux-1/schnell".to_string(),
    "sticker".to_string(),
    ImageOptions {
      seed: Some(7),
      ..Default::default()
    },
    ImageProviderOptions::Fal(FalImageOptions {
      image_size: Some(FalImageSize::Preset(FalImageSizePreset::SquareHd)),
      num_images: Some(2),
      enable_safety_checker: Some(false),
      output_format: Some(FalImageOutputFormat::Webp),
      model_name: Some("dev".to_string()),
      ..Default::default()
    }),
  );

  let response = dispatch_image_request(
    &client,
    &BackendConfig {
      base_url: "https://fal.run".to_string(),
      request_layer: Some(BackendRequestLayer::Fal),
      ..sample_backend_config(false)
    },
    ImageProtocol::FalImage,
    &request,
  )
  .unwrap();

  assert_eq!(
    response.images[0].url.as_deref(),
    Some("https://fal.example.com/out.webp")
  );
  let requests = client.requests();
  assert_eq!(requests[0].url, "https://fal.run/fal-ai/flux-1/schnell");
  assert_eq!(requests[0].body["prompt"], "sticker");
  assert_eq!(requests[0].body["model_name"], "dev");
  assert_eq!(requests[0].body["seed"], 7);
  assert_eq!(requests[0].body["image_size"], "square_hd");
  assert_eq!(requests[0].body["num_images"], 2);
  assert_eq!(requests[0].body["enable_safety_checker"], false);
  assert_eq!(requests[0].body["output_format"], "webp");
  assert_eq!(requests[0].body["sync_mode"], true);
}

#[test]
fn should_dispatch_gemini_nano_banana_image_generate_request() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "candidates": [{
        "content": {
          "role": "model",
          "parts": [
            { "text": "ok" },
            { "inlineData": { "mimeType": "image/png", "data": "aW1n" } }
          ]
        }
      }]
    }),
  }))]);
  let request = ImageRequest::generate(
    "gemini-2.5-flash-image".to_string(),
    "draw a quiet landscape".to_string(),
    ImageOptions::default(),
    ImageProviderOptions::default(),
  );

  let mut config = sample_backend_config(false);
  config.base_url = "https://generativelanguage.googleapis.com/v1beta".to_string();
  config.request_layer = Some(BackendRequestLayer::GeminiApi);

  let response = dispatch_image_request(&client, &config, ImageProtocol::GeminiGenerateContent, &request).unwrap();

  assert_eq!(response.images[0].data_base64.as_deref(), Some("aW1n"));
  assert_eq!(response.images[0].media_type, "image/png");
  assert_eq!(response.text.as_deref(), Some("ok"));
  let requests = client.requests();
  assert_eq!(
    requests[0].url,
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-image:generateContent"
  );
  assert_eq!(
    requests[0].body["generationConfig"]["responseModalities"],
    json!(["TEXT", "IMAGE"])
  );
  assert_eq!(
    requests[0].body["contents"][0]["parts"][0]["text"],
    "draw a quiet landscape"
  );
  assert!(requests[0].body.get("model").is_none());
}

#[test]
fn should_dispatch_gemini_nano_banana_image_edit_request() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "candidates": [{
        "content": {
          "role": "model",
          "parts": [
            { "inlineData": { "mimeType": "image/png", "data": "ZWRpdA==" } }
          ]
        }
      }]
    }),
  }))]);
  let request = ImageRequest::edit(
    "gemini-2.5-flash-image".to_string(),
    "turn this into a clean sticker".to_string(),
    vec![ImageInput::Data {
      data_base64: "aW1n".to_string(),
      media_type: "image/png".to_string(),
      file_name: Some("source.png".to_string()),
    }],
    None,
    ImageOptions::default(),
    ImageProviderOptions::default(),
  );

  let mut config = sample_backend_config(false);
  config.base_url = "https://generativelanguage.googleapis.com/v1beta".to_string();
  config.request_layer = Some(BackendRequestLayer::GeminiApi);

  let response = dispatch_image_request(&client, &config, ImageProtocol::GeminiGenerateContent, &request).unwrap();

  assert_eq!(response.images[0].data_base64.as_deref(), Some("ZWRpdA=="));
  let requests = client.requests();
  assert_eq!(
    requests[0].body["contents"][0]["parts"][1]["inlineData"],
    json!({ "mimeType": "image/png", "data": "aW1n" })
  );
}

#[test]
fn should_dispatch_gemini_api_request() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "responseId": "gem_resp_1",
      "modelVersion": "gemini-2.5-flash",
      "candidates": [{
        "content": {
          "role": "model",
          "parts": [{ "text": "Hi!" }]
        },
        "finishReason": "FINISH_REASON_STOP"
      }],
      "usageMetadata": {
        "promptTokenCount": 12,
        "candidatesTokenCount": 4,
        "totalTokenCount": 16
      }
    }),
  }))])
  .with_raw_responses(vec![
    Ok(HttpRawResponse {
      status: 200,
      headers: vec![("content-type".to_string(), "audio/mp4".to_string())],
      body: b"audio".to_vec(),
    }),
    Ok(HttpRawResponse {
      status: 200,
      headers: vec![(
        "x-goog-upload-url".to_string(),
        "https://generativelanguage.googleapis.com/upload/session-1".to_string(),
      )],
      body: Vec::new(),
    }),
    Ok(HttpRawResponse {
      status: 200,
      headers: Vec::new(),
      body: serde_json::to_vec(&json!({
        "file": {
          "name": "files/attachment-1",
          "uri": "https://generativelanguage.googleapis.com/v1beta/files/attachment-1",
          "mimeType": "audio/mp4",
          "state": "ACTIVE"
        }
      }))
      .unwrap(),
    }),
    Ok(HttpRawResponse {
      status: 200,
      headers: Vec::new(),
      body: Vec::new(),
    }),
  ]);

  let mut request = sample_request();
  request.model = "gemini-2.5-flash".to_string();
  request.messages[0].content.push(CoreContent::Audio {
    source: json!({
      "url": "https://files.example.com/recording.m4a",
      "media_type": "audio/mp4"
    }),
  });

  let mut config = sample_backend_config_with_header(false);
  config.base_url = "https://generativelanguage.googleapis.com/v1beta".to_string();
  config.request_layer = Some(BackendRequestLayer::GeminiApi);

  let response = dispatch_request(&client, &config, ChatProtocol::GeminiGenerateContent, &request).unwrap();
  assert_eq!(response.id, "gem_resp_1");

  let requests = client.requests();
  assert_eq!(requests.len(), 1);
  assert_eq!(
    requests[0].url,
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
  );
  assert!(requests[0].body.get("model").is_none());
  assert!(requests[0].body.get("stream").is_none());
  assert_eq!(requests[0].body["generationConfig"]["maxOutputTokens"], 128);
  assert_eq!(
    requests[0].body["contents"][0]["parts"][1]["fileData"],
    json!({
      "mimeType": "audio/mp4",
      "fileUri": "https://generativelanguage.googleapis.com/v1beta/files/attachment-1"
    })
  );
  assert_eq!(
    requests[0].headers,
    vec![
      ("accept".to_string(), "application/json".to_string()),
      ("content-type".to_string(), "application/json".to_string()),
      ("x-goog-api-key".to_string(), "token-1".to_string()),
      ("x-test-header".to_string(), "1".to_string()),
    ]
  );
  let raw_requests = client.raw_requests();
  assert_eq!(raw_requests.len(), 4);
  assert_eq!(raw_requests[0].method, HttpMethod::Get);
  assert_eq!(raw_requests[1].method, HttpMethod::Post);
  assert_eq!(raw_requests[2].body, b"audio");
  assert_eq!(raw_requests[3].method, HttpMethod::Delete);
}

#[test]
fn should_dispatch_openai_structured_request() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "id": "resp_struct_1",
      "model": "gpt-4.1",
      "status": "completed",
      "output": [{
        "type": "message",
        "role": "assistant",
        "content": [{
          "type": "output_text",
          "text": "{\"summary\":\"Example\"}"
        }]
      }],
      "usage": {
        "input_tokens": 10,
        "output_tokens": 4,
        "total_tokens": 14
      }
    }),
  }))]);

  let mut request = StructuredRequest {
    model: "gpt-4.1".to_string(),
    messages: vec![CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text {
        text: "Summarize the document.".to_string(),
      }],
    }],
    schema: json!({
      "type": "object",
      "properties": {
        "summary": { "type": "string" }
      },
      "required": ["summary"],
      "additionalProperties": false
    }),
    max_tokens: Some(64),
    temperature: Some(0.2),
    reasoning: Some(json!({ "effort": "medium" })),
    strict: Some(true),
    response_mime_type: Some("application/json".to_string()),
  };

  let response = dispatch_structured_request(
    &client,
    &sample_backend_config_with_header(false),
    StructuredProtocol::OpenaiResponses,
    &request,
  )
  .unwrap();

  assert_eq!(response.output_text, "{\"summary\":\"Example\"}");
  assert_eq!(response.output_json, Some(json!({ "summary": "Example" })));
  let requests = client.requests();
  assert_eq!(requests.len(), 1);
  assert_eq!(requests[0].url, "https://api.example.com/responses");
  assert_eq!(requests[0].body["text"]["format"]["type"], "json_schema");
  assert_eq!(requests[0].body["text"]["format"]["schema"], request.schema);
  use crate::{
    backend::{ApiShape, BackendProvider},
    core::default_model_registry_variants,
    router::{ExecutableProtocol, ExecutableRequest},
    target::{BackendCredential, BackendOperation, EgressPolicy, prepare_backend_target},
  };
  for (preset, shape, model) in [
    (BackendProvider::OpenAi, ApiShape::Responses, "gpt-6-luna"),
    (BackendProvider::Openrouter, ApiShape::Responses, "claude-sonnet-4-6"),
    (
      BackendProvider::Openrouter,
      ApiShape::ChatCompletions,
      "claude-sonnet-4-6",
    ),
  ] {
    for base in ["https://openrouter.ai/api/v1", "https://gateway.example/api"] {
      let variant = default_model_registry_variants()
        .into_iter()
        .find(|variant| preset.matches_registry_backend(&variant.backend_kind) && variant.matches_model(model))
        .unwrap();
      let route = variant
        .operation_routes(BackendOperation::Structured)
        .unwrap()
        .into_iter()
        .find(|route| route.request_layer.api_shape() == shape)
        .unwrap();
      let prepared = prepare_backend_target(
        route.request_layer,
        BackendOperation::Structured,
        route.wire_model,
        base,
        None,
        EgressPolicy::PublicOnly,
      )
      .unwrap();
      let target = prepared
        .bind(
          BackendCredential::new("secret".into()),
          ExecutableRequest::Structured(request.clone()),
        )
        .unwrap();
      let ExecutableProtocol::Structured(protocol) = target.protocol else {
        panic!("structured binding");
      };
      let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Err(BackendError::Transport {
        message: "record request".into(),
        context: None,
      }))]);
      let mut structured = request.clone();
      structured.model = target.model;
      assert!(dispatch_structured_request(&client, &target.config, protocol, &structured).is_err());
      let requests = client.requests();
      let payload = &requests[0].body;
      if preset == BackendProvider::Openrouter {
        assert_eq!(payload["provider"]["require_parameters"], true);
      } else {
        assert!(payload.get("provider").is_none());
      }
      match shape {
        ApiShape::Responses => {
          assert_eq!(payload["text"]["format"]["type"], "json_schema");
          assert_eq!(payload["text"]["format"]["schema"], structured.schema);
        }
        ApiShape::ChatCompletions => {
          assert_eq!(payload["response_format"]["type"], "json_schema");
          assert_eq!(payload["response_format"]["json_schema"]["schema"], structured.schema);
        }
        _ => unreachable!(),
      }
    }
  }
  request.messages[0].content.push(CoreContent::Audio {
    source: json!({ "data": "Zm9v", "media_type": "audio/m4a" }),
  });
  let audio_client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "id": "audio-1", "model": "custom-audio",
      "choices": [{ "index": 0, "message": { "role": "assistant", "content": "{\"summary\":\"Speech\"}" }, "finish_reason": "stop" }]
    }),
  }))]);
  let audio = dispatch_structured_request(
    &audio_client,
    &sample_backend_config(false),
    StructuredProtocol::OpenaiChatCompletions,
    &request,
  )
  .unwrap();
  assert_eq!(audio.output_json, Some(json!({ "summary": "Speech" })));
  assert_eq!(
    audio_client.requests()[0].body["messages"][0]["content"][1]["input_audio"],
    json!({ "data": "Zm9v", "format": "m4a" })
  );
  for protocol in [
    StructuredProtocol::OpenaiResponses,
    StructuredProtocol::OpenaiChatCompletions,
  ] {
    if protocol == StructuredProtocol::OpenaiChatCompletions {
      request.messages[0].content[1] = CoreContent::Audio {
        source: json!({ "data": "Zm9v", "media_type": "audio/aac" }),
      };
    }
    let rejected = MockHttpClient::with_json_responses(vec![]);
    assert!(matches!(
      dispatch_structured_request(&rejected, &sample_backend_config(false), protocol, &request),
      Err(BackendError::InvalidRequest { .. })
    ));
    assert!(rejected.requests().is_empty());
  }
}

#[test]
fn should_extract_output_json_from_fenced_structured_response() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "id": "resp_2",
      "model": "gpt-4.1",
      "output": [{
        "type": "message",
        "content": [{
          "type": "output_text",
          "text": "```json\n{\"summary\":\"Example\"}\n```"
        }]
      }],
      "usage": {
        "input_tokens": 12,
        "output_tokens": 4,
        "total_tokens": 16
      }
    }),
  }))]);

  let request = StructuredRequest {
    model: "gpt-4.1".to_string(),
    messages: vec![CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text {
        text: "Summarize the document.".to_string(),
      }],
    }],
    schema: json!({
      "type": "object",
      "properties": {
        "summary": { "type": "string" }
      },
      "required": ["summary"]
    }),
    max_tokens: Some(64),
    temperature: None,
    reasoning: None,
    strict: Some(true),
    response_mime_type: Some("application/json".to_string()),
  };

  let response = dispatch_structured_request(
    &client,
    &sample_backend_config_with_header(false),
    StructuredProtocol::OpenaiResponses,
    &request,
  )
  .unwrap();

  assert_eq!(
    response.output_json,
    Some(json!({
      "summary": "Example"
    }))
  );
}

#[test]
fn should_fail_structured_dispatch_with_typed_error_when_output_is_not_json() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "id": "resp_3",
      "model": "gpt-4.1",
      "output": [{
        "type": "message",
        "content": [{
          "type": "output_text",
          "text": "summary: Example"
        }]
      }],
      "usage": {
        "input_tokens": 12,
        "output_tokens": 4,
        "total_tokens": 16
      }
    }),
  }))]);

  let request = StructuredRequest {
    model: "gpt-4.1".to_string(),
    messages: vec![CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text {
        text: "Summarize the document.".to_string(),
      }],
    }],
    schema: json!({
      "type": "object",
      "properties": {
        "summary": { "type": "string" }
      },
      "required": ["summary"]
    }),
    max_tokens: Some(64),
    temperature: None,
    reasoning: None,
    strict: Some(true),
    response_mime_type: Some("application/json".to_string()),
  };

  let error = dispatch_structured_request(
    &client,
    &sample_backend_config_with_header(false),
    StructuredProtocol::OpenaiResponses,
    &request,
  )
  .unwrap_err();

  assert!(matches!(error, BackendError::InvalidStructuredOutput { .. }));
  assert_eq!(
    error.to_string(),
    "invalid_structured_output: structured response did not contain valid JSON: summary: Example"
  );
}

#[test]
fn should_dispatch_gemini_embedding_request() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "embeddings": [
        { "values": [0.1, 0.2] },
        { "values": [0.3, 0.4] }
      ]
    }),
  }))]);

  let mut config = sample_backend_config_with_header(false);
  config.base_url = "https://generativelanguage.googleapis.com/v1beta".to_string();
  config.request_layer = Some(BackendRequestLayer::GeminiApi);

  let response = dispatch_embedding_request(
    &client,
    &config,
    EmbeddingProtocol::Gemini,
    &EmbeddingRequest {
      model: "gemini-embedding-001".to_string(),
      inputs: vec!["hello".to_string(), "world".to_string()],
      dimensions: Some(256),
      task_type: Some("RETRIEVAL_DOCUMENT".to_string()),
    },
  )
  .unwrap();

  assert_eq!(response.embeddings, vec![vec![0.1, 0.2], vec![0.3, 0.4]]);
  let requests = client.requests();
  assert_eq!(
    requests[0].url,
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents"
  );
  assert_eq!(requests[0].body["requests"][0]["model"], "models/gemini-embedding-001");
  assert_eq!(requests[0].body["requests"][0]["outputDimensionality"], 256);
  assert_eq!(requests[0].body["requests"][0]["taskType"], "RETRIEVAL_DOCUMENT");
}

#[test]
fn should_dispatch_gemini_vertex_embedding_request() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "predictions": [{
        "embeddings": {
          "values": [0.1, 0.2],
          "statistics": { "token_count": 3 }
        }
      }]
    }),
  }))]);

  let mut config = sample_backend_config_with_header(false);
  config.base_url = "https://vertex.example/v1/projects/p1/locations/us-central1/publishers/google".to_string();
  config.request_layer = Some(BackendRequestLayer::GeminiVertex);

  let response = dispatch_embedding_request(
    &client,
    &config,
    EmbeddingProtocol::Gemini,
    &EmbeddingRequest {
      model: "gemini-embedding-001".to_string(),
      inputs: vec!["hello".to_string()],
      dimensions: Some(128),
      task_type: Some("RETRIEVAL_DOCUMENT".to_string()),
    },
  )
  .unwrap();

  assert_eq!(response.embeddings, vec![vec![0.1, 0.2]]);
  assert_eq!(response.usage.unwrap().total_tokens, 3);
  let requests = client.requests();
  assert_eq!(
    requests[0].url,
    "https://vertex.example/v1/projects/p1/locations/us-central1/publishers/google/models/gemini-embedding-001:predict"
  );
  assert_eq!(requests[0].body["instances"][0]["task_type"], "RETRIEVAL_DOCUMENT");
  assert_eq!(requests[0].body["parameters"]["outputDimensionality"], 128);
}

#[test]
fn should_dispatch_openai_rerank_request() {
  let client = MockHttpClient::with_json_responses(vec![
    MockHttpResponse::Json(Ok(HttpResponse {
      status: 200,
      body: json!({
        "model": "gpt-5.2",
        "choices": [{
          "logprobs": {
            "content": [{
              "top_logprobs": [
                { "token": " Yes", "logprob": -0.1 },
                { "token": " No", "logprob": -2.0 }
              ]
            }]
          }
        }]
      }),
    })),
    MockHttpResponse::Json(Ok(HttpResponse {
      status: 200,
      body: json!({
        "model": "gpt-5.2",
        "choices": [{
          "logprobs": {
            "content": [{
              "top_logprobs": [
                { "token": " Yes", "logprob": -2.0 },
                { "token": " No", "logprob": -0.1 }
              ]
            }]
          }
        }]
      }),
    })),
  ]);

  let response = dispatch_rerank_request(
    &client,
    &sample_backend_config_with_header(false),
    RerankProtocol::OpenaiChatLogprobs,
    &RerankRequest {
      model: "gpt-5.2".to_string(),
      query: "programming".to_string(),
      candidates: vec![
        RerankCandidate {
          id: Some("js".to_string()),
          text: "Is JavaScript relevant?".to_string(),
        },
        RerankCandidate {
          id: Some("weather".to_string()),
          text: "Is weather relevant?".to_string(),
        },
      ],
      top_n: None,
    },
  )
  .unwrap();

  assert_eq!(response.model, "gpt-5.2");
  assert_eq!(response.scores.len(), 2);
  assert!(response.scores[0] > 0.8);
  assert!(response.scores[1] < 0.2);

  let requests = client.requests();
  assert_eq!(requests.len(), 2);
  assert_eq!(requests[0].url, "https://api.example.com/chat/completions");
  assert_eq!(requests[0].body["logprobs"], true);
  assert_eq!(requests[0].body["top_logprobs"], 5);
  assert_eq!(requests[0].body["max_completion_tokens"], 16);
  assert_eq!(requests[0].body["reasoning_effort"], "none");
}

#[test]
fn should_dispatch_cloudflare_rerank_request() {
  let client = MockHttpClient::with_json_responses(vec![
    MockHttpResponse::Json(Ok(HttpResponse {
      status: 200,
      body: json!({
        "model": "@cf/moonshotai/kimi-k2.5",
        "choices": [{
          "logprobs": {
            "content": [{
              "top_logprobs": [
                { "token": "Yes", "logprob": -0.1 },
                { "token": "No", "logprob": -2.0 }
              ]
            }]
          }
        }]
      }),
    })),
    MockHttpResponse::Json(Ok(HttpResponse {
      status: 200,
      body: json!({
        "model": "@cf/moonshotai/kimi-k2.5",
        "choices": [{
          "logprobs": {
            "content": [{
              "top_logprobs": [
                { "token": "Yes", "logprob": -2.0 },
                { "token": "No", "logprob": -0.1 }
              ]
            }]
          }
        }]
      }),
    })),
  ]);

  let mut config = sample_backend_config_with_header(false);
  config.base_url = "https://api.cloudflare.com/client/v4/accounts/a1/ai".to_string();
  config.request_layer = Some(BackendRequestLayer::CloudflareWorkersAi);

  let response = dispatch_rerank_request(
    &client,
    &config,
    RerankProtocol::CloudflareWorkersAi,
    &RerankRequest {
      model: "@cf/moonshotai/kimi-k2.5".to_string(),
      query: "programming".to_string(),
      candidates: vec![
        RerankCandidate {
          id: Some("rust".to_string()),
          text: "Rust ownership guide".to_string(),
        },
        RerankCandidate {
          id: Some("weather".to_string()),
          text: "Sunny and warm tomorrow".to_string(),
        },
      ],
      top_n: None,
    },
  )
  .unwrap();

  assert_eq!(response.model, "@cf/moonshotai/kimi-k2.5");
  assert!(response.scores[0] > 0.8);
  assert!(response.scores[1] < 0.2);

  let requests = client.requests();
  assert_eq!(requests.len(), 2);
  assert_eq!(
    requests[0].url,
    "https://api.cloudflare.com/client/v4/accounts/a1/ai/v1/chat/completions"
  );
  assert_eq!(requests[0].body["logprobs"], true);
  assert_eq!(requests[0].body["top_logprobs"], 5);
  assert!(requests[0].body.get("chat_template_kwargs").is_none());
}

#[test]
fn should_disable_thinking_for_cloudflare_logprobs_profiles() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "model": "@cf/zai-org/glm-4.7-flash",
      "choices": [{
        "logprobs": {
          "content": [{
            "top_logprobs": [
              { "token": "Yes", "logprob": -0.1 },
              { "token": "No", "logprob": -2.0 }
            ]
          }]
        }
      }]
    }),
  }))]);

  let mut config = sample_backend_config_with_header(false);
  config.base_url = "https://api.cloudflare.com/client/v4/accounts/a1/ai".to_string();
  config.request_layer = Some(BackendRequestLayer::CloudflareWorkersAi);

  let response = dispatch_rerank_request(
    &client,
    &config,
    RerankProtocol::CloudflareWorkersAi,
    &RerankRequest {
      model: "@cf/zai-org/glm-4.7-flash".to_string(),
      query: "programming".to_string(),
      candidates: vec![RerankCandidate {
        id: Some("rust".to_string()),
        text: "Rust ownership guide".to_string(),
      }],
      top_n: None,
    },
  )
  .unwrap();

  assert_eq!(response.model, "@cf/zai-org/glm-4.7-flash");
  assert_eq!(response.scores.len(), 1);

  let requests = client.requests();
  assert_eq!(requests.len(), 1);
  assert_eq!(
    requests[0].body["chat_template_kwargs"]["enable_thinking"],
    Value::Bool(false)
  );
}

#[test]
fn should_dispatch_cloudflare_native_bge_rerank_request() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "result": {
        "response": [
          { "id": 1, "score": 0.12 },
          { "id": 0, "score": 0.91 }
        ]
      }
    }),
  }))]);

  let mut config = sample_backend_config_with_header(false);
  config.base_url = "https://api.cloudflare.com/client/v4/accounts/a1/ai".to_string();
  config.request_layer = Some(BackendRequestLayer::CloudflareWorkersAi);

  let response = dispatch_rerank_request(
    &client,
    &config,
    RerankProtocol::CloudflareWorkersAi,
    &RerankRequest {
      model: "@cf/baai/bge-reranker-base".to_string(),
      query: "programming".to_string(),
      candidates: vec![
        RerankCandidate {
          id: Some("rust".to_string()),
          text: "Rust ownership guide".to_string(),
        },
        RerankCandidate {
          id: Some("weather".to_string()),
          text: "Sunny and warm tomorrow".to_string(),
        },
      ],
      top_n: Some(1),
    },
  )
  .unwrap();

  assert_eq!(response.model, "@cf/baai/bge-reranker-base");
  assert_eq!(response.scores, vec![0.91, 0.12]);

  let requests = client.requests();
  assert_eq!(requests.len(), 1);
  assert_eq!(
    requests[0].url,
    "https://api.cloudflare.com/client/v4/accounts/a1/ai/run/@cf/baai/bge-reranker-base"
  );
  assert_eq!(requests[0].body["query"], "programming");
  assert_eq!(requests[0].body["top_k"], 1);
  assert_eq!(requests[0].body["contexts"][0]["text"], "Rust ownership guide");
  assert_eq!(requests[0].body["contexts"][1]["text"], "Sunny and warm tomorrow");
}

#[test]
fn should_dispatch_openai_responses_stream() {
  let client = MockHttpClient::with_stream_responses(vec![MockHttpResponse::Stream(Ok(HttpStreamResponse {
    status: 200,
    body: [
      sse_event(
        "response.created",
        json!({
          "type": "response.created",
          "response": {
            "id": "resp_1",
            "model": "gpt-4.1",
            "status": "in_progress",
          },
        }),
      ),
      sse_event(
        "response.output_text.delta",
        json!({
          "type": "response.output_text.delta",
          "id": "resp_1",
          "model": "gpt-4.1",
          "delta": "Hi",
        }),
      ),
      sse_event(
        "response.output_item.added",
        json!({
          "type": "response.output_item.added",
          "item": {
            "type": "function_call",
            "call_id": "call_1",
            "name": "doc_read",
            "arguments": "",
          },
        }),
      ),
      sse_event(
        "response.function_call_arguments.delta",
        json!({
          "type": "response.function_call_arguments.delta",
          "call_id": "call_1",
          "delta": r#"{"docId":"#,
        }),
      ),
      sse_event(
        "response.function_call_arguments.done",
        json!({
          "type": "response.function_call_arguments.done",
          "call_id": "call_1",
          "arguments": r#"{"docId":"a1"}"#,
        }),
      ),
      sse_event(
        "response.completed",
        json!({
          "type": "response.completed",
          "response": {
            "id": "resp_1",
            "model": "gpt-4.1",
            "status": "requires_action",
            "finish_reason": "tool_calls",
            "usage": {
              "input_tokens": 10,
              "output_tokens": 5,
              "total_tokens": 15,
            },
          },
        }),
      ),
      sse_done(),
    ]
    .concat(),
  }))]);

  let mut config = sample_backend_config_with_header(false);
  config.base_url = "https://api.example.com/nested/api/v1".to_string();
  let events = collect_stream_events(&client, &config, ChatProtocol::OpenaiResponses, &sample_request()).unwrap();

  assert!(!events.is_empty());
  assert_eq!(
    events
      .iter()
      .filter(|event| matches!(event, StreamEvent::ToolCall { .. }))
      .count(),
    1,
    "{events:#?}"
  );
  assert!(events.iter().any(|event| {
    matches!(
      event,
      StreamEvent::ToolCall { call_id, name, arguments, .. }
        if call_id == "call_1" && name == "doc_read" && arguments == &json!({ "docId": "a1" })
    )
  }));
  assert!(events.iter().any(|event| matches!(event, StreamEvent::Done { .. })));

  let requests = client.requests();
  assert_eq!(requests.len(), 1);
  assert_eq!(requests[0].url, "https://api.example.com/nested/api/v1/responses");
  assert_eq!(requests[0].body["stream"], Value::Bool(true));
}

#[test]
fn should_dispatch_stream_events_with_incrementally() {
  let client = MockHttpClient::with_stream_responses(vec![MockHttpResponse::Stream(Ok(HttpStreamResponse {
    status: 200,
    body: [
      sse_event(
        "response.created",
        json!({
          "type": "response.created",
          "response": {
            "id": "resp_2",
            "model": "gpt-4.1",
            "status": "in_progress",
          },
        }),
      ),
      sse_event(
        "response.output_text.delta",
        json!({
          "type": "response.output_text.delta",
          "id": "resp_2",
          "model": "gpt-4.1",
          "delta": "streaming",
        }),
      ),
      sse_done(),
    ]
    .concat(),
  }))]);

  let mut seen = Vec::new();
  let result = dispatch_stream_events_with(
    &client,
    &sample_backend_config_with_header(false),
    ChatProtocol::OpenaiResponses,
    &sample_request(),
    |event| {
      seen.push(event.clone());
      Err(BackendError::Transport {
        message: "stop_after_first_event".to_string(),
        context: None,
      })
    },
  );

  assert!(matches!(result, Err(BackendError::Transport { message: reason, .. }) if reason == "stop_after_first_event"));
  assert_eq!(seen.len(), 1);
}

#[test]
fn should_dispatch_stream_encoded_with_incrementally() {
  let client = MockHttpClient::with_stream_responses(vec![MockHttpResponse::Stream(Ok(HttpStreamResponse {
    status: 200,
    body: [
      sse_event(
        "message_start",
        json!({
          "type": "message_start",
          "message": {
            "id": "msg_22",
            "model": "claude-sonnet-4-5-20250929",
            "usage": { "input_tokens": 4, "output_tokens": 0 },
          },
        }),
      ),
      sse_event(
        "content_block_delta",
        json!({
          "type": "content_block_delta",
          "index": 0,
          "delta": { "type": "text_delta", "text": "Hi" },
        }),
      ),
      sse_event(
        "message_delta",
        json!({
          "type": "message_delta",
          "delta": { "stop_reason": "end_turn" },
          "usage": { "input_tokens": 4, "output_tokens": 2 },
        }),
      ),
      sse_event("message_stop", json!({ "type": "message_stop" })),
      sse_done(),
    ]
    .concat(),
  }))]);

  let mut chunks = Vec::new();
  dispatch_stream_encoded_with(
    &client,
    &sample_backend_config_with_header(false),
    ChatProtocol::AnthropicMessages,
    StreamEncodingTarget::OpenaiResponses,
    &sample_request(),
    |chunk| {
      chunks.push(chunk.to_string());
      Ok(())
    },
  )
  .unwrap();

  assert!(!chunks.is_empty());
  assert!(chunks.iter().any(|chunk| chunk.contains("event: response.created")));
  assert!(chunks.iter().any(|chunk| chunk.contains("event: response.completed")));
  assert!(chunks.iter().any(|chunk| chunk.contains("data: [DONE]")));
  assert!(chunks.len() >= 3);
}

#[test]
fn should_dispatch_anthropic_request() {
  use crate::{
    backend::{ApiShape, BackendProvider},
    core::default_model_registry_variants,
    router::{ExecutableRequest, dispatch_prepared_route},
    target::{BackendCredential, BackendOperation, EgressPolicy, prepare_backend_target},
  };
  for (preset, base_url) in [
    (BackendProvider::Anthropic, "https://api.example.com"),
    (BackendProvider::Anthropic, "https://openrouter.ai/api/v1"),
    (BackendProvider::Openrouter, "https://api.example.com"),
    (BackendProvider::Openrouter, "https://openrouter.ai/api/v1"),
  ] {
    let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
      status: 200,
      body: json!({
        "id": "msg_1",
        "model": "claude-sonnet-4-5-20250929",
        "role": "assistant",
        "content": [
          { "type": "thinking", "thinking": "analyzing" },
          { "type": "text", "text": "Done" }
        ],
        "stop_reason": "end_turn",
        "usage": {
          "input_tokens": 9,
          "output_tokens": 3,
          "cache_read_input_tokens": 2,
          "cache_creation_input_tokens": 0
        }
      }),
    }))]);

    let variant = default_model_registry_variants()
      .into_iter()
      .find(|variant| {
        preset.matches_registry_backend(&variant.backend_kind) && variant.matches_model("claude-sonnet-4-6")
      })
      .unwrap();
    let route = variant
      .operation_routes(BackendOperation::Chat)
      .unwrap()
      .into_iter()
      .find(|route| route.request_layer.api_shape() == ApiShape::Anthropic)
      .unwrap();
    let target = prepare_backend_target(
      route.request_layer,
      BackendOperation::Chat,
      route.wire_model,
      base_url,
      None,
      EgressPolicy::PublicOnly,
    )
    .unwrap();
    let mut route = target
      .bind(
        BackendCredential::new("token-1".into()),
        ExecutableRequest::Chat(sample_request()),
      )
      .unwrap();
    route.config.headers.insert("x-test-header".into(), "1".into());
    let response = dispatch_prepared_route(&client, &route).unwrap();
    let crate::router::ExecutableResponse::Chat(response) = response else {
      panic!("chat response");
    };
    assert_eq!(response.id, "msg_1");

    let requests = client.requests();
    let path = if preset == BackendProvider::Openrouter {
      "/messages"
    } else {
      "/v1/messages"
    };
    assert_eq!(requests[0].url, format!("{base_url}{path}"));
    assert_eq!(
      requests[0].body["model"],
      if preset == BackendProvider::Openrouter {
        "anthropic/claude-sonnet-4.6"
      } else {
        "claude-sonnet-4-6"
      }
    );
    assert_eq!(requests[0].body["stream"], Value::Bool(false));
    if preset == BackendProvider::Openrouter {
      assert_eq!(requests[0].body["provider"]["require_parameters"], true);
    } else {
      assert!(requests[0].body.get("provider").is_none());
    }

    let mut expected = vec![
      ("accept".to_string(), "application/json".to_string()),
      ("anthropic-version".to_string(), "2023-06-01".to_string()),
      ("content-type".to_string(), "application/json".to_string()),
      if preset == BackendProvider::Openrouter {
        ("authorization".to_string(), "Bearer token-1".to_string())
      } else {
        ("x-api-key".to_string(), "token-1".to_string())
      },
      ("x-test-header".to_string(), "1".to_string()),
    ];
    expected.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(requests[0].headers, expected);
  }
}

#[test]
fn should_apply_anthropic_request_defaults_in_dispatch() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "id": "msg_2",
      "model": "claude-sonnet-4-5-20250929",
      "role": "assistant",
      "content": [{ "type": "text", "text": "ok" }],
      "stop_reason": "end_turn",
      "usage": { "input_tokens": 1, "output_tokens": 1 }
    }),
  }))]);

  let mut request = sample_request();
  request.model = "claude-sonnet-4-5-20250929".to_string();
  request.max_tokens = None;
  request.temperature = Some(0.4);

  dispatch_request(
    &client,
    &sample_backend_config_with_header(false),
    ChatProtocol::AnthropicMessages,
    &request,
  )
  .unwrap();
  let requests = client.requests();
  assert_eq!(requests[0].body["max_tokens"], 4096);
  assert_eq!(requests[0].body["temperature"], 0.4);
}

#[test]
fn should_dispatch_vertex_anthropic_request() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
    status: 200,
    body: json!({
      "id": "msg_vrtx_1",
      "model": "claude-sonnet-4-5@20250929",
      "role": "assistant",
      "content": [{ "type": "text", "text": "ok" }],
      "stop_reason": "end_turn",
      "usage": { "input_tokens": 1, "output_tokens": 1 }
    }),
  }))]);

  let mut config = sample_backend_config_with_header(false);
  config.base_url =
    "https://us-east5-aiplatform.googleapis.com/v1/projects/p1/locations/us-east5/publishers/anthropic".to_string();
  config.request_layer = Some(BackendRequestLayer::VertexAnthropic);

  let mut request = sample_request();
  request.model = "claude-sonnet-4-5@20250929".to_string();

  dispatch_request(&client, &config, ChatProtocol::AnthropicMessages, &request).unwrap();
  let requests = client.requests();

  assert_eq!(
    requests[0].url,
    "https://us-east5-aiplatform.googleapis.com/v1/projects/p1/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-5@20250929:rawPredict",
  );
  assert!(requests[0].body.get("model").is_none());
  assert_eq!(requests[0].body["anthropic_version"], "vertex-2023-10-16");
  assert_eq!(
    requests[0].headers,
    vec![
      ("accept".to_string(), "application/json".to_string()),
      ("authorization".to_string(), "Bearer token-1".to_string()),
      ("content-type".to_string(), "application/json".to_string()),
      ("x-test-header".to_string(), "1".to_string()),
    ]
  );
}

#[test]
fn should_dispatch_vertex_anthropic_stream() {
  let client = MockHttpClient::with_stream_responses(vec![MockHttpResponse::Stream(Ok(HttpStreamResponse {
    status: 200,
    body: [
      sse_event(
        "message_start",
        json!({
          "type": "message_start",
          "message": {
            "id": "msg_vrtx_2",
            "model": "claude-sonnet-4-5@20250929",
            "usage": { "input_tokens": 8, "output_tokens": 0 },
          },
        }),
      ),
      sse_event(
        "content_block_delta",
        json!({
          "type": "content_block_delta",
          "index": 0,
          "delta": { "type": "text_delta", "text": "Hi" },
        }),
      ),
      sse_event(
        "message_delta",
        json!({
          "type": "message_delta",
          "delta": { "stop_reason": "end_turn" },
          "usage": { "input_tokens": 8, "output_tokens": 2 },
        }),
      ),
      sse_event("message_stop", json!({ "type": "message_stop" })),
      sse_done(),
    ]
    .concat(),
  }))]);

  let mut config = sample_backend_config_with_header(false);
  config.base_url =
    "https://us-east5-aiplatform.googleapis.com/v1/projects/p1/locations/us-east5/publishers/anthropic".to_string();
  config.request_layer = Some(BackendRequestLayer::VertexAnthropic);

  let mut request = sample_request();
  request.model = "claude-sonnet-4-5@20250929".to_string();

  let events = collect_stream_events(&client, &config, ChatProtocol::AnthropicMessages, &request).unwrap();
  assert!(events.iter().any(|event| matches!(event, StreamEvent::Done { .. })));

  let requests = client.requests();
  assert_eq!(
    requests[0].url,
    "https://us-east5-aiplatform.googleapis.com/v1/projects/p1/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-5@20250929:streamRawPredict",
  );
  assert_eq!(requests[0].body["stream"], Value::Bool(true));
  assert_eq!(requests[0].body["anthropic_version"], "vertex-2023-10-16");
}

#[test]
fn should_dispatch_gemini_vertex_stream() {
  let body = [
    format!(
      "data: {}\n\n",
      serde_json::to_string(&json!({
        "responseId": "gem_stream_1",
        "modelVersion": "gemini-2.5-flash-001",
        "candidates": [{
          "content": {
            "parts": [{ "text": "Hel" }]
          }
        }]
      }))
      .unwrap()
    ),
    format!(
      "data: {}\n\n",
      serde_json::to_string(&json!({
        "responseId": "gem_stream_1",
        "modelVersion": "gemini-2.5-flash-001",
        "candidates": [{
          "content": {
            "parts": [
              { "text": "Hello" },
              { "functionCall": { "name": "doc_read", "args": { "docId": "a1" } } }
            ]
          },
          "finishReason": "FINISH_REASON_STOP"
        }],
        "usageMetadata": {
          "promptTokenCount": 8,
          "candidatesTokenCount": 2,
          "totalTokenCount": 10
        }
      }))
      .unwrap()
    ),
    "data: [DONE]\n\n".to_string(),
  ]
  .concat();

  let client = MockHttpClient::with_stream_responses(vec![MockHttpResponse::Stream(Ok(HttpStreamResponse {
    status: 200,
    body,
  }))]);

  let mut config = sample_backend_config_with_header(false);
  config.base_url =
    "https://us-central1-aiplatform.googleapis.com/v1/projects/p1/locations/us-central1/publishers/google".to_string();
  config.request_layer = Some(BackendRequestLayer::GeminiVertex);

  let mut request = sample_request();
  request.model = "gemini-2.5-flash".to_string();

  let events = collect_stream_events(&client, &config, ChatProtocol::GeminiGenerateContent, &request).unwrap();
  assert!(
    events
      .iter()
      .any(|event| matches!(event, StreamEvent::TextDelta { .. }))
  );
  assert!(events.iter().any(
    |event| matches!(event, StreamEvent::ToolCall { call_id, name, .. } if call_id == "doc_read_1" && name == "doc_read")
  ));
  assert!(
    events
      .iter()
      .any(|event| matches!(event, StreamEvent::Done { finish_reason: Some(reason), .. } if reason == "tool_calls"))
  );

  let requests = client.requests();
  assert_eq!(
    requests[0].url,
    "https://us-central1-aiplatform.googleapis.com/v1/projects/p1/locations/us-central1/publishers/google/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
  );
  assert!(requests[0].body.get("model").is_none());
  assert!(requests[0].body.get("stream").is_none());
  assert_eq!(
    requests[0].headers,
    vec![
      ("accept".to_string(), "text/event-stream".to_string()),
      ("authorization".to_string(), "Bearer token-1".to_string()),
      ("content-type".to_string(), "application/json".to_string()),
      ("x-test-header".to_string(), "1".to_string()),
    ]
  );
}

#[test]
fn should_reject_incompatible_request_layer() {
  let client = MockHttpClient::default();
  let mut config = sample_backend_config(false);
  config.request_layer = Some(BackendRequestLayer::Responses);

  let result = dispatch_request(&client, &config, ChatProtocol::AnthropicMessages, &sample_request());
  assert!(matches!(result, Err(BackendError::InvalidConfig { .. })));
}

#[test]
fn should_surface_upstream_error() {
  let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Err(BackendError::UpstreamStatus {
    status: 500,
    body: "boom".to_string(),
  }))]);

  let result = dispatch_request(
    &client,
    &sample_backend_config_with_header(false),
    ChatProtocol::OpenaiChatCompletions,
    &sample_request(),
  );

  assert!(matches!(result, Err(BackendError::UpstreamStatus { status: 500, .. })));
}

#[test]
fn should_apply_same_reasoning_gating_to_chat_and_structured_dispatch() {
  use crate::core::ReasoningConfig;

  let default_only = Some(ReasoningConfig::default_only_effort("minimal").to_value());
  let explicit = Some(ReasoningConfig::explicit_effort("medium").to_value());

  // 1. Vertex Anthropic chat: Claude 5.x default_only lowers effort to low,
  //    Claude 4.x default_only suppresses thinking, explicit enables it,
  //    non-reasoning suppressed.
  for (model, reasoning, expected_thinking, expected_effort) in [
    (
      "claude-fable-5-2",
      default_only.clone(),
      Some(json!({ "type": "adaptive" })),
      Some("low"),
    ),
    (
      "claude-sonnet-5-5",
      default_only.clone(),
      Some(json!({ "type": "adaptive" })),
      Some("low"),
    ),
    ("claude-sonnet-4-6", default_only.clone(), None, None),
    (
      "claude-sonnet-4-6",
      explicit.clone(),
      Some(json!({ "type": "adaptive" })),
      Some("medium"),
    ),
    ("claude-3-5-haiku@20241022", explicit.clone(), None, None),
  ] {
    let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
      status: 200,
      body: json!({
        "id": "msg_gate",
        "model": model,
        "role": "assistant",
        "content": [{ "type": "text", "text": "ok" }],
        "stop_reason": "end_turn",
        "usage": { "input_tokens": 1, "output_tokens": 1 }
      }),
    }))]);
    let mut config = sample_backend_config(false);
    config.base_url =
      "https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5/publishers/anthropic".to_string();
    config.request_layer = Some(BackendRequestLayer::VertexAnthropic);
    let mut req = sample_request();
    req.model = model.to_string();
    req.include = None;
    req.reasoning = reasoning;

    dispatch_request(&client, &config, ChatProtocol::AnthropicMessages, &req).unwrap();
    let body = &client.requests()[0].body;
    assert_eq!(
      body.get("thinking").cloned(),
      expected_thinking,
      "vertex anthropic {model}"
    );
    assert_eq!(
      body
        .get("output_config")
        .and_then(|cfg| cfg.get("effort"))
        .and_then(Value::as_str),
      expected_effort,
      "vertex anthropic effort {model}"
    );
  }

  // 2. Gemini API & Vertex Structured + Chat parity
  for layer in [BackendRequestLayer::GeminiApi, BackendRequestLayer::GeminiVertex] {
    for (model, reasoning, expected_level) in [
      ("gemini-4-neon", default_only.clone(), Some("low")),
      ("gemini-4-carbon", default_only.clone(), Some("low")),
      ("gemini-4-hydrogen", default_only.clone(), Some("low")),
      ("gemini-2.0-flash", explicit.clone(), None),
      ("custom-gemini", default_only.clone(), None),
    ] {
      let ok_body = json!({
        "candidates": [{
          "content": { "role": "model", "parts": [{ "text": "{\"ok\":true}" }] },
          "finishReason": "STOP"
        }],
        "usageMetadata": { "promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2 }
      });
      let client = MockHttpClient::with_json_responses(vec![
        MockHttpResponse::Json(Ok(HttpResponse {
          status: 200,
          body: ok_body.clone(),
        })),
        MockHttpResponse::Json(Ok(HttpResponse {
          status: 200,
          body: ok_body,
        })),
      ]);
      let mut config = sample_backend_config(false);
      config.base_url = match layer {
        BackendRequestLayer::GeminiApi => "https://generativelanguage.googleapis.com/v1beta".to_string(),
        BackendRequestLayer::GeminiVertex => {
          "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/google".to_string()
        }
        _ => unreachable!(),
      };
      config.request_layer = Some(layer);

      let mut chat_req = sample_request();
      chat_req.model = model.to_string();
      chat_req.include = None;
      chat_req.reasoning = reasoning.clone();
      dispatch_request(&client, &config, ChatProtocol::GeminiGenerateContent, &chat_req).unwrap();

      let structured_req = StructuredRequest {
        model: model.to_string(),
        messages: chat_req.messages.clone(),
        schema: json!({ "type": "object", "properties": { "ok": { "type": "boolean" } } }),
        max_tokens: Some(64),
        temperature: None,
        reasoning,
        strict: Some(true),
        response_mime_type: Some("application/json".to_string()),
      };
      dispatch_structured_request(
        &client,
        &config,
        StructuredProtocol::GeminiGenerateContent,
        &structured_req,
      )
      .unwrap();

      let requests = client.requests();
      assert_eq!(requests.len(), 2);
      for (kind, req) in [("chat", &requests[0]), ("structured", &requests[1])] {
        let level = req
          .body
          .get("generationConfig")
          .and_then(|cfg| cfg.get("thinkingConfig"))
          .and_then(|cfg| cfg.get("thinkingLevel"))
          .and_then(Value::as_str);
        assert_eq!(level, expected_level, "{layer:?} {kind} {model}");
      }
    }
  }

  // 3. OpenAI Responses & ChatCompletions Structured + Chat parity
  for (chat_proto, struct_proto, layer) in [
    (
      ChatProtocol::OpenaiResponses,
      StructuredProtocol::OpenaiResponses,
      BackendRequestLayer::Responses,
    ),
    (
      ChatProtocol::OpenaiChatCompletions,
      StructuredProtocol::OpenaiChatCompletions,
      BackendRequestLayer::ChatCompletions,
    ),
  ] {
    for (model, reasoning, expected_effort) in [
      ("gpt-6.2-astra", default_only.clone(), Some("low")),
      ("gpt-6.2-sol", default_only.clone(), Some("low")),
      ("gpt-6-luna", default_only.clone(), Some("low")),
      ("gpt-4o", explicit.clone(), None),
      ("custom-openai-endpoint-model", default_only.clone(), None),
    ] {
      let ok_body = if chat_proto == ChatProtocol::OpenaiResponses {
        json!({
          "id": "resp_gate",
          "model": model,
          "status": "completed",
          "output": [{ "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "{\"ok\":true}" }] }],
          "usage": { "input_tokens": 1, "output_tokens": 1, "total_tokens": 2 }
        })
      } else {
        json!({
          "id": "chat_gate",
          "model": model,
          "choices": [{ "index": 0, "message": { "role": "assistant", "content": "{\"ok\":true}" }, "finish_reason": "stop" }],
          "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
        })
      };
      let client = MockHttpClient::with_json_responses(vec![
        MockHttpResponse::Json(Ok(HttpResponse {
          status: 200,
          body: ok_body.clone(),
        })),
        MockHttpResponse::Json(Ok(HttpResponse {
          status: 200,
          body: ok_body,
        })),
      ]);
      let mut config = sample_backend_config(false);
      config.base_url = "https://api.openai.com/v1".to_string();
      config.request_layer = Some(layer);

      let mut chat_req = sample_request();
      chat_req.model = model.to_string();
      chat_req.include = None;
      chat_req.reasoning = reasoning.clone();
      dispatch_request(&client, &config, chat_proto, &chat_req).unwrap();

      let structured_req = StructuredRequest {
        model: model.to_string(),
        messages: chat_req.messages.clone(),
        schema: json!({ "type": "object", "properties": { "ok": { "type": "boolean" } } }),
        max_tokens: Some(64),
        temperature: None,
        reasoning,
        strict: Some(true),
        response_mime_type: Some("application/json".to_string()),
      };
      dispatch_structured_request(&client, &config, struct_proto, &structured_req).unwrap();

      let requests = client.requests();
      assert_eq!(requests.len(), 2);
      for (kind, req) in [("chat", &requests[0]), ("structured", &requests[1])] {
        let actual = if chat_proto == ChatProtocol::OpenaiResponses {
          req
            .body
            .get("reasoning")
            .and_then(|value| value.get("effort"))
            .and_then(Value::as_str)
        } else {
          req.body.get("reasoning_effort").and_then(Value::as_str)
        };
        assert_eq!(actual, expected_effort, "{layer:?} {kind} {model}");
      }
    }
  }
}

mod pure_codec {
  use serde_json::{Value, json};

  use crate::{
    backend::{ChatProtocol, HttpRequest, IncrementalStreamParser, build_http_request},
    core::{CoreContent, CoreMessage, CoreRequest, CoreRole, ReasoningOrigin, StreamEvent},
    protocol::{gemini, openai},
    stream::SseFrameDecoder,
    test_support::{sample_backend_config_with_header, sample_request, sse_done, sse_event},
  };

  /// Decodes `raw` through the transport-free codec, feeding it in small
  /// chunks the way an async client would.
  fn decode(protocol: ChatProtocol, raw: &str) -> Vec<StreamEvent> {
    let mut frames = SseFrameDecoder::default();
    let mut parser = IncrementalStreamParser::new(&protocol);
    let mut events = Vec::new();
    let mut chunk = String::new();
    for character in raw.chars() {
      chunk.push(character);
      if chunk.len() >= 7 {
        for frame in frames.push_chunk(&chunk) {
          events.extend(parser.push_frame(frame).unwrap());
        }
        chunk.clear();
      }
    }
    for frame in frames.push_chunk(&chunk) {
      events.extend(parser.push_frame(frame).unwrap());
    }
    for frame in frames.finish() {
      events.extend(parser.push_frame(frame).unwrap());
    }
    events.extend(parser.finish());
    events
  }

  /// Rebuilds the assistant turn from stream events: a `ReasoningSignature`
  /// closes the pending reasoning text, or stands alone after the content it
  /// follows.
  fn assistant_message(events: &[StreamEvent]) -> CoreMessage {
    fn flush(content: &mut Vec<CoreContent>, reasoning: &mut String, text: &mut String) {
      if !reasoning.is_empty() {
        content.push(CoreContent::Reasoning {
          text: std::mem::take(reasoning),
          signature: None,
          id: None,
          redacted: false,
          origin: None,
        });
      }
      if !text.is_empty() {
        content.push(CoreContent::Text {
          text: std::mem::take(text),
        });
      }
    }

    // A call sits at its first event; its completion fills it in place, and a
    // signature right after a completion belongs to that call.
    let call_at = |content: &[CoreContent], id: &str| {
      content
        .iter()
        .position(|item| matches!(item, CoreContent::ToolCall { call_id, .. } if call_id == id))
    };
    let mut content = Vec::new();
    let mut reasoning = String::new();
    let mut text = String::new();
    let mut after_call: Option<String> = None;
    for event in events {
      let previous_call = after_call.take();
      match event {
        StreamEvent::ToolCallDelta { call_id, name, .. } => {
          if call_at(&content, call_id).is_none() {
            flush(&mut content, &mut reasoning, &mut text);
            content.push(CoreContent::ToolCall {
              call_id: call_id.clone(),
              name: name.clone().unwrap_or_default(),
              arguments: json!({}),
              thought: None,
            });
          }
        }
        StreamEvent::ReasoningDelta { text: delta } => {
          let mut none = String::new();
          flush(&mut content, &mut none, &mut text);
          reasoning.push_str(delta);
        }
        StreamEvent::TextDelta { text: delta } => {
          let mut none = String::new();
          flush(&mut content, &mut reasoning, &mut none);
          text.push_str(delta);
        }
        StreamEvent::ReasoningSignature {
          signature,
          id,
          redacted,
          origin,
        } => {
          let mut none = String::new();
          flush(&mut content, &mut none, &mut text);
          let block = CoreContent::Reasoning {
            text: std::mem::take(&mut reasoning),
            signature: signature.clone(),
            id: id.clone(),
            redacted: *redacted,
            origin: *origin,
          };
          match previous_call.and_then(|id| call_at(&content, &id)) {
            Some(position) => content.insert(position + 1, block),
            None => content.push(block),
          }
        }
        StreamEvent::ToolCall {
          call_id,
          name,
          arguments,
          thought,
        } => {
          let call = CoreContent::ToolCall {
            call_id: call_id.clone(),
            name: name.clone(),
            arguments: arguments.clone(),
            thought: thought.clone(),
          };
          match call_at(&content, call_id) {
            Some(position) => content[position] = call,
            None => {
              flush(&mut content, &mut reasoning, &mut text);
              content.push(call);
            }
          }
          after_call = Some(call_id.clone());
        }
        _ => {}
      }
    }
    flush(&mut content, &mut reasoning, &mut text);
    CoreMessage {
      role: CoreRole::Assistant,
      content,
    }
  }

  fn next_turn(assistant: CoreMessage) -> CoreRequest {
    let mut request = sample_request();
    let results = assistant
      .content
      .iter()
      .filter_map(|content| match content {
        CoreContent::ToolCall { call_id, .. } => Some(CoreContent::ToolResult {
          call_id: call_id.clone(),
          output: json!({ "ok": true }),
          is_error: None,
        }),
        _ => None,
      })
      .collect();
    request.messages.push(assistant);
    request.messages.push(CoreMessage {
      role: CoreRole::Tool,
      content: results,
    });
    request
  }

  fn json_body(request: &HttpRequest) -> &Value {
    request.body.as_json().expect("chat requests carry a JSON body")
  }

  fn assert_single_done(events: &[StreamEvent]) {
    assert_eq!(
      events
        .iter()
        .filter(|event| matches!(event, StreamEvent::Done { .. } | StreamEvent::Error { .. }))
        .count(),
      1,
      "{events:#?}"
    );
    assert!(matches!(events.last(), Some(StreamEvent::Done { .. })), "{events:#?}");
  }

  fn responses_stream() -> String {
    [
      sse_event(
        "response.created",
        json!({"type":"response.created","response":{"id":"resp_h","model":"vf","status":"in_progress"}}),
      ),
      sse_event(
        "response.output_item.added",
        json!({"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[]}}),
      ),
      sse_event(
        "response.reasoning_summary_text.delta",
        json!({"type":"response.reasoning_summary_text.delta","item_id":"rs_1","output_index":0,"summary_index":0,"delta":"plan step"}),
      ),
      sse_event(
        "response.output_item.done",
        json!({"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"plan step"}],"encrypted_content":"enc_1"}}),
      ),
      sse_event(
        "response.output_text.delta",
        json!({"type":"response.output_text.delta","item_id":"msg_1","output_index":1,"delta":"你好"}),
      ),
      sse_event(
        "response.output_item.added",
        json!({"type":"response.output_item.added","output_index":2,"item":{"type":"function_call","id":"fc_a","call_id":"call_a","name":"doc_read","arguments":""}}),
      ),
      sse_event(
        "response.output_item.added",
        json!({"type":"response.output_item.added","output_index":3,"item":{"type":"function_call","id":"fc_b","call_id":"call_b","name":"doc_write","arguments":""}}),
      ),
      sse_event(
        "response.function_call_arguments.delta",
        json!({"type":"response.function_call_arguments.delta","item_id":"fc_b","output_index":3,"delta":"{\"text\":\"hi\"}"}),
      ),
      sse_event(
        "response.function_call_arguments.delta",
        json!({"type":"response.function_call_arguments.delta","item_id":"fc_a","output_index":2,"delta":"{\"docId\":\"a1\"}"}),
      ),
      sse_event(
        "response.function_call_arguments.done",
        json!({"type":"response.function_call_arguments.done","item_id":"fc_a","output_index":2,"arguments":"{\"docId\":\"a1\"}"}),
      ),
      sse_event(
        "response.function_call_arguments.done",
        json!({"type":"response.function_call_arguments.done","item_id":"fc_b","output_index":3,"arguments":"{\"text\":\"hi\"}"}),
      ),
      sse_event(
        "response.completed",
        json!({"type":"response.completed","response":{"id":"resp_h","model":"vf","status":"completed","usage":{"input_tokens":4,"output_tokens":6,"total_tokens":10}}}),
      ),
    ]
    .concat()
  }

  #[test]
  fn build_http_request_and_incremental_parser_work_without_a_transport() {
    let config = sample_backend_config_with_header(false);
    let request = build_http_request(&config, &ChatProtocol::OpenaiResponses, &sample_request(), true).unwrap();
    assert!(request.url.ends_with("/responses"), "{}", request.url);
    assert!(
      request
        .headers
        .iter()
        .any(|(key, value)| key == "accept" && value == "text/event-stream")
    );
    assert!(
      request
        .headers
        .iter()
        .any(|(key, value)| key == "authorization" && value == "Bearer token-1")
    );
    assert_eq!(request.timeout_ms, Some(10_000));
    let body = json_body(&request);
    assert_eq!(body["stream"], Value::Bool(true));
    assert_eq!(body["model"], "gpt-4.1");
    assert!(body["input"].is_array());

    let events = decode(ChatProtocol::OpenaiResponses, &responses_stream());
    assert!(matches!(events.first(), Some(StreamEvent::MessageStart { id: Some(id), .. }) if id == "resp_h"));
    assert!(
      events
        .iter()
        .any(|event| matches!(event, StreamEvent::TextDelta { text } if text == "你好"))
    );
    assert_eq!(
      events
        .iter()
        .filter(|event| matches!(event, StreamEvent::ToolCall { .. }))
        .count(),
      2
    );
    assert!(events.iter().all(|event| !matches!(
      event,
      StreamEvent::ToolCallDelta { call_id, .. } | StreamEvent::ToolCall { call_id, .. } if call_id == "call_0"
    )));
    assert_single_done(&events);

    // A stream cut before `response.completed` is never reported as done.
    let stream = responses_stream();
    let cut = stream.find("event: response.function_call_arguments.done").unwrap();
    let truncated = decode(ChatProtocol::OpenaiResponses, &stream[..cut]);
    assert!(
      truncated
        .iter()
        .all(|event| !matches!(event, StreamEvent::ToolCall { .. } | StreamEvent::Done { .. }))
    );
    assert!(
      matches!(truncated.last(), Some(StreamEvent::Error { code: Some(code), .. }) if code == "unexpected_eof"),
      "{truncated:#?}"
    );
  }

  #[test]
  fn openai_responses_encrypted_reasoning_round_trips_into_the_next_request() {
    let events = decode(ChatProtocol::OpenaiResponses, &responses_stream());
    assert_single_done(&events);
    let assistant = assistant_message(&events);
    assert!(matches!(
      assistant.content.first(),
      Some(CoreContent::Reasoning {
        text,
        signature: Some(signature),
        id: Some(id),
        redacted: false,
        origin: Some(ReasoningOrigin::OpenaiResponses),
      }) if text == "plan step" && signature == "enc_1" && id == "rs_1"
    ));

    let config = sample_backend_config_with_header(false);
    let request = build_http_request(&config, &ChatProtocol::OpenaiResponses, &next_turn(assistant), true).unwrap();
    let input = json_body(&request)["input"].as_array().unwrap().clone();
    let reasoning = input
      .iter()
      .position(|item| item["type"] == "reasoning")
      .expect("reasoning item is replayed");
    assert_eq!(
      input[reasoning],
      json!({
        "type": "reasoning",
        "id": "rs_1",
        "summary": [{ "type": "summary_text", "text": "plan step" }],
        "encrypted_content": "enc_1",
      })
    );
    let first_call = input.iter().position(|item| item["type"] == "function_call").unwrap();
    assert!(reasoning < first_call);
    let call_ids: Vec<_> = input
      .iter()
      .filter(|item| item["type"] == "function_call")
      .map(|item| item["call_id"].as_str().unwrap())
      .collect();
    assert_eq!(call_ids.len(), 2);
    assert!(call_ids.contains(&"call_a") && call_ids.contains(&"call_b"));

    // The non-streaming decoder keeps the same continuation state.
    let response = openai::responses::response::decode(&json!({
      "id": "resp_n",
      "model": "vf",
      "status": "completed",
      "output": [
        { "type": "reasoning", "id": "rs_9", "summary": [], "encrypted_content": "enc_9" },
        { "type": "function_call", "id": "fc_9", "call_id": "call_9", "name": "doc_read", "arguments": "{}" }
      ]
    }))
    .unwrap();
    let request = build_http_request(
      &config,
      &ChatProtocol::OpenaiResponses,
      &next_turn(response.message),
      false,
    )
    .unwrap();
    assert!(
      json_body(&request)["input"]
        .as_array()
        .unwrap()
        .contains(&json!({ "type": "reasoning", "id": "rs_9", "summary": [], "encrypted_content": "enc_9" }))
    );
  }

  #[test]
  fn anthropic_thinking_signature_and_redacted_thinking_round_trip_into_the_next_request() {
    let raw = [
      sse_event(
        "message_start",
        json!({"type":"message_start","message":{"id":"msg_s","model":"claude-sonnet-4-5","usage":{"input_tokens":4,"output_tokens":0}}}),
      ),
      sse_event(
        "content_block_start",
        json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}),
      ),
      sse_event(
        "content_block_delta",
        json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me "}}),
      ),
      sse_event(
        "content_block_delta",
        json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"think"}}),
      ),
      sse_event(
        "content_block_delta",
        json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_a"}}),
      ),
      sse_event("content_block_stop", json!({"type":"content_block_stop","index":0})),
      sse_event(
        "content_block_start",
        json!({"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"redacted_blob"}}),
      ),
      sse_event("content_block_stop", json!({"type":"content_block_stop","index":1})),
      sse_event(
        "content_block_start",
        json!({"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"doc_read","input":{}}}),
      ),
      sse_event(
        "content_block_delta",
        json!({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"docId\":\"a1\"}"}}),
      ),
      sse_event("content_block_stop", json!({"type":"content_block_stop","index":2})),
      sse_event(
        "message_delta",
        json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}),
      ),
      sse_event("message_stop", json!({"type":"message_stop"})),
    ]
    .concat();
    let events = decode(ChatProtocol::AnthropicMessages, &raw);
    assert_single_done(&events);

    let config = sample_backend_config_with_header(false);
    let request = build_http_request(
      &config,
      &ChatProtocol::AnthropicMessages,
      &next_turn(assistant_message(&events)),
      true,
    )
    .unwrap();
    let assistant = json_body(&request)["messages"]
      .as_array()
      .unwrap()
      .iter()
      .find(|message| message["role"] == "assistant")
      .cloned()
      .unwrap();
    assert_eq!(
      assistant["content"],
      json!([
        { "type": "thinking", "thinking": "Let me think", "signature": "sig_a" },
        { "type": "redacted_thinking", "data": "redacted_blob" },
        { "type": "tool_use", "id": "toolu_1", "name": "doc_read", "input": { "docId": "a1" } },
      ])
    );
  }

  #[test]
  fn gemini_thought_signature_round_trips_onto_its_function_call_part() {
    let raw = [
      format!(
        "data: {}\n\n",
        json!({"responseId":"gem_s","modelVersion":"gemini-2.5-flash","candidates":[{"content":{"role":"model","parts":[{"text":"plan","thought":true}]}}]})
      ),
      format!(
        "data: {}\n\n",
        json!({"responseId":"gem_s","modelVersion":"gemini-2.5-flash","candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"doc_read","args":{"docId":"a1"}},"thoughtSignature":"gsig_1"},{"functionCall":{"name":"doc_write","args":{"text":"hi"}}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":4,"candidatesTokenCount":3,"totalTokenCount":7}})
      ),
    ]
    .concat();
    let events = decode(ChatProtocol::GeminiGenerateContent, &raw);
    assert_single_done(&events);

    let expected_parts = json!([
      { "text": "plan", "thought": true },
      { "functionCall": { "name": "doc_read", "args": { "docId": "a1" } }, "thoughtSignature": "gsig_1" },
      { "functionCall": { "name": "doc_write", "args": { "text": "hi" } } },
    ]);
    let config = sample_backend_config_with_header(false);
    let request = build_http_request(
      &config,
      &ChatProtocol::GeminiGenerateContent,
      &next_turn(assistant_message(&events)),
      true,
    )
    .unwrap();
    let model_parts = |request: &HttpRequest| {
      json_body(request)["contents"]
        .as_array()
        .unwrap()
        .iter()
        .find(|content| content["role"] == "model")
        .map(|content| content["parts"].clone())
        .unwrap()
    };
    assert_eq!(model_parts(&request), expected_parts);

    // The non-streaming decoder places the signature the same way.
    let response = gemini::response::decode(&json!({
      "responseId": "gem_n",
      "modelVersion": "gemini-2.5-flash",
      "candidates": [{
        "content": { "role": "model", "parts": expected_parts },
        "finishReason": "STOP"
      }]
    }))
    .unwrap();
    assert!(matches!(
      response.message.content.get(2),
      Some(CoreContent::Reasoning { text, signature: Some(signature), .. }) if text.is_empty() && signature == "gsig_1"
    ));
    let request = build_http_request(
      &config,
      &ChatProtocol::GeminiGenerateContent,
      &next_turn(response.message),
      false,
    )
    .unwrap();
    assert_eq!(model_parts(&request), expected_parts);
  }

  #[test]
  fn sse_done_still_terminates_streams_without_protocol_terminal_events() {
    let raw = [
      format!(
        "data: {}\n\n",
        json!({"id":"chat_d","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]})
      ),
      sse_done(),
    ]
    .concat();
    let events = decode(ChatProtocol::OpenaiChatCompletions, &raw);
    assert_single_done(&events);
  }

  fn reasoning(text: &str, signature: &str, id: Option<&str>, origin: ReasoningOrigin) -> CoreContent {
    CoreContent::Reasoning {
      text: text.to_string(),
      signature: Some(signature.to_string()),
      id: id.map(ToString::to_string),
      redacted: false,
      origin: Some(origin),
    }
  }

  #[test]
  fn reasoning_state_is_only_replayed_to_the_protocol_that_produced_it() {
    let assistant = CoreMessage {
      role: CoreRole::Assistant,
      content: vec![
        reasoning("anthropic thought", "SIG_ANTHROPIC", None, ReasoningOrigin::Anthropic),
        CoreContent::Reasoning {
          text: String::new(),
          signature: Some("SIG_REDACTED".to_string()),
          id: None,
          redacted: true,
          origin: Some(ReasoningOrigin::Anthropic),
        },
        reasoning(
          "responses summary",
          "SIG_RESPONSES",
          Some("rs_x"),
          ReasoningOrigin::OpenaiResponses,
        ),
        reasoning(
          "gemini thought",
          "SIG_GEMINI_THOUGHT",
          None,
          ReasoningOrigin::GeminiThought,
        ),
        CoreContent::ToolCall {
          call_id: "call_x".to_string(),
          name: "doc_read".to_string(),
          arguments: json!({ "docId": "a1" }),
          thought: None,
        },
        reasoning("", "SIG_GEMINI_PART", None, ReasoningOrigin::GeminiPartSignature),
        CoreContent::Reasoning {
          text: "unsigned".to_string(),
          signature: None,
          id: None,
          redacted: false,
          origin: None,
        },
      ],
    };
    let request = next_turn(assistant);
    let config = sample_backend_config_with_header(false);
    let encode = |protocol: ChatProtocol| {
      let request = build_http_request(&config, &protocol, &request, false).unwrap();
      json_body(&request).to_string()
    };

    let anthropic_body = encode(ChatProtocol::AnthropicMessages);
    for (marker, expected) in [
      ("SIG_ANTHROPIC", true),
      ("SIG_REDACTED", true),
      ("SIG_RESPONSES", false),
      ("SIG_GEMINI_THOUGHT", false),
      ("SIG_GEMINI_PART", false),
      ("unsigned", false),
    ] {
      assert_eq!(
        anthropic_body.contains(marker),
        expected,
        "anthropic {marker}: {anthropic_body}"
      );
    }

    let responses_body = encode(ChatProtocol::OpenaiResponses);
    for (marker, expected) in [
      ("SIG_RESPONSES", true),
      ("rs_x", true),
      ("SIG_ANTHROPIC", false),
      ("SIG_REDACTED", false),
      ("SIG_GEMINI_THOUGHT", false),
      ("SIG_GEMINI_PART", false),
    ] {
      assert_eq!(
        responses_body.contains(marker),
        expected,
        "responses {marker}: {responses_body}"
      );
    }

    let gemini_body = encode(ChatProtocol::GeminiGenerateContent);
    for (marker, expected) in [
      ("SIG_GEMINI_THOUGHT", true),
      ("SIG_GEMINI_PART", true),
      ("SIG_ANTHROPIC", false),
      ("SIG_REDACTED", false),
      ("SIG_RESPONSES", false),
    ] {
      assert_eq!(gemini_body.contains(marker), expected, "gemini {marker}: {gemini_body}");
    }

    // Foreign reasoning text survives as plain Gemini thoughts, never as
    // signatures; the Gemini part signature lands on its function call.
    let request = build_http_request(&config, &ChatProtocol::GeminiGenerateContent, &request, false).unwrap();
    let parts = json_body(&request)["contents"]
      .as_array()
      .unwrap()
      .iter()
      .find(|content| content["role"] == "model")
      .map(|content| content["parts"].clone())
      .unwrap();
    assert_eq!(
      parts,
      json!([
        { "text": "anthropic thought", "thought": true },
        { "text": "responses summary", "thought": true },
        { "text": "gemini thought", "thought": true, "thoughtSignature": "SIG_GEMINI_THOUGHT" },
        { "functionCall": { "name": "doc_read", "args": { "docId": "a1" } }, "thoughtSignature": "SIG_GEMINI_PART" },
        { "text": "unsigned", "thought": true },
      ])
    );
  }

  #[test]
  fn gemini_empty_signed_thought_part_is_not_merged_into_its_neighbour() {
    let parts = json!([
      { "text": "", "thought": true, "thoughtSignature": "sig_empty" },
      { "functionCall": { "name": "doc_read", "args": { "docId": "a1" } } },
      { "text": "" , "thoughtSignature": "sig_tail" },
    ]);
    let response = gemini::response::decode(&json!({
      "responseId": "gem_e",
      "modelVersion": "gemini-2.5-flash",
      "candidates": [{ "content": { "role": "model", "parts": parts }, "finishReason": "STOP" }]
    }))
    .unwrap();
    assert!(matches!(
      response.message.content.first(),
      Some(CoreContent::Reasoning { text, origin: Some(ReasoningOrigin::GeminiThought), .. }) if text.is_empty()
    ));

    let config = sample_backend_config_with_header(false);
    let request = build_http_request(
      &config,
      &ChatProtocol::GeminiGenerateContent,
      &next_turn(response.message),
      false,
    )
    .unwrap();
    let encoded = json_body(&request)["contents"]
      .as_array()
      .unwrap()
      .iter()
      .find(|content| content["role"] == "model")
      .map(|content| content["parts"].clone())
      .unwrap();
    assert_eq!(encoded, parts);
  }

  #[test]
  fn responses_multi_part_summary_and_id_only_items_are_kept() {
    let response = openai::responses::response::decode(&json!({
      "id": "resp_m",
      "model": "vf",
      "status": "completed",
      "output": [
        { "type": "reasoning", "id": "rs_multi", "summary": [
          { "type": "summary_text", "text": "first" },
          { "type": "summary_text", "text": "second" }
        ], "encrypted_content": "enc_multi" },
        { "type": "reasoning", "id": "rs_id_only", "summary": [] },
        { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "ok" }] }
      ]
    }))
    .unwrap();
    let reasoning: Vec<_> = response
      .message
      .content
      .iter()
      .filter_map(|content| match content {
        CoreContent::Reasoning { text, id, .. } => Some((text.as_str(), id.as_deref())),
        _ => None,
      })
      .collect();
    assert_eq!(
      reasoning,
      vec![("first\n\nsecond", Some("rs_multi")), ("", Some("rs_id_only"))]
    );

    let config = sample_backend_config_with_header(false);
    let request = build_http_request(
      &config,
      &ChatProtocol::OpenaiResponses,
      &next_turn(response.message),
      false,
    )
    .unwrap();
    let input = json_body(&request)["input"].as_array().unwrap().clone();
    assert!(input.contains(&json!({
      "type": "reasoning",
      "id": "rs_multi",
      "summary": [{ "type": "summary_text", "text": "first\n\nsecond" }],
      "encrypted_content": "enc_multi",
    })));
    assert!(input.contains(&json!({ "type": "reasoning", "id": "rs_id_only", "summary": [] })));
  }

  #[test]
  fn gemini_trailing_part_signatures_round_trip_onto_their_function_calls() {
    let raw = [
      json!({"responseId":"gem_t","candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"doc_read","args":{"docId":"a1"}}}]}}]}),
      json!({"responseId":"gem_t","candidates":[{"content":{"role":"model","parts":[{"thoughtSignature":"sig_a"}]}}]}),
      json!({"responseId":"gem_t","candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"doc_write","args":{"text":"hi"}}},{"text":"","thoughtSignature":"sig_b"}]},"finishReason":"STOP"}]}),
    ]
    .iter()
    .map(|frame| format!("data: {frame}\n\n"))
    .collect::<String>();
    let events = decode(ChatProtocol::GeminiGenerateContent, &raw);
    assert_single_done(&events);

    let config = sample_backend_config_with_header(false);
    let request = build_http_request(
      &config,
      &ChatProtocol::GeminiGenerateContent,
      &next_turn(assistant_message(&events)),
      false,
    )
    .unwrap();
    let parts = json_body(&request)["contents"]
      .as_array()
      .unwrap()
      .iter()
      .find(|content| content["role"] == "model")
      .map(|content| content["parts"].clone())
      .unwrap();
    assert_eq!(
      parts,
      json!([
        { "functionCall": { "name": "doc_read", "args": { "docId": "a1" } }, "thoughtSignature": "sig_a" },
        { "functionCall": { "name": "doc_write", "args": { "text": "hi" } }, "thoughtSignature": "sig_b" },
      ])
    );
  }
}

#[test]
fn should_gate_default_only_reasoning_by_official_vs_custom_endpoint_via_prepared_routes() {
  use crate::{
    core::ReasoningConfig,
    router::{ExecutableRequest, dispatch_prepared_route, dispatch_prepared_stream},
    target::{BackendCredential, BackendOperation, EgressPolicy, prepare_backend_target},
  };

  let default_only = Some(ReasoningConfig::default_only_effort("minimal").to_value());
  let explicit = Some(ReasoningConfig::explicit_effort("medium").to_value());

  fn ok_response(layer: BackendRequestLayer, model: &str) -> Value {
    match layer {
      BackendRequestLayer::Responses | BackendRequestLayer::OpenrouterResponses => json!({
        "id": "resp_ep",
        "model": model,
        "status": "completed",
        "output": [{
          "type": "message",
          "role": "assistant",
          "content": [{ "type": "output_text", "text": "{\"ok\":true}" }]
        }],
        "usage": { "input_tokens": 1, "output_tokens": 1, "total_tokens": 2 }
      }),
      BackendRequestLayer::ChatCompletions | BackendRequestLayer::OpenrouterChatCompletions => json!({
        "id": "chat_ep",
        "model": model,
        "choices": [{
          "index": 0,
          "message": { "role": "assistant", "content": "{\"ok\":true}" },
          "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
      }),
      BackendRequestLayer::Anthropic
      | BackendRequestLayer::VertexAnthropic
      | BackendRequestLayer::OpenrouterAnthropic => json!({
        "id": "msg_ep",
        "model": model,
        "role": "assistant",
        "content": [{ "type": "text", "text": "ok" }],
        "stop_reason": "end_turn",
        "usage": { "input_tokens": 1, "output_tokens": 1 }
      }),
      BackendRequestLayer::GeminiApi | BackendRequestLayer::GeminiVertex => json!({
        "candidates": [{
          "content": { "role": "model", "parts": [{ "text": "{\"ok\":true}" }] },
          "finishReason": "STOP"
        }],
        "usageMetadata": { "promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2 }
      }),
      _ => unreachable!(),
    }
  }

  fn extract_reasoning_signal(layer: BackendRequestLayer, body: &HttpBody) -> Option<String> {
    match layer {
      BackendRequestLayer::Responses | BackendRequestLayer::OpenrouterResponses => body
        .get("reasoning")
        .and_then(|v| v.get("effort"))
        .and_then(Value::as_str)
        .map(str::to_string),
      BackendRequestLayer::ChatCompletions | BackendRequestLayer::OpenrouterChatCompletions => {
        body.get("reasoning_effort").and_then(Value::as_str).map(str::to_string)
      }
      BackendRequestLayer::Anthropic
      | BackendRequestLayer::VertexAnthropic
      | BackendRequestLayer::OpenrouterAnthropic => body
        .get("output_config")
        .and_then(|v| v.get("effort"))
        .and_then(Value::as_str)
        .map(str::to_string),
      BackendRequestLayer::GeminiApi | BackendRequestLayer::GeminiVertex => body
        .get("generationConfig")
        .and_then(|v| v.get("thinkingConfig"))
        .and_then(|v| v.get("thinkingLevel"))
        .and_then(Value::as_str)
        .map(str::to_string),
      _ => unreachable!(),
    }
  }

  struct Case {
    label: &'static str,
    layer: BackendRequestLayer,
    endpoint: &'static str,
    model: &'static str,
    supports_structured: bool,
    expected_default_only: Option<&'static str>,
    expected_explicit: Option<&'static str>,
  }

  let cases = [
    // Official endpoints retain DefaultOnly + Explicit
    Case {
      label: "official_openai_responses_gpt6_luna",
      layer: BackendRequestLayer::Responses,
      endpoint: "https://api.openai.com/v1",
      model: "gpt-6-luna",
      supports_structured: true,
      expected_default_only: Some("low"),
      expected_explicit: Some("medium"),
    },
    Case {
      label: "official_openai_chat_gpt5",
      layer: BackendRequestLayer::ChatCompletions,
      endpoint: "https://api.openai.com/v1",
      model: "gpt-5",
      supports_structured: true,
      expected_default_only: Some("minimal"),
      expected_explicit: Some("medium"),
    },
    Case {
      label: "official_gemini_api_hydrogen",
      layer: BackendRequestLayer::GeminiApi,
      endpoint: "https://generativelanguage.googleapis.com/v1beta",
      model: "gemini-4-hydrogen",
      supports_structured: true,
      expected_default_only: Some("low"),
      expected_explicit: Some("medium"),
    },
    Case {
      label: "official_gemini_vertex_hydrogen",
      layer: BackendRequestLayer::GeminiVertex,
      endpoint: "https://europe-west4-aiplatform.googleapis.com/v1/projects/p/locations/europe-west4/publishers/google",
      model: "gemini-4-hydrogen",
      supports_structured: true,
      expected_default_only: Some("low"),
      expected_explicit: Some("medium"),
    },
    Case {
      label: "official_anthropic_sonnet_5_5",
      layer: BackendRequestLayer::Anthropic,
      endpoint: "https://api.anthropic.com",
      model: "claude-sonnet-5-5",
      supports_structured: false,
      expected_default_only: Some("low"),
      expected_explicit: Some("medium"),
    },
    Case {
      label: "official_vertex_anthropic_sonnet_5_5",
      layer: BackendRequestLayer::VertexAnthropic,
      endpoint: "https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5/publishers/anthropic",
      model: "claude-sonnet-5-5",
      supports_structured: false,
      expected_default_only: Some("low"),
      expected_explicit: Some("medium"),
    },
    Case {
      label: "official_openrouter_responses_gpt6_luna",
      layer: BackendRequestLayer::OpenrouterResponses,
      endpoint: "https://openrouter.ai/api/v1",
      model: "openai/gpt-6-luna",
      supports_structured: true,
      expected_default_only: Some("low"),
      expected_explicit: Some("medium"),
    },
    Case {
      label: "official_openrouter_chat_claude_sonnet_5_5",
      layer: BackendRequestLayer::OpenrouterChatCompletions,
      endpoint: "https://openrouter.ai/api/v1",
      model: "anthropic/claude-sonnet-5.5",
      supports_structured: true,
      expected_default_only: Some("minimal"),
      expected_explicit: Some("medium"),
    },
    // Custom third-party endpoints suppress DefaultOnly, preserve Explicit
    Case {
      label: "custom_proxy_chat_completions_gpt5",
      layer: BackendRequestLayer::ChatCompletions,
      endpoint: "https://gateway.example/v1",
      model: "gpt-5",
      supports_structured: true,
      expected_default_only: None,
      expected_explicit: Some("medium"),
    },
    Case {
      label: "custom_proxy_responses_gpt6_luna",
      layer: BackendRequestLayer::Responses,
      endpoint: "https://gateway.example/v1",
      model: "gpt-6-luna",
      supports_structured: true,
      expected_default_only: None,
      expected_explicit: Some("medium"),
    },
    Case {
      label: "custom_local_chat_completions_gemini_hydrogen",
      layer: BackendRequestLayer::ChatCompletions,
      endpoint: "http://127.0.0.1:8080/v1",
      model: "gemini-4-hydrogen",
      supports_structured: true,
      expected_default_only: None,
      expected_explicit: Some("medium"),
    },
    Case {
      label: "custom_proxy_chat_completions_claude_sonnet_5_5",
      layer: BackendRequestLayer::ChatCompletions,
      endpoint: "https://gateway.example/v1",
      model: "claude-sonnet-5-5",
      supports_structured: true,
      expected_default_only: None,
      expected_explicit: Some("medium"),
    },
    Case {
      label: "custom_proxy_anthropic_claude_sonnet_5_5",
      layer: BackendRequestLayer::Anthropic,
      endpoint: "https://anthropic-proxy.example",
      model: "claude-sonnet-5-5",
      supports_structured: false,
      expected_default_only: None,
      expected_explicit: Some("medium"),
    },
    Case {
      label: "custom_proxy_gemini_hydrogen",
      layer: BackendRequestLayer::GeminiApi,
      endpoint: "https://gemini-proxy.example/v1beta",
      model: "gemini-4-hydrogen",
      supports_structured: true,
      expected_default_only: None,
      expected_explicit: Some("medium"),
    },
  ];

  for case in &cases {
    for (policy_name, reasoning, expected) in [
      ("default_only", &default_only, case.expected_default_only),
      ("explicit", &explicit, case.expected_explicit),
    ] {
      // Chat path via prepare_backend_target + dispatch_prepared_route
      let target = prepare_backend_target(
        case.layer,
        BackendOperation::Chat,
        case.model.to_string(),
        case.endpoint,
        None,
        EgressPolicy::AllowPrivate,
      )
      .unwrap();
      assert_eq!(
        target.is_official_endpoint(),
        case.expected_default_only.is_some(),
        "{}",
        case.label
      );
      let mut chat_req = sample_request();
      chat_req.include = None;
      chat_req.tool_choice = None;
      chat_req.reasoning = reasoning.clone();
      let route = target
        .bind(BackendCredential::new("key".into()), ExecutableRequest::Chat(chat_req))
        .unwrap();
      let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
        status: 200,
        body: ok_response(case.layer, case.model),
      }))]);
      dispatch_prepared_route(&client, &route).unwrap();
      let actual = extract_reasoning_signal(case.layer, &client.requests()[0].body);
      assert_eq!(
        actual.as_deref(),
        expected,
        "{} chat ({policy_name}) body={}",
        case.label,
        client.requests()[0].body.as_json().unwrap()
      );

      // Streaming chat path via dispatch_prepared_stream
      if matches!(
        case.layer,
        BackendRequestLayer::ChatCompletions | BackendRequestLayer::Responses
      ) {
        let stream_client =
          MockHttpClient::with_stream_responses(vec![MockHttpResponse::Stream(Ok(HttpStreamResponse {
            status: 200,
            body: sse_done(),
          }))]);
        dispatch_prepared_stream(&stream_client, &route, |_| Ok(())).unwrap();
        let stream_actual = extract_reasoning_signal(case.layer, &stream_client.requests()[0].body);
        assert_eq!(
          stream_actual.as_deref(),
          expected,
          "{} stream ({policy_name})",
          case.label
        );
      }

      // Structured path via prepare_backend_target + dispatch_prepared_route
      if case.supports_structured {
        let structured_target = prepare_backend_target(
          case.layer,
          BackendOperation::Structured,
          case.model.to_string(),
          case.endpoint,
          None,
          EgressPolicy::AllowPrivate,
        )
        .unwrap();
        let structured_req = StructuredRequest {
          model: String::new(),
          messages: sample_request().messages,
          schema: json!({ "type": "object", "properties": { "ok": { "type": "boolean" } } }),
          max_tokens: Some(64),
          temperature: None,
          reasoning: reasoning.clone(),
          strict: Some(true),
          response_mime_type: Some("application/json".to_string()),
        };
        let structured_route = structured_target
          .bind(
            BackendCredential::new("key".into()),
            ExecutableRequest::Structured(structured_req),
          )
          .unwrap();
        let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
          status: 200,
          body: ok_response(case.layer, case.model),
        }))]);
        dispatch_prepared_route(&client, &structured_route).unwrap();
        let actual = extract_reasoning_signal(case.layer, &client.requests()[0].body);
        assert_eq!(
          actual.as_deref(),
          expected,
          "{} structured ({policy_name}) body={}",
          case.label,
          client.requests()[0].body.as_json().unwrap()
        );
      }
    }
  }

  // End-to-end Anthropic forced tool_choice & manual thinking compatibility via
  // prepared routes.
  let forced_probe = Some(crate::core::CoreToolChoice::Specific {
    name: "byok_probe".to_string(),
  });
  let explicit_budget = Some(ReasoningConfig::explicit_budget(8000).to_value());
  for (model, reasoning, expected_tool_choice, expected_thinking) in [
    (
      "claude-sonnet-5-5",
      default_only.clone(),
      json!({ "type": "auto" }),
      Some(json!({ "type": "adaptive" })),
    ),
    (
      "claude-haiku-5-5",
      default_only.clone(),
      json!({ "type": "tool", "name": "byok_probe" }),
      Some(json!({ "type": "adaptive" })),
    ),
    (
      "claude-haiku-4-5-20251001",
      explicit_budget.clone(),
      json!({ "type": "tool", "name": "byok_probe" }),
      None,
    ),
  ] {
    let target = prepare_backend_target(
      BackendRequestLayer::Anthropic,
      BackendOperation::Chat,
      model.to_string(),
      "https://api.anthropic.com",
      None,
      EgressPolicy::PublicOnly,
    )
    .unwrap();
    let mut chat_req = sample_request();
    chat_req.include = None;
    chat_req.tool_choice = forced_probe.clone();
    chat_req.reasoning = reasoning;
    let route = target
      .bind(BackendCredential::new("key".into()), ExecutableRequest::Chat(chat_req))
      .unwrap();
    let client = MockHttpClient::with_json_responses(vec![MockHttpResponse::Json(Ok(HttpResponse {
      status: 200,
      body: ok_response(BackendRequestLayer::Anthropic, model),
    }))]);
    dispatch_prepared_route(&client, &route).unwrap();
    let requests = client.requests();
    let body = requests[0].body.as_json().unwrap();
    assert_eq!(body["tool_choice"], expected_tool_choice, "anthropic {model}");
    assert_eq!(body.get("thinking").cloned(), expected_thinking, "anthropic {model}");
  }
}
