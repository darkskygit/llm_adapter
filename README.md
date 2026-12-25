# llm_adapter

A small Rust library for adapting multiple LLM provider APIs into one internal request/response model.

`llm_adapter` gives you:

- A provider-neutral core model (`CoreRequest`, `CoreResponse`, `StreamEvent`)
- Protocol codecs for OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, and Gemini GenerateContent
- Image generation/edit support for GPT Image, Gemini Nano Banana, and Fal
- Streaming SSE parsing and cross-protocol stream rewriting helpers
- Optional middleware and fallback routing building blocks for host applications

## Status

Early-stage crate (`0.2.0`) focused on API shape stability and test coverage.

## Supported Backends

Protocol codecs for:

- OpenAI Chat Completions / Responses / Images / Embeddings
- Gemini GenerateContent / Images / Embeddings
- Anthropic Messages
- Fal image models

Protocol selection is ability-specific:

- `ChatProtocol` for chat/streaming text
- `StructuredProtocol` for schema-constrained responses
- `EmbeddingProtocol` for embeddings
- `RerankProtocol` for reranking
- `ImageProtocol` for image generation/editing

Endpoint shapes for:

- OpenAI Chat Completions / Responses (`BackendRequestLayer::ChatCompletions` / `BackendRequestLayer::CloudflareWorkersAi` / `BackendRequestLayer::Responses`)
- OpenAI Images (`BackendRequestLayer::OpenaiImages`)
- Google Gemini (`BackendRequestLayer::GeminiApi`/`BackendRequestLayer::GeminiVertex`)
- Anthropic (`BackendRequestLayer::Anthropic`/`BackendRequestLayer::VertexAnthropic`)
- Fal image models (`BackendRequestLayer::Fal`)

## Add To Your Project

```toml
[dependencies]
llm_adapter = { version = "0.2.0" }
```

## Quick Start

```rust
use std::collections::BTreeMap;

use llm_adapter::{
  backend::{
    dispatch_request, BackendConfig, ChatProtocol, ReqwestHttpClient,
  },
  core::{CoreContent, CoreMessage, CoreRequest, CoreRole},
};

fn main() -> Result<(), llm_adapter::backend::BackendError> {
  let client = ReqwestHttpClient::default();

  let config = BackendConfig {
    base_url: "https://api.openai.com/v1".to_string(),
    auth_token: std::env::var("OPENAI_API_KEY").expect("OPENAI_API_KEY is required"),
    request_layer: None,
    headers: BTreeMap::new(),
    no_streaming: false,
    timeout_ms: Some(15_000),
  };

  let request = CoreRequest {
    model: "gpt-4.1".to_string(),
    messages: vec![CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text {
        text: "Say hello in one sentence.".to_string(),
      }],
    }],
    stream: false,
    max_tokens: Some(128),
    temperature: Some(0.2),
    tools: vec![],
    tool_choice: None,
    include: None,
    reasoning: None,
    response_schema: None,
  };

  let response = dispatch_request(
    &client,
    &config,
    ChatProtocol::OpenaiChatCompletions,
    &request,
  )?;

  println!("id={} finish_reason={}", response.id, response.finish_reason);
  Ok(())
}
```

## Streaming

Use `collect_stream_events` for collect-all behavior, or `dispatch_stream_events_with` for incremental processing:

```rust
use llm_adapter::backend::{dispatch_stream_events_with, BackendError, ChatProtocol};

// inside your function, with `client`, `config`, `request` ready
let mut on_event = |event| {
  println!("{event:?}");
  Ok::<(), BackendError>(())
};

dispatch_stream_events_with(
  &client,
  &config,
  ChatProtocol::OpenaiResponses,
  &request,
  on_event,
)?;
```

Events follow the wire order. A tool call takes its place in the message at its first event (`ToolCallDelta` or
`ToolCall`); its `ToolCall` only confirms the arguments are complete and never moves it. Each call id completes at most
once per stream. Every stream ends with exactly one terminal event: `Done`, or `Error` when the provider reports a failure or the
transport ends before the protocol's terminal event (`code: "unexpected_eof"`); unfinished tool calls are never
flushed with an `Error`. `ReasoningSignature` carries opaque reasoning continuation state (Anthropic thinking
signatures and `redacted_thinking`, Gemini `thoughtSignature`, OpenAI Responses `encrypted_content`) for the content
streamed right before it; store it as `CoreContent::Reasoning` and send it back on the next turn. Its `origin` records
the producing protocol, and request encoders only replay state to the protocol it came from.

### Bring Your Own Transport

Build with `default-features = false` to drop the bundled blocking transports and use the IO-free codec with any
HTTP client (for example an async client that can cancel a stream immediately):

```rust
use llm_adapter::{
  backend::{build_http_request, ChatProtocol, IncrementalStreamParser},
  stream::SseFrameDecoder,
};

let protocol = ChatProtocol::OpenaiResponses;
let http_request = build_http_request(&config, &protocol, &request, true)?;
// send `http_request.url`, `http_request.headers` and `http_request.body` with your client, then:
let mut frames = SseFrameDecoder::default();
let mut parser = IncrementalStreamParser::new(&protocol);
for chunk in response_chunks {
  for frame in frames.push_chunk(&chunk) {
    for event in parser.push_frame(frame)? {
      println!("{event:?}");
    }
  }
}
for frame in frames.finish() {
  for event in parser.push_frame(frame)? {
    println!("{event:?}");
  }
}
for event in parser.finish() {
  println!("{event:?}");
}
```

## Image Generation And Editing

Use `dispatch_image_request` with `ImageRequest` for image generation and image editing. OpenAI edit requests are encoded as multipart form uploads; Fal image editing requires URL image inputs.

```rust
use std::collections::BTreeMap;

use llm_adapter::{
  backend::{dispatch_image_request, BackendConfig, BackendRequestLayer, ImageProtocol, ReqwestHttpClient},
  core::{ImageOptions, ImageProviderOptions, ImageRequest},
};

fn main() -> Result<(), llm_adapter::backend::BackendError> {
  let client = ReqwestHttpClient::default();
  let config = BackendConfig {
    base_url: "https://api.openai.com/v1".to_string(),
    auth_token: std::env::var("OPENAI_API_KEY").expect("OPENAI_API_KEY is required"),
    request_layer: Some(BackendRequestLayer::OpenaiImages),
    headers: BTreeMap::new(),
    no_streaming: false,
    timeout_ms: Some(60_000),
  };

  let request = ImageRequest::generate(
    "gpt-image-1".to_string(),
    "Create a compact blue app icon on a white background.".to_string(),
    ImageOptions {
      n: Some(1),
      size: Some("1024x1024".to_string()),
      quality: Some("low".to_string()),
      ..ImageOptions::default()
    },
    ImageProviderOptions::default(),
  );

  let response = dispatch_image_request(&client, &config, ImageProtocol::OpenaiImages, &request)?;
  println!("images={}", response.images.len());
  Ok(())
}
```

For edits, use `ImageRequest::edit` and pass at least one `ImageInput`:

```rust
use llm_adapter::core::{ImageInput, ImageOptions, ImageProviderOptions, ImageRequest};

let request = ImageRequest::edit(
  "gpt-image-1".to_string(),
  "Convert this image into a clean sticker.".to_string(),
  vec![ImageInput::Data {
    data_base64: "...".to_string(),
    media_type: "image/png".to_string(),
    file_name: Some("source.png".to_string()),
  }],
  None,
  ImageOptions::default(),
  ImageProviderOptions::default(),
);
```

Provider-specific image options are represented as a single tagged value on the request, for example
`ImageProviderOptions::Openai(OpenAiImageOptions { ... })` or
`ImageProviderOptions::Fal(FalImageOptions { ... })`.

Provider-specific image options live under the protocol modules:

- `protocol::openai::images::OpenAiImageOptions`
- `protocol::gemini::image::GeminiImageOptions`
- `protocol::fal::options::{FalImageOptions, FalImageSize, FalImageOutputFormat}`

## Fallback Routing and Middleware

This crate exposes reusable orchestration helpers:

- `router::dispatch_prepared_chat_with_fallback`
- `router::dispatch_prepared_stream_with_fallback`
- `middleware::apply_request_middleware_names`
- `middleware::StreamPipeline`

They are designed for host apps that want custom retry, fallback, and policy pipelines.

## Model Steps And Tool Loops (`llm_runtime`)

`llm_runtime` turns one streamed model reply into a step and runs tool loops on top of it.

- `StepCollector` takes the stream events of one attempt (`push`) and ends it (`finish`). It returns the public
  `ToolLoopEvent`s as they arrive and a `RoundOutcome` whose `assistant()` keeps text, reasoning blocks with their
  opaque continuation state, and tool calls in stream order. A stream error, a cancel or a call that never completed
  yields no step.
- `ReplayKey { provider, protocol, model }` names the real target of a step. `provider` is a stable, non-secret backend
  identity from the host (managed or user key, endpoint or deployment, account, configuration generation). Private
  continuation state is only replayed to the exact key that produced it.
- `StepHistory` holds visible messages (`from_public`, `extend_public`, which drop any private state they carry) and
  steps. `prepare_step` builds the request for one target; `dispatch_compiled_round` does it for every candidate of a
  `CompiledPlan` before sending.
- `pair_results` pairs a step's tool results with its calls by id and returns them in call order.
- `run_tool_loop(&mut history, ...)` runs steps and tools until the model answers and returns an `OpaqueTurn`: the
  private record of the steps this turn added. Store its bytes on the server with the turn and pass them to
  `StepHistory::restore_trusted_turn` next time.

## Migrating From 0.5

- `llm_runtime::recipe` (including `RecipeDefinition`, `run_recipe_runtime`, `execute_transform_step`,
  `execute_validate_json_step`, `resolve_state_ref`, and `llm_runtime::validate_json_schema`) has been removed.
  `llm_runtime` no longer pulls in `jsonschema` unconditionally.
- The optional `schema` feature on `llm_adapter` replaces `jsonschema` with a built-in two-phase Draft-07 validator
  backed by `regex-lite` (zero transitive dependencies):
  - `pattern` and `patternProperties` use the linear-time `regex-lite` dialect (backreferences, lookarounds, Unicode
    property escapes `\p{...}`, and control escapes `\cX` fail at compile time; `\s` matches ASCII whitespace only).
  - Unknown or unsupported keywords (for example `$dynamicRef`, `$recursiveRef`, `unevaluatedProperties`,
    `unevaluatedItems`) are rejected fail-closed at compile time instead of being ignored.
  - `format`, `contentMediaType`, and `contentEncoding` are validated for JSON type and treated as annotations (matching
    Draft-07 default behavior).
  - `$ref` supports local RFC 6901 pointers (`#` and `#/...`) only; external URIs and cyclic `$ref` chains without value
    descent are rejected at compile time.
  - Runtime guards cap `$ref` nesting depth at 128 and evaluation steps at an input-scaled budget
    (`instance_nodes * 256`, clamped to `500_000..=10_000_000`); hitting either limit returns a hard validation error.
- `OpenaiResponsesStreamParser` buffers `ToolCallDelta` events while a function call slot only has a provisional
  `item_id` (no authoritative `call_id` yet) and flushes them under the authoritative `call_id` once received; servers
  that never send `call_id` publish the call at `response.output_item.done` or terminal stream flush.

### Migrating From 0.4

Rust source changes:

- `run_tool_loop` takes `&mut StepHistory` instead of `&mut Vec<CoreMessage>`, its dispatch closure receives
  `&StepHistory`, and it returns `Result<OpaqueTurn, LoopError<E>>`. Host errors come back as `LoopError::Host`. A
  step whose tool arguments did not decode stops with `LoopError::InvalidArguments` before any tool runs, and results
  that do not pair with the step's calls stop with `LoopError::Pairing`.
- `dispatch_compiled_round` takes `&StepHistory` instead of `&[CoreMessage]`. `CompiledPlan::replace_chat_messages`
  and `append_tool_turns` are gone.
- `CompiledRoute::with_provider(route_id, provider, route)` identifies a candidate. `CompiledRoute::new` still works
  but marks the target unknown, so it only ever receives public history.
- `run_prepared_stream_round_with_fallback` takes `&mut [PreparedCandidate]` (target and stream pipeline) and a
  `settle_usage(index, usage)` callback. Build each candidate's request with `prepare_step` for the same target.
- `RoundOutcome` is read through `calls()`, `assistant()`, `usage()`, `response_id()`, `finish_reason()` and
  `source()`; it is no longer serializable or constructible, and its `Debug` output omits the message content.
  `RoundProcessorError` is now `StepError`; its `StreamError` keeps the stream's error `code`, and a step also fails
  on a call without an id, a call id completed twice, or a stream that never reached its terminal event.
- `prepare_step` refuses a target whose model differs from the request's or whose provider identity is empty
  (`ReplayError::TargetMismatch`). Build the key and the request from the same real candidate.
- `run_tool_loop` checks every call id and argument of a step before the first tool runs and stops if a tool returns
  a result for another call. A failed turn leaves the history as it was before the call, and `LoopError::Record`
  reports a turn record that could not be written.
- A model refusal is kept as text in the step, so restoring the turn replays it.
- `StreamEvent::Usage` with a `null` report is no report: nothing is settled for it.
- A response whose tool calls share an id or state `null` arguments is rejected as a whole: response decoding returns
  `InvalidResponse`, and a stream ends with an `Error` coded `duplicate_tool_call` or `invalid_tool_arguments` after
  the usage it reported.
- `RuntimeRouteEvent::Usage` is sent once per attempt with its last cumulative report, not for every progress report.
- `StreamEvent::ReasoningSignature::signature` is an `Option<String>`: an OpenAI Responses reasoning item can arrive
  with an id and no ciphertext, and a later event with the same id completes it.
- Every `CoreRequest` literal needs `prompt_cache` (use `None`).

For a host that hands each turn to `run_tool_loop`:

- Give every candidate its stable provider identity with `CompiledRoute::with_provider`.
- Store `OpaqueTurn::into_bytes()` with the turn, server side only. Keep it out of client payloads, public events and
  logs.
- To build the next request, check that the caller may read the conversation and the turn, start from the visible
  messages, replace each recorded turn's visible assistant copy with `restore_trusted_turn(bytes)`, then append the
  new user message with `extend_public`. Turns stored before this change have no record and stay public.
- Check cancellation in the dispatch closure and in the tool callback before each tool runs. A host that dispatches
  prepared candidates itself checks it before every send and before falling back to the next candidate.
- Settle usage from `RuntimeRouteEvent::Usage` (or `settle_usage`) only: it is one record per attempt.
- Public `ToolLoopEvent`s keep their 0.4 JSON shape, including the tool call `thought`. With the `schema` feature the
  exported `CoreUsage` schema has two more optional counts.
- Results returned to clients outside the tool loop (for example a non-streaming `CoreResponse`) need their own
  projection that drops reasoning signatures, item ids, redacted blocks and tool thoughts.

For a host that drives each step itself:

- Feed the IO-free codec (`build_http_request`, `IncrementalStreamParser`) into a `StepCollector` per attempt.
- Rebuild committed steps with `StepHistory::append_trusted_step(source, assistant, results)` after the host checked
  the path and ownership of those records. Replaying history never runs a tool; deduplicating side effects across a
  crash between a tool and its commit stays with the host.

## Benchmark CLI

This repository also ships a benchmark binary, now using `llm_adapter::backend::dispatch_request` instead of manual endpoint requests.

```bash
cargo run --bin llm_benchmark --features benchmark-cli -- config
cargo run --bin llm_benchmark --features benchmark-cli -- run -c llm-benchmark.toml
cargo run --bin llm_benchmark --features benchmark-cli -- prompts -c llm-benchmark.toml
```

Configuration auto-discovery order:

- `llm-benchmark.toml`
- `benchmark.toml`
- `config.toml`

## Compatibility CLI

`llm_compat` provides provider compatibility checks.

```bash
cargo run --bin llm_compat --features benchmark-cli -- config
cargo run --bin llm_compat --features benchmark-cli -- providers -c llm-compat.toml
cargo run --bin llm_compat --features benchmark-cli -- run -c llm-compat.toml
```

The generated config includes `[image]` defaults and disabled image-provider examples for OpenAI Images, Gemini Nano Banana (`gemini-2.5-flash-image`), and Fal image generation/editing. Image outputs are written under `[image].output_dir` as decoded image files plus JSON manifests.

`llm_compat` provider entries use ability-specific fields:

- `chat_protocol = "openai_responses"` for chat-capable providers
- `image_protocol = "openai_images"` for image-only providers
- omit `chat_protocol` or set it to `null` for image-only providers

To run the checked-in Gemini Nano Banana image generation/editing smoke test:

```bash
GEMINI_API_KEY=... cargo run -p llm_adapter --features benchmark-cli --bin llm_compat -- run -c llm-compat.toml -p gemini_nano_banana -v
```

## Development

```bash
cargo test
```

## License

Licensed under [AGPL-3.0-only](./LICENSE).
