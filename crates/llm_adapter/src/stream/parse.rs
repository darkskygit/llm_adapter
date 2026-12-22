use std::collections::{BTreeMap, HashMap};

use serde_json::{Map, Value};

use super::{
  super::{
    core::{CoreUsage, StreamEvent},
    protocol::{
      map_anthropic_finish_reason, map_gemini_finish_reason, map_responses_finish_reason, openai::chat_reasoning,
      usage_from_anthropic, usage_from_gemini, usage_from_openai, usage_from_responses,
    },
    utils::{
      get_first_non_empty_str, get_first_str, get_first_str_or, get_str, get_str_or, parse_json_ref, parse_json_string,
      stringify_json, synthesize_tool_call_id,
    },
  },
  SseFrame, StreamParseError,
  sse::parse_sse_frames,
};

#[derive(Debug, Clone, Default)]
struct ToolCallState {
  name: Option<String>,
  arguments: String,
  thought: Option<String>,
  emitted: bool,
}

#[derive(Debug, Clone, Default)]
struct AnthropicToolBlockState {
  call_id: String,
  name: String,
  thought: Option<String>,
  arguments: String,
  emitted: bool,
}

#[derive(Debug, Clone, Default)]
struct GeminiTextPartState {
  text: String,
  is_reasoning: bool,
}

#[derive(Debug, Clone, Default)]
struct GeminiToolCallState {
  call_id: String,
  name: String,
  arguments: String,
  thought: Option<String>,
  delta_emitted: bool,
  emitted: bool,
}

fn emit_done_with_usage(events: &mut Vec<StreamEvent>, usage: Option<&CoreUsage>, finish_reason: String) {
  if let Some(usage) = usage {
    events.push(StreamEvent::Usage { usage: usage.clone() });
  }

  events.push(StreamEvent::Done {
    finish_reason: Some(finish_reason),
    usage: usage.cloned(),
  });
}

fn maybe_emit_tool_call(events: &mut Vec<StreamEvent>, call_id: &str, state: &mut ToolCallState) {
  if state.emitted {
    return;
  }

  let Some(name) = &state.name else {
    return;
  };

  let arguments = if state.arguments.is_empty() {
    Value::Object(Map::new())
  } else {
    parse_json_string(&state.arguments)
  };

  events.push(StreamEvent::ToolCall {
    call_id: call_id.to_string(),
    name: name.clone(),
    arguments,
    thought: state.thought.clone(),
  });

  state.emitted = true;
}

fn parse_stream_error(payload: &Value) -> StreamEvent {
  let error = payload.get("error").unwrap_or(payload);
  let message = get_first_str_or(error, &["message", "detail"], "upstream stream error").to_string();
  let code = get_first_str(error, &["code", "type"]).map(ToString::to_string);

  StreamEvent::Error { message, code }
}

fn extract_call_id(value: &Value) -> String {
  get_first_non_empty_str(value, &["call_id", "id"])
    .unwrap_or("call_0")
    .to_string()
}

fn diff_stream_text(previous: &str, next: &str) -> String {
  if let Some(stripped) = next.strip_prefix(previous) {
    stripped.to_string()
  } else {
    next.to_string()
  }
}

#[derive(Debug, Default)]
pub struct OpenaiChatStreamParser {
  started: bool,
  finished: bool,
  stream_id: Option<String>,
  stream_model: Option<String>,
  finish_reason: Option<String>,
  usage: Option<CoreUsage>,
  citation_by_index: BTreeMap<usize, String>,
  index_to_call_id: HashMap<i64, String>,
  tool_calls: BTreeMap<String, ToolCallState>,
}

impl OpenaiChatStreamParser {
  pub fn push_frame(&mut self, frame: SseFrame) -> Result<Vec<StreamEvent>, StreamParseError> {
    if self.finished {
      return Ok(Vec::new());
    }

    if frame.data == "[DONE]" {
      self.finished = true;
      return Ok(self.flush_terminal_events());
    }

    let mut events = Vec::new();

    let json: Value = serde_json::from_str(&frame.data).map_err(|source| StreamParseError::InvalidJson {
      context: "openai_chat_stream",
      source,
    })?;

    if json.get("error").is_some() {
      events.push(parse_stream_error(&json));
      return Ok(events);
    }

    if self.stream_id.is_none() {
      self.stream_id = get_str(&json, "id").map(ToString::to_string);
    }
    if self.stream_model.is_none() {
      self.stream_model = get_str(&json, "model").map(ToString::to_string);
    }

    if !self.started {
      events.push(StreamEvent::MessageStart {
        id: self.stream_id.clone(),
        model: self.stream_model.clone(),
      });
      self.started = true;
    }

    if let Some(citations) = json.get("citations").and_then(Value::as_array) {
      for (offset, citation) in citations.iter().enumerate() {
        let Some(url) = citation.as_str() else {
          continue;
        };

        let index = offset + 1;
        if self.citation_by_index.get(&index).map(|existing| existing.as_str()) == Some(url) {
          continue;
        }

        self.citation_by_index.insert(index, url.to_string());
        events.push(StreamEvent::Citation {
          index,
          url: url.to_string(),
        });
      }
    }

    if let Some(choices) = json.get("choices").and_then(Value::as_array) {
      for choice in choices {
        self.handle_choice(choice, &mut events);
      }
    }

    if let Some(parsed_usage) = json.get("usage").map(|usage| usage_from_openai(Some(usage), 0, 0)) {
      let usage = if self.finish_reason.is_some() {
        parsed_usage.into_final()
      } else {
        parsed_usage
      };
      events.push(StreamEvent::Usage { usage: usage.clone() });
      self.usage = Some(usage);
    }

    Ok(events)
  }

  fn handle_choice(&mut self, choice: &Value, events: &mut Vec<StreamEvent>) {
    if let Some(delta) = choice.get("delta") {
      if let Some(text) = get_str(delta, "content")
        && !text.is_empty()
      {
        events.push(StreamEvent::TextDelta { text: text.to_string() });
      }

      if let Some(text) = chat_reasoning(delta) {
        events.push(StreamEvent::ReasoningDelta { text });
      }
      if let Some(text) = get_str(delta, "refusal")
        && !text.is_empty()
      {
        events.push(StreamEvent::RefusalDelta { text: text.to_string() });
      }

      if let Some(tool_call_deltas) = delta.get("tool_calls").and_then(Value::as_array) {
        for tool_call in tool_call_deltas {
          self.merge_tool_call_delta(tool_call, events);
        }
      }

      // Some OpenAI-compatible providers still emit the legacy function_call
      // shape.
      if let Some(function_call_delta) = delta.get("function_call") {
        self.merge_legacy_function_call_delta(function_call_delta, events);
      }
    }

    // Some providers emit complete tool_calls on the final chunk in
    // message.tool_calls.
    if let Some(message_tool_calls) = choice.get("message").and_then(|message| message.get("tool_calls")) {
      match message_tool_calls {
        Value::Array(tool_calls) => {
          for tool_call in tool_calls {
            self.merge_tool_call_snapshot(tool_call);
          }
        }
        Value::Object(_) => self.merge_tool_call_snapshot(message_tool_calls),
        _ => {}
      }
    }

    if let Some(reason) = get_str(choice, "finish_reason") {
      self.finish_reason = Some(reason.to_string());
      if reason == "tool_calls" {
        for (call_id, state) in &mut self.tool_calls {
          maybe_emit_tool_call(events, call_id, state);
        }
      }
    }
  }

  fn merge_tool_call_delta(&mut self, tool_call: &Value, events: &mut Vec<StreamEvent>) {
    let index = tool_call.get("index").and_then(Value::as_i64);
    let explicit_call_id = get_first_non_empty_str(tool_call, &["id", "call_id"]).map(ToString::to_string);
    let function = tool_call.get("function").unwrap_or(&Value::Null);
    let name = get_str(function, "name").map(ToString::to_string);

    let call_id = self.resolve_tool_call_id(index, explicit_call_id, name.clone());
    if let Some(index) = index {
      self.index_to_call_id.insert(index, call_id.clone());
    }

    let arguments_delta = get_str_or(function, "arguments", "").to_string();
    let thought = get_str(tool_call, "thought").map(ToString::to_string);

    events.push(StreamEvent::ToolCallDelta {
      call_id: call_id.clone(),
      name: name.clone(),
      arguments_delta: arguments_delta.clone(),
    });

    let state = self.tool_calls.entry(call_id).or_default();
    if let Some(name) = name {
      state.name = Some(name);
    }
    if !arguments_delta.is_empty() {
      state.arguments.push_str(&arguments_delta);
    }
    if thought.is_some() {
      state.thought = thought;
    }
  }

  fn merge_legacy_function_call_delta(&mut self, function_call: &Value, events: &mut Vec<StreamEvent>) {
    if !function_call.is_object() {
      return;
    }

    let explicit_call_id = get_first_non_empty_str(function_call, &["id", "call_id"]).map(ToString::to_string);
    let name = get_str(function_call, "name").map(ToString::to_string);
    let call_id = self.resolve_tool_call_id(Some(0), explicit_call_id, name.clone());
    self.index_to_call_id.insert(0, call_id.clone());

    let arguments_delta = get_str_or(function_call, "arguments", "").to_string();

    events.push(StreamEvent::ToolCallDelta {
      call_id: call_id.clone(),
      name: name.clone(),
      arguments_delta: arguments_delta.clone(),
    });

    let state = self.tool_calls.entry(call_id).or_default();
    if let Some(name) = name {
      state.name = Some(name);
    }
    if !arguments_delta.is_empty() {
      state.arguments.push_str(&arguments_delta);
    }
  }

  fn merge_tool_call_snapshot(&mut self, tool_call: &Value) {
    if !tool_call.is_object() {
      return;
    }

    let index = tool_call.get("index").and_then(Value::as_i64);
    let explicit_call_id = get_first_non_empty_str(tool_call, &["id", "call_id"]).map(ToString::to_string);
    let function = tool_call.get("function").unwrap_or(&Value::Null);
    let name = get_str(function, "name").map(ToString::to_string);
    let call_id = self.resolve_tool_call_id(index, explicit_call_id, name.clone());

    if let Some(index) = index {
      self.index_to_call_id.insert(index, call_id.clone());
    }

    let arguments = get_str(function, "arguments").map(ToString::to_string);
    let thought = get_str(tool_call, "thought").map(ToString::to_string);

    let state = self.tool_calls.entry(call_id).or_default();
    if let Some(name) = name {
      state.name = Some(name);
    }
    if let Some(arguments) = arguments {
      state.arguments = arguments;
    }
    if thought.is_some() {
      state.thought = thought;
    }
  }

  fn resolve_tool_call_id(&self, index: Option<i64>, explicit_call_id: Option<String>, name: Option<String>) -> String {
    explicit_call_id
      .or_else(|| index.and_then(|idx| self.index_to_call_id.get(&idx).cloned()))
      .or_else(|| {
        name.and_then(|value| {
          let trimmed = value.trim();
          if trimmed.is_empty() {
            None
          } else {
            Some(synthesize_tool_call_id(trimmed, 0))
          }
        })
      })
      .unwrap_or_else(|| format!("call_{}", index.unwrap_or(self.tool_calls.len() as i64)))
  }

  pub fn finish(&mut self) -> Vec<StreamEvent> {
    if self.finished {
      return Vec::new();
    }

    self.finished = true;
    self.flush_terminal_events()
  }

  fn flush_terminal_events(&mut self) -> Vec<StreamEvent> {
    let mut events = Vec::new();

    for (call_id, state) in &mut self.tool_calls {
      maybe_emit_tool_call(&mut events, call_id, state);
    }

    emit_done_with_usage(
      &mut events,
      self.usage.as_ref(),
      self.finish_reason.clone().unwrap_or_else(|| "stop".to_string()),
    );

    events
  }
}

#[derive(Debug, Default)]
pub struct OpenaiResponsesStreamParser {
  started: bool,
  finished: bool,
  stream_id: Option<String>,
  stream_model: Option<String>,
  finish_reason: Option<String>,
  status: Option<String>,
  usage: Option<CoreUsage>,
  tool_calls: BTreeMap<String, ToolCallState>,
}

impl OpenaiResponsesStreamParser {
  pub fn push_frame(&mut self, frame: SseFrame) -> Result<Vec<StreamEvent>, StreamParseError> {
    if self.finished {
      return Ok(Vec::new());
    }

    if frame.data == "[DONE]" {
      self.finished = true;
      return Ok(self.flush_terminal_events());
    }

    let mut events = Vec::new();

    let json: Value = serde_json::from_str(&frame.data).map_err(|source| StreamParseError::InvalidJson {
      context: "openai_responses_stream",
      source,
    })?;

    let event_name = frame
      .event
      .as_deref()
      .or_else(|| get_str(&json, "type"))
      .unwrap_or_default();

    let response = if matches!(
      event_name,
      "response.created" | "response.completed" | "response.incomplete" | "response.failed"
    ) {
      json.get("response").unwrap_or(&Value::Null)
    } else {
      &json
    };
    if self.stream_id.is_none() {
      self.stream_id = get_str(response, "id").map(ToString::to_string);
    }
    if self.stream_model.is_none() {
      self.stream_model = get_str(response, "model").map(ToString::to_string);
    }

    if !self.started && (self.stream_id.is_some() || self.stream_model.is_some() || event_name == "response.created") {
      events.push(StreamEvent::MessageStart {
        id: self.stream_id.clone(),
        model: self.stream_model.clone(),
      });
      self.started = true;
    }

    self.handle_event(event_name, &json, &mut events);
    if matches!(
      event_name,
      "response.completed" | "response.incomplete" | "response.failed"
    ) {
      if let Some(usage) = self.usage.take() {
        self.usage = Some(usage.into_final());
      }
      events.extend(self.flush_terminal_events());
      if event_name == "response.failed" {
        events.push(parse_stream_error(&json["response"]));
      }
      self.finished = true;
    }

    Ok(events)
  }

  fn handle_event(&mut self, event_name: &str, json: &Value, events: &mut Vec<StreamEvent>) {
    match event_name {
      "response.output_text.delta" => {
        if let Some(delta) = get_str(json, "delta")
          && !delta.is_empty()
        {
          events.push(StreamEvent::TextDelta {
            text: delta.to_string(),
          });
        }
      }
      "response.refusal.delta" => {
        if let Some(text) = get_str(json, "delta") {
          events.push(StreamEvent::RefusalDelta { text: text.to_string() });
        }
      }
      "response.reasoning.delta" => {
        let reasoning = get_first_str_or(json, &["delta", "text"], "");
        if !reasoning.is_empty() {
          events.push(StreamEvent::ReasoningDelta {
            text: reasoning.to_string(),
          });
        }
      }
      "response.function_call_arguments.delta" | "response.function_call.delta" => {
        let call_id = extract_call_id(json);
        let name = get_str(json, "name").map(ToString::to_string);
        let delta = get_first_str_or(json, &["delta", "arguments_delta", "arguments"], "").to_string();

        events.push(StreamEvent::ToolCallDelta {
          call_id: call_id.clone(),
          name: name.clone(),
          arguments_delta: delta.clone(),
        });

        let state = self.tool_calls.entry(call_id).or_default();
        if let Some(name) = name {
          state.name = Some(name);
        }
        if !delta.is_empty() {
          state.arguments.push_str(&delta);
        }
      }
      "response.function_call_arguments.done" | "response.function_call.done" => {
        let call_id = extract_call_id(json);
        let name = get_str(json, "name").map(ToString::to_string);
        let arguments = get_str(json, "arguments").map(parse_json_string);

        let state = self.tool_calls.entry(call_id.clone()).or_default();
        if let Some(name) = name {
          state.name = Some(name);
        }
        if let Some(arguments) = arguments {
          state.arguments = stringify_json(&arguments);
        }

        maybe_emit_tool_call(events, &call_id, state);
      }
      "response.output_item.added" => {
        let item = json.get("item").cloned().unwrap_or_else(|| json.clone());
        match get_str_or(&item, "type", "") {
          "function_call" => {
            let call_id = extract_call_id(&item);
            let state = self.tool_calls.entry(call_id).or_default();
            if let Some(name) = get_str(&item, "name") {
              state.name = Some(name.to_string());
            }
            if let Some(arguments) = get_str(&item, "arguments")
              && !arguments.is_empty()
            {
              state.arguments = arguments.to_string();
            }
          }
          "function_call_output" => {
            let call_id = extract_call_id(&item);
            events.push(StreamEvent::ToolResult {
              call_id,
              output: item.get("output").map(parse_json_ref).unwrap_or(Value::Null),
              is_error: item.get("is_error").and_then(Value::as_bool),
            });
          }
          _ => {}
        }
      }
      "response.output_item.done" => {
        let item = json.get("item").cloned().unwrap_or_else(|| json.clone());
        if get_str_or(&item, "type", "") == "function_call" {
          let call_id = extract_call_id(&item);
          let state = self.tool_calls.entry(call_id.clone()).or_default();
          if let Some(name) = get_str(&item, "name") {
            state.name = Some(name.to_string());
          }
          if let Some(arguments) = get_str(&item, "arguments") {
            state.arguments = arguments.to_string();
          }
          maybe_emit_tool_call(events, &call_id, state);
        }
      }
      "response.output_text.annotation.added" => {
        let annotation = json.get("annotation").unwrap_or(&Value::Null);
        if let Some(url) = get_first_str(annotation, &["url", "value"]) {
          let index = json
            .get("annotation_index")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .map(|value| value + 1)
            .unwrap_or(1);
          events.push(StreamEvent::Citation {
            index,
            url: url.to_string(),
          });
        }
      }
      "response.error" => {
        events.push(parse_stream_error(json));
      }
      "response.completed" | "response.incomplete" | "response.failed" => {
        let response = json.get("response").unwrap_or(&Value::Null);
        self.stream_id = get_str(response, "id")
          .map(ToString::to_string)
          .or_else(|| self.stream_id.clone());
        self.stream_model = get_str(response, "model")
          .map(ToString::to_string)
          .or_else(|| self.stream_model.clone());
        self.status = get_str(response, "status")
          .map(ToString::to_string)
          .or_else(|| self.status.clone());
        self.finish_reason = get_str(response, "finish_reason")
          .or_else(|| {
            response
              .get("incomplete_details")
              .and_then(|details| get_str(details, "reason"))
          })
          .map(ToString::to_string)
          .or_else(|| self.finish_reason.clone());
        if let Some(parsed_usage) = response
          .get("usage")
          .map(|usage| usage_from_responses(Some(usage), 0, 0))
        {
          self.usage = Some(parsed_usage);
        }
      }
      _ => {}
    }
  }

  pub fn finish(&mut self) -> Vec<StreamEvent> {
    if self.finished {
      return Vec::new();
    }

    self.finished = true;
    self.flush_terminal_events()
  }

  fn flush_terminal_events(&mut self) -> Vec<StreamEvent> {
    let mut events = Vec::new();

    for (call_id, state) in &mut self.tool_calls {
      maybe_emit_tool_call(&mut events, call_id, state);
    }

    emit_done_with_usage(
      &mut events,
      self.usage.as_ref(),
      map_responses_finish_reason(self.status.as_deref(), self.finish_reason.as_deref()),
    );

    events
  }
}

#[derive(Debug, Default)]
pub struct AnthropicStreamParser {
  started: bool,
  finished: bool,
  stream_id: Option<String>,
  stream_model: Option<String>,
  finish_reason: Option<String>,
  usage: Option<CoreUsage>,
  tool_blocks: HashMap<i64, AnthropicToolBlockState>,
}

#[derive(Debug, Default)]
pub struct GeminiStreamParser {
  started: bool,
  finished: bool,
  stream_id: Option<String>,
  stream_model: Option<String>,
  finish_reason: Option<String>,
  usage: Option<CoreUsage>,
  text_parts: BTreeMap<usize, GeminiTextPartState>,
  tool_calls: BTreeMap<usize, GeminiToolCallState>,
  citation_by_index: BTreeMap<usize, String>,
}

impl GeminiStreamParser {
  pub fn push_frame(&mut self, frame: SseFrame) -> Result<Vec<StreamEvent>, StreamParseError> {
    if self.finished {
      return Ok(Vec::new());
    }

    if frame.data == "[DONE]" {
      self.finished = true;
      return Ok(self.flush_terminal_events());
    }

    let mut events = Vec::new();
    let json: Value = serde_json::from_str(&frame.data).map_err(|source| StreamParseError::InvalidJson {
      context: "gemini_stream",
      source,
    })?;

    if self.stream_id.is_none() {
      self.stream_id = get_first_str(&json, &["responseId", "id"]).map(ToString::to_string);
    }
    if self.stream_model.is_none() {
      self.stream_model = get_first_str(&json, &["modelVersion", "model"]).map(ToString::to_string);
    }
    if let Some(parsed_usage) = json
      .get("usageMetadata")
      .map(|usage| usage_from_gemini(Some(usage), 0, 0))
    {
      self.usage = Some(parsed_usage);
    }

    if !self.started && (self.stream_id.is_some() || self.stream_model.is_some() || json.get("candidates").is_some()) {
      events.push(StreamEvent::MessageStart {
        id: self.stream_id.clone(),
        model: self.stream_model.clone(),
      });
      self.started = true;
    }

    if let Some(candidates) = json.get("candidates").and_then(Value::as_array)
      && let Some(candidate) = candidates.first()
    {
      self.handle_candidate(candidate, &mut events);
    }
    if let Some(usage) = self.usage.take() {
      let usage = if self.finish_reason.is_some() {
        usage.into_final()
      } else {
        usage
      };
      events.push(StreamEvent::Usage { usage: usage.clone() });
      self.usage = Some(usage);
    }

    Ok(events)
  }

  fn handle_candidate(&mut self, candidate: &Value, events: &mut Vec<StreamEvent>) {
    if let Some(reason) = get_str(candidate, "finishReason") {
      self.finish_reason = Some(map_gemini_finish_reason(reason));
    }

    if let Some(citation_sources) = candidate
      .get("citationMetadata")
      .and_then(|metadata| metadata.get("citationSources"))
      .and_then(Value::as_array)
    {
      for citation in citation_sources {
        let Some(url) = get_first_str(citation, &["uri", "url"]) else {
          continue;
        };
        let index = self.citation_by_index.len() + 1;
        if self.citation_by_index.get(&index).map(|value| value.as_str()) == Some(url) {
          continue;
        }
        self.citation_by_index.insert(index, url.to_string());
        events.push(StreamEvent::Citation {
          index,
          url: url.to_string(),
        });
      }
    }

    if let Some(parts) = candidate
      .get("content")
      .and_then(|content| content.get("parts"))
      .and_then(Value::as_array)
    {
      for (index, part) in parts.iter().enumerate() {
        self.handle_part(index, part, events);
      }
    }
  }

  fn handle_part(&mut self, index: usize, part: &Value, events: &mut Vec<StreamEvent>) {
    if let Some(text) = get_str(part, "text") {
      let state = self.text_parts.entry(index).or_default();
      let delta = diff_stream_text(&state.text, text);
      state.text = text.to_string();
      state.is_reasoning = part.get("thought").and_then(Value::as_bool).unwrap_or(false);
      if !delta.is_empty() {
        if state.is_reasoning {
          events.push(StreamEvent::ReasoningDelta { text: delta });
        } else {
          events.push(StreamEvent::TextDelta { text: delta });
        }
      }
      return;
    }

    let function_call = part.get("functionCall").or_else(|| part.get("function_call"));
    if let Some(function_call) = function_call {
      let name = get_str(function_call, "name").unwrap_or_default().to_string();
      let explicit_call_id =
        get_first_non_empty_str(function_call, &["id", "callId", "call_id"]).map(ToString::to_string);
      let thought = get_first_non_empty_str(part, &["thoughtSignature", "thought_signature"])
        .or_else(|| get_first_non_empty_str(function_call, &["thoughtSignature", "thought_signature"]))
        .map(ToString::to_string);
      let next_arguments = stringify_json(function_call.get("args").unwrap_or(&Value::Object(Map::new())));
      let slot = self.resolve_tool_call_slot(index, explicit_call_id.as_deref(), &name, &next_arguments);
      let state = self.tool_calls.entry(slot).or_default();
      if state.call_id.is_empty() {
        state.call_id = explicit_call_id.unwrap_or_else(|| synthesize_tool_call_id(&name, slot));
      }
      let delta = diff_stream_text(&state.arguments, &next_arguments);
      state.name = name.clone();
      state.arguments = next_arguments;
      if thought.is_some() {
        state.thought = thought;
      }
      if !delta.is_empty() || !state.delta_emitted {
        events.push(StreamEvent::ToolCallDelta {
          call_id: state.call_id.clone(),
          name: Some(name),
          arguments_delta: delta,
        });
        state.delta_emitted = true;
      }
      return;
    }

    if let Some(function_response) = part.get("functionResponse").or_else(|| part.get("function_response")) {
      let name = get_str(function_response, "name").unwrap_or("call");
      let response = function_response.get("response").unwrap_or(&Value::Null);
      let output = response.get("output").cloned().unwrap_or_else(|| response.clone());
      let is_error = response.get("is_error").and_then(Value::as_bool);
      events.push(StreamEvent::ToolResult {
        call_id: get_first_non_empty_str(response, &["call_id", "callId"])
          .map(ToString::to_string)
          .unwrap_or_else(|| synthesize_tool_call_id(name, index)),
        output,
        is_error,
      });
    }
  }

  fn resolve_tool_call_slot(
    &self,
    index: usize,
    explicit_call_id: Option<&str>,
    name: &str,
    next_arguments: &str,
  ) -> usize {
    if let Some(explicit_id) = explicit_call_id {
      if let Some((&slot, _)) = self.tool_calls.iter().find(|(_, state)| state.call_id == explicit_id) {
        return slot;
      }
      return if self.tool_calls.contains_key(&index) {
        self.tool_calls.keys().next_back().map_or(index, |last| last + 1)
      } else {
        index
      };
    }

    match self.tool_calls.get(&index) {
      None => index,
      Some(existing)
        if existing.name == name
          && (next_arguments == existing.arguments || next_arguments.starts_with(&existing.arguments)) =>
      {
        index
      }
      Some(_) => self.tool_calls.keys().next_back().map_or(index, |last| last + 1),
    }
  }

  pub fn finish(&mut self) -> Vec<StreamEvent> {
    if self.finished {
      return Vec::new();
    }

    self.finished = true;
    self.flush_terminal_events()
  }

  fn flush_terminal_events(&mut self) -> Vec<StreamEvent> {
    let mut events = Vec::new();
    let has_tool_calls = !self.tool_calls.is_empty();

    for (&index, state) in &mut self.tool_calls {
      if state.emitted {
        continue;
      }
      let call_id = if state.call_id.is_empty() {
        synthesize_tool_call_id(&state.name, index)
      } else {
        state.call_id.clone()
      };
      let arguments = if state.arguments.is_empty() {
        Value::Object(Map::new())
      } else {
        parse_json_string(&state.arguments)
      };
      events.push(StreamEvent::ToolCall {
        call_id,
        name: state.name.clone(),
        arguments,
        thought: state.thought.clone(),
      });
      state.emitted = true;
    }

    let finish_reason = match self.finish_reason.clone() {
      Some(reason) if reason == "stop" && has_tool_calls => "tool_calls".to_string(),
      Some(reason) => reason,
      None if has_tool_calls => "tool_calls".to_string(),
      None => "stop".to_string(),
    };

    emit_done_with_usage(&mut events, self.usage.as_ref(), finish_reason);
    events
  }
}

impl AnthropicStreamParser {
  pub fn push_frame(&mut self, frame: SseFrame) -> Result<Vec<StreamEvent>, StreamParseError> {
    if self.finished {
      return Ok(Vec::new());
    }

    if frame.data == "[DONE]" {
      self.finished = true;
      return Ok(self.flush_terminal_events());
    }

    let mut events = Vec::new();

    let json: Value = serde_json::from_str(&frame.data).map_err(|source| StreamParseError::InvalidJson {
      context: "anthropic_stream",
      source,
    })?;

    let event_name = frame
      .event
      .as_deref()
      .or_else(|| get_str(&json, "type"))
      .unwrap_or_default();

    if self.handle_event(event_name, &json, &mut events) {
      self.finished = true;
      return Ok(self.flush_terminal_events());
    }

    Ok(events)
  }

  fn handle_event(&mut self, event_name: &str, json: &Value, events: &mut Vec<StreamEvent>) -> bool {
    match event_name {
      "message_start" => {
        if let Some(message) = json.get("message") {
          self.stream_id = self
            .stream_id
            .clone()
            .or_else(|| get_str(message, "id").map(ToString::to_string));
          self.stream_model = self
            .stream_model
            .clone()
            .or_else(|| get_str(message, "model").map(ToString::to_string));
          if let Some(parsed_usage) = message
            .get("usage")
            .map(|usage| usage_from_anthropic(Some(usage), 0, 0))
          {
            self.usage = Some(parsed_usage);
          }
        }

        if !self.started {
          events.push(StreamEvent::MessageStart {
            id: self.stream_id.clone(),
            model: self.stream_model.clone(),
          });
          self.started = true;
        }
        if let Some(usage) = &self.usage {
          events.push(StreamEvent::Usage { usage: usage.clone() });
        }
      }
      "content_block_start" => {
        let index = json.get("index").and_then(Value::as_i64).unwrap_or_default();
        let block = json
          .get("content_block")
          .cloned()
          .unwrap_or_else(|| Value::Object(Map::new()));

        match get_str_or(&block, "type", "") {
          "tool_use" => {
            let call_id = get_first_non_empty_str(&block, &["id"]).unwrap_or("call_0").to_string();
            let name = get_str_or(&block, "name", "").to_string();
            let thought = get_str(&block, "thought").map(ToString::to_string);

            self.tool_blocks.insert(
              index,
              AnthropicToolBlockState {
                call_id,
                name,
                thought,
                arguments: String::new(),
                emitted: false,
              },
            );
          }
          "tool_result" => {
            let call_id = get_first_non_empty_str(&block, &["tool_use_id", "id"])
              .unwrap_or("call_0")
              .to_string();
            events.push(StreamEvent::ToolResult {
              call_id,
              output: block.get("content").map(parse_json_ref).unwrap_or(Value::Null),
              is_error: block.get("is_error").and_then(Value::as_bool),
            });
          }
          _ => {}
        }
      }
      "content_block_delta" => {
        let index = json.get("index").and_then(Value::as_i64).unwrap_or_default();
        let delta = json.get("delta").cloned().unwrap_or_else(|| Value::Object(Map::new()));

        let delta_type = get_str_or(&delta, "type", "text_delta");

        match delta_type {
          "text_delta" => {
            if let Some(text) = get_str(&delta, "text")
              && !text.is_empty()
            {
              events.push(StreamEvent::TextDelta { text: text.to_string() });
            }
          }
          "thinking_delta" => {
            if let Some(text) = get_str(&delta, "thinking")
              && !text.is_empty()
            {
              events.push(StreamEvent::ReasoningDelta { text: text.to_string() });
            }
          }
          "input_json_delta" => {
            if let Some(partial_json) = get_str(&delta, "partial_json")
              && let Some(block_state) = self.tool_blocks.get_mut(&index)
            {
              block_state.arguments.push_str(partial_json);
              events.push(StreamEvent::ToolCallDelta {
                call_id: block_state.call_id.clone(),
                name: Some(block_state.name.clone()),
                arguments_delta: partial_json.to_string(),
              });
            }
          }
          _ => {}
        }
      }
      "content_block_stop" => {
        let index = json.get("index").and_then(Value::as_i64).unwrap_or_default();
        if let Some(block_state) = self.tool_blocks.get_mut(&index)
          && !block_state.emitted
        {
          let arguments = if block_state.arguments.is_empty() {
            Value::Object(Map::new())
          } else {
            parse_json_string(&block_state.arguments)
          };

          events.push(StreamEvent::ToolCall {
            call_id: block_state.call_id.clone(),
            name: block_state.name.clone(),
            arguments,
            thought: block_state.thought.clone(),
          });

          block_state.emitted = true;
        }
      }
      "message_delta" => {
        if let Some(delta) = json.get("delta")
          && let Some(reason) = get_str(delta, "stop_reason")
        {
          self.finish_reason = Some(map_anthropic_finish_reason(reason));
        }

        if let Some(parsed_usage) = json.get("usage").map(|usage| usage_from_anthropic(Some(usage), 0, 0)) {
          let previous = self.usage.as_ref();
          let mut usage = parsed_usage;
          if json["usage"].get("input_tokens").is_none() {
            usage.prompt_tokens = previous.map_or(0, |usage| usage.prompt_tokens);
            usage.cached_tokens = previous.and_then(|usage| usage.cached_tokens);
          }
          usage.total_tokens = usage.prompt_tokens.saturating_add(usage.completion_tokens);
          events.push(StreamEvent::Usage { usage: usage.clone() });
          self.usage = Some(usage);
        }
      }
      "message_stop" => {
        if let Some(usage) = self.usage.take() {
          self.usage = Some(usage.into_final());
        }
        return true;
      }
      "error" => {
        events.push(parse_stream_error(json));
      }
      _ => {}
    }

    false
  }

  pub fn finish(&mut self) -> Vec<StreamEvent> {
    if self.finished {
      return Vec::new();
    }

    self.finished = true;
    self.flush_terminal_events()
  }

  fn flush_terminal_events(&mut self) -> Vec<StreamEvent> {
    let mut events = Vec::new();

    for block_state in self.tool_blocks.values_mut() {
      if !block_state.emitted {
        let arguments = if block_state.arguments.is_empty() {
          Value::Object(Map::new())
        } else {
          parse_json_string(&block_state.arguments)
        };

        events.push(StreamEvent::ToolCall {
          call_id: block_state.call_id.clone(),
          name: block_state.name.clone(),
          arguments,
          thought: block_state.thought.clone(),
        });

        block_state.emitted = true;
      }
    }

    emit_done_with_usage(
      &mut events,
      self.usage.as_ref(),
      self.finish_reason.clone().unwrap_or_else(|| "stop".to_string()),
    );

    events
  }
}

trait StreamingEventParser {
  fn push_frame(&mut self, frame: SseFrame) -> Result<Vec<StreamEvent>, StreamParseError>;
  fn finish(&mut self) -> Vec<StreamEvent>;
}

impl StreamingEventParser for OpenaiChatStreamParser {
  fn push_frame(&mut self, frame: SseFrame) -> Result<Vec<StreamEvent>, StreamParseError> {
    OpenaiChatStreamParser::push_frame(self, frame)
  }

  fn finish(&mut self) -> Vec<StreamEvent> {
    OpenaiChatStreamParser::finish(self)
  }
}

impl StreamingEventParser for OpenaiResponsesStreamParser {
  fn push_frame(&mut self, frame: SseFrame) -> Result<Vec<StreamEvent>, StreamParseError> {
    OpenaiResponsesStreamParser::push_frame(self, frame)
  }

  fn finish(&mut self) -> Vec<StreamEvent> {
    OpenaiResponsesStreamParser::finish(self)
  }
}

impl StreamingEventParser for AnthropicStreamParser {
  fn push_frame(&mut self, frame: SseFrame) -> Result<Vec<StreamEvent>, StreamParseError> {
    AnthropicStreamParser::push_frame(self, frame)
  }

  fn finish(&mut self) -> Vec<StreamEvent> {
    AnthropicStreamParser::finish(self)
  }
}

impl StreamingEventParser for GeminiStreamParser {
  fn push_frame(&mut self, frame: SseFrame) -> Result<Vec<StreamEvent>, StreamParseError> {
    GeminiStreamParser::push_frame(self, frame)
  }

  fn finish(&mut self) -> Vec<StreamEvent> {
    GeminiStreamParser::finish(self)
  }
}

fn run_parser<P: StreamingEventParser>(raw: &str, mut parser: P) -> Result<Vec<StreamEvent>, StreamParseError> {
  let frames = parse_sse_frames(raw);
  let mut events = Vec::new();

  for frame in frames {
    events.extend(parser.push_frame(frame)?);
  }
  events.extend(parser.finish());

  Ok(events)
}

pub fn parse_openai_chat_stream(raw: &str) -> Result<Vec<StreamEvent>, StreamParseError> {
  run_parser(raw, OpenaiChatStreamParser::default())
}

pub fn parse_openai_responses_stream(raw: &str) -> Result<Vec<StreamEvent>, StreamParseError> {
  run_parser(raw, OpenaiResponsesStreamParser::default())
}

pub fn parse_anthropic_stream(raw: &str) -> Result<Vec<StreamEvent>, StreamParseError> {
  run_parser(raw, AnthropicStreamParser::default())
}

pub fn parse_gemini_stream(raw: &str) -> Result<Vec<StreamEvent>, StreamParseError> {
  run_parser(raw, GeminiStreamParser::default())
}

#[cfg(test)]
mod tests {
  use serde_json::json;

  use super::*;

  fn frame(value: Value) -> SseFrame {
    SseFrame {
      event: None,
      data: value.to_string(),
    }
  }

  #[test]
  fn chat_reasoning_details_and_refusal_remain_diagnostic() {
    // OpenRouter reasoning tokens and OpenAI ChatCompletionChunk delta shapes.
    // https://openrouter.ai/docs/guides/best-practices/reasoning-tokens
    // https://developers.openai.com/api/reference/resources/chat
    for delta in [
      json!({"reasoning":"{\"ok\":true}","content":null}),
      json!({"reasoning_details":[{"type":"reasoning.text","text":"{\"ok\":true}","signature":"sig","index":0},{"type":"reasoning.summary","summary":"summary","index":1},{"type":"reasoning.encrypted","data":"opaque","index":2}],"content":null}),
      json!({"refusal":"I cannot assist with that request.","content":null}),
    ] {
      let mut parser = OpenaiChatStreamParser::default();
      let mut events = parser.push_frame(frame(json!({"id":"diagnostic","choices":[{"index":0,"delta":delta,"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}))).unwrap();
      events.extend(parser.finish());
      assert!(
        !events
          .iter()
          .any(|event| matches!(event, StreamEvent::TextDelta { .. }))
      );
      assert!(events.iter().any(|event| matches!(
        event,
        StreamEvent::ReasoningDelta { .. } | StreamEvent::RefusalDelta { .. }
      )));
      assert!(events.iter().any(
        |event| matches!(event, StreamEvent::Usage { usage } if usage.final_reported && usage.completion_tokens == 2)
      ));
      let encoded = super::super::encode_openai_chat_stream(&events);
      let decoded = parse_openai_chat_stream(&encoded).unwrap();
      assert!(
        !decoded
          .iter()
          .any(|event| matches!(event, StreamEvent::TextDelta { .. }))
      );
      assert!(decoded.iter().any(|event| matches!(
        event,
        StreamEvent::ReasoningDelta { .. } | StreamEvent::RefusalDelta { .. }
      )));
    }
  }

  #[test]
  fn responses_terminal_usage_is_observed_before_transport_eof() {
    for status in ["completed", "incomplete"] {
      let mut parser = OpenaiResponsesStreamParser::default();
      let events = parser.push_frame(frame(json!({"type":format!("response.{status}"),"response":{"id":"provider-id","status":status,"incomplete_details":if status == "incomplete" {json!({"reason":"max_output_tokens"})} else {Value::Null},"usage":{"input_tokens":3,"output_tokens":2,"total_tokens":5}}}))).unwrap();
      assert!(
        events
          .iter()
          .any(|event| matches!(event, StreamEvent::MessageStart { id:Some(id), .. } if id == "provider-id"))
      );
      assert!(events.iter().any(|event| matches!(event, StreamEvent::Usage { usage } if usage.final_reported && usage.prompt_tokens == 3 && usage.completion_tokens == 2)));
      assert!(events.iter().any(|event| matches!(event, StreamEvent::Done { finish_reason:Some(reason), .. } if reason == if status == "incomplete" { "length" } else { "stop" })));
      assert!(parser.finish().is_empty());
    }
  }

  #[test]
  fn partial_usage_and_clean_eof_are_not_authoritative_terminal_usage() {
    let mut parser = OpenaiChatStreamParser::default();
    let events = parser.push_frame(frame(json!({"id":"provider-id","choices":[{"delta":{},"finish_reason":null}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}))).unwrap();
    assert!(
      events
        .iter()
        .any(|event| matches!(event, StreamEvent::Usage { usage } if usage.reported && !usage.final_reported))
    );
    assert!(
      parser
        .finish()
        .iter()
        .all(|event| !matches!(event, StreamEvent::Usage { usage } if usage.final_reported))
    );
  }

  #[test]
  fn anthropic_output_delta_preserves_input_and_settles_only_at_message_stop() {
    let mut parser = AnthropicStreamParser::default();
    let start = parser.push_frame(frame(json!({"type":"message_start","message":{"id":"provider-id","usage":{"input_tokens":3,"cache_read_input_tokens":2,"output_tokens":0}}}))).unwrap();
    assert!(
      start.iter().any(
        |event| matches!(event, StreamEvent::Usage { usage } if usage.prompt_tokens == 5 && !usage.final_reported)
      )
    );
    let delta = parser
      .push_frame(frame(
        json!({"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":7}}),
      ))
      .unwrap();
    assert!(delta.iter().any(|event| matches!(event, StreamEvent::Usage { usage } if usage.prompt_tokens == 5 && usage.completion_tokens == 7 && !usage.final_reported)));
    let terminal = parser.push_frame(frame(json!({"type":"message_stop"}))).unwrap();
    assert!(terminal.iter().any(|event| matches!(event, StreamEvent::Usage { usage } if usage.prompt_tokens == 5 && usage.completion_tokens == 7 && usage.total_tokens == 12 && usage.final_reported)));
  }

  #[test]
  fn gemini_stream_should_preserve_tool_call_thought_signature_and_valid_ids() {
    let is_valid_id =
      |id: &str| !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');

    // 1. Single chunk with camelCase or snake_case thoughtSignature and parallel call without signature
    for (sig_key, sig_val) in [
      ("thoughtSignature", "sig_stream_camel"),
      ("thought_signature", "sig_stream_snake"),
    ] {
      let mut parser = GeminiStreamParser::default();
      let mut events = parser
        .push_frame(frame(json!({
          "responseId": "gem_sig",
          "modelVersion": "gemini-4-neon",
          "candidates": [{
            "content": {
              "role": "model",
              "parts": [
                { "text": "thinking", "thought": true },
                { "functionCall": { "name": "doc_search", "args": { "query": "a" } }, sig_key: sig_val },
                { "functionCall": { "name": "doc_read", "args": { "docId": "1" } } }
              ]
            },
            "finishReason": "STOP"
          }]
        })))
        .unwrap();
      events.extend(parser.finish());

      let tool_calls: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
          StreamEvent::ToolCall {
            call_id, name, thought, ..
          } => Some((call_id.as_str(), name.as_str(), thought.as_deref())),
          _ => None,
        })
        .collect();
      assert_eq!(tool_calls.len(), 2, "{sig_key}");
      assert_eq!(tool_calls[0].1, "doc_search");
      assert_eq!(tool_calls[0].2, Some(sig_val));
      assert!(is_valid_id(tool_calls[0].0), "invalid call_id: {}", tool_calls[0].0);
      assert_eq!(tool_calls[1].1, "doc_read");
      assert_eq!(tool_calls[1].2, None);
      assert!(is_valid_id(tool_calls[1].0), "invalid call_id: {}", tool_calls[1].0);
    }

    // 2. Separate SSE chunks delivering distinct functionCalls at part index 0 and explicit call_id preservation
    let mut parser = GeminiStreamParser::default();
    let mut events = parser
      .push_frame(frame(json!({
        "candidates": [{
          "content": {
            "role": "model",
            "parts": [
              { "functionCall": { "id": "fc_explicit_1", "name": "doc_search", "args": { "query": "first" } }, "thoughtSignature": "sig_chunk_1" }
            ]
          }
        }]
      })))
      .unwrap();
    events.extend(
      parser
        .push_frame(frame(json!({
          "candidates": [{
            "content": {
              "role": "model",
              "parts": [
                { "functionCall": { "name": "doc_search", "args": { "query": "second" } }, "thoughtSignature": "sig_chunk_2" }
              ]
            },
            "finishReason": "STOP"
          }]
        })))
        .unwrap(),
    );
    events.extend(parser.finish());

    let tool_calls: Vec<_> = events
      .iter()
      .filter_map(|event| match event {
        StreamEvent::ToolCall {
          call_id,
          name,
          arguments,
          thought,
        } => Some((call_id.as_str(), name.as_str(), arguments.clone(), thought.as_deref())),
        _ => None,
      })
      .collect();
    assert_eq!(tool_calls.len(), 2);
    assert_eq!(tool_calls[0].0, "fc_explicit_1");
    assert_eq!(tool_calls[0].2, json!({ "query": "first" }));
    assert_eq!(tool_calls[0].3, Some("sig_chunk_1"));
    assert!(is_valid_id(tool_calls[1].0), "invalid call_id: {}", tool_calls[1].0);
    assert_ne!(tool_calls[0].0, tool_calls[1].0);
    assert_eq!(tool_calls[1].2, json!({ "query": "second" }));
    assert_eq!(tool_calls[1].3, Some("sig_chunk_2"));
  }
}
