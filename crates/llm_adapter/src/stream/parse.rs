use std::collections::{BTreeMap, HashMap};

use serde_json::{Map, Value};

use super::{
  super::{
    core::{CoreUsage, ReasoningOrigin, StreamEvent},
    protocol::{
      ToolBatchError, check_tool_batch, map_anthropic_finish_reason, map_gemini_finish_reason,
      map_responses_finish_reason,
      openai::{RESPONSES_SUMMARY_SEPARATOR, chat_reasoning},
      usage_from_anthropic, usage_from_gemini, usage_from_openai, usage_from_responses,
    },
    utils::{
      get_first_str, get_first_str_or, get_str, get_str_or, get_u32, parse_json_ref, parse_json_string, stringify_json,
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

impl AnthropicToolBlockState {
  fn arguments(&self) -> Value {
    if self.arguments.is_empty() {
      Value::Object(Map::new())
    } else {
      parse_json_string(&self.arguments)
    }
  }

  fn emit(&mut self, events: &mut Vec<StreamEvent>) {
    events.push(StreamEvent::ToolCall {
      call_id: self.call_id.clone(),
      name: self.name.clone(),
      arguments: self.arguments(),
      thought: self.thought.clone(),
    });
    self.emitted = true;
  }
}

#[derive(Debug, Clone, Default)]
struct GeminiTextPartState {
  text: String,
  is_reasoning: bool,
  signature: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct GeminiToolCallState {
  call_id: String,
  name: String,
  arguments: String,
  signature: Option<String>,
  emitted: bool,
}

/// Ends a stream whose tool calls can not run: the usage seen so far, then the
/// rejection as its single terminal error, and no `Done`.
fn emit_rejected_batch(events: &mut Vec<StreamEvent>, usage: Option<&CoreUsage>, error: &ToolBatchError) {
  if let Some(usage) = usage {
    events.push(StreamEvent::Usage {
      usage: usage.clone().into_final(),
    });
  }
  events.push(StreamEvent::Error {
    message: error.to_string(),
    code: Some(error.code().to_string()),
  });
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

/// Terminal error for a stream whose transport ended before the protocol's
/// authoritative terminal event. Buffered tool calls are never flushed with it.
fn unexpected_eof_error() -> StreamEvent {
  StreamEvent::Error {
    message: "stream ended before the terminal event".to_string(),
    code: Some("unexpected_eof".to_string()),
  }
}

fn reasoning_signature(signature: &str, id: Option<&str>, redacted: bool, origin: ReasoningOrigin) -> StreamEvent {
  StreamEvent::ReasoningSignature {
    signature: Some(signature.to_string()),
    id: id.map(ToString::to_string),
    redacted,
    origin: Some(origin),
  }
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
  /// Call ids in the order they first appeared, which is the order calls
  /// complete in.
  call_order: Vec<String>,
  /// Why the tool calls of this response can not run. The stream still reads
  /// usage to its end, then ends with this error instead of `Done`.
  rejected: Option<ToolBatchError>,
}

/// The arguments field of a Chat tool call as text: a string is taken as is,
/// any other JSON value keeps its JSON text so a wrong type stays visible to
/// argument decoding instead of becoming an empty object.
fn chat_arguments_text(function: &Value) -> Option<String> {
  match function.get("arguments")? {
    Value::Null => None,
    Value::String(text) => Some(text.clone()),
    other => Some(other.to_string()),
  }
}

impl OpenaiChatStreamParser {
  fn track_call(&mut self, call_id: &str) {
    if !self.tool_calls.contains_key(call_id) {
      self.call_order.push(call_id.to_string());
    }
  }

  fn emit_pending_calls(&mut self, events: &mut Vec<StreamEvent>) {
    for call_id in &self.call_order {
      if let Some(state) = self.tool_calls.get_mut(call_id) {
        maybe_emit_tool_call(events, call_id, state);
      }
    }
  }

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
      // An upstream error is the single authoritative terminal: buffered tool
      // calls are dropped and no `Done` follows.
      self.finished = true;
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

    if self.rejected.is_none()
      && let Some(choices) = json.get("choices").and_then(Value::as_array)
    {
      for choice in choices {
        if let Err(error) = self.handle_choice(choice, &mut events) {
          self.rejected = Some(error);
          break;
        }
      }
    }

    if let Some(raw) = json.get("usage").filter(|usage| !usage.is_null()) {
      let parsed_usage = merge_openai_usage(self.usage.as_ref(), raw);
      let usage = if self.finish_reason.is_some() || self.rejected.is_some() {
        parsed_usage.into_final()
      } else {
        parsed_usage
      };
      events.push(StreamEvent::Usage { usage: usage.clone() });
      self.usage = Some(usage);
    }

    Ok(events)
  }

  fn handle_choice(&mut self, choice: &Value, events: &mut Vec<StreamEvent>) -> Result<(), ToolBatchError> {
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
          self.merge_tool_call_delta(tool_call, events)?;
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
      let tool_calls = match message_tool_calls {
        Value::Array(tool_calls) => tool_calls.as_slice(),
        Value::Object(_) => std::slice::from_ref(message_tool_calls),
        _ => &[],
      };
      // A complete batch is checked whole before any of it merges: merging
      // would fold a repeated id into one call.
      let batch: Vec<_> = tool_calls
        .iter()
        .filter(|tool_call| tool_call.is_object())
        .map(|tool_call| {
          (
            get_first_str(tool_call, &["id", "call_id"]),
            self.snapshot_arguments(tool_call),
          )
        })
        .collect();
      check_tool_batch(batch.iter().map(|(id, arguments)| (*id, arguments)))?;
      for tool_call in tool_calls {
        self.merge_tool_call_snapshot(tool_call)?;
      }
    }

    if let Some(reason) = get_str(choice, "finish_reason") {
      self.finish_reason = Some(reason.to_string());
      if reason == "tool_calls" {
        self.emit_pending_calls(events);
      }
    }
    Ok(())
  }

  /// Binds a wire `index` to its call id. Two indices naming one id are two
  /// calls that could not be told apart.
  fn bind_index(&mut self, index: Option<i64>, call_id: &str) -> Result<(), ToolBatchError> {
    let Some(index) = index else {
      return Ok(());
    };
    if self
      .index_to_call_id
      .iter()
      .any(|(bound, bound_id)| *bound != index && bound_id == call_id)
    {
      return Err(ToolBatchError::RepeatedId(call_id.to_string()));
    }
    self.index_to_call_id.insert(index, call_id.to_string());
    Ok(())
  }

  /// The arguments a complete call will carry once merged: those it states,
  /// else those its deltas streamed.
  fn snapshot_arguments(&self, tool_call: &Value) -> Value {
    let function = tool_call.get("function").unwrap_or(&Value::Null);
    match function.get("arguments") {
      Some(Value::String(text)) => parse_json_string(text),
      Some(other) => other.clone(),
      None => {
        let call_id = self.resolve_tool_call_id(
          tool_call.get("index").and_then(Value::as_i64),
          get_first_str(tool_call, &["id", "call_id"]).map(ToString::to_string),
          get_str(function, "name").map(ToString::to_string),
        );
        self
          .tool_calls
          .get(&call_id)
          .filter(|state| !state.arguments.is_empty())
          .map_or_else(
            || Value::Object(Map::new()),
            |state| parse_json_string(&state.arguments),
          )
      }
    }
  }

  fn merge_tool_call_delta(&mut self, tool_call: &Value, events: &mut Vec<StreamEvent>) -> Result<(), ToolBatchError> {
    let index = tool_call.get("index").and_then(Value::as_i64);
    let explicit_call_id = get_first_str(tool_call, &["id", "call_id"]).map(ToString::to_string);
    let function = tool_call.get("function").unwrap_or(&Value::Null);
    let name = get_str(function, "name").map(ToString::to_string);

    let call_id = self.resolve_tool_call_id(index, explicit_call_id, name.clone());
    self.bind_index(index, &call_id)?;

    let arguments_delta = chat_arguments_text(function).unwrap_or_default();
    let thought = get_str(tool_call, "thought").map(ToString::to_string);

    events.push(StreamEvent::ToolCallDelta {
      call_id: call_id.clone(),
      name: name.clone(),
      arguments_delta: arguments_delta.clone(),
    });

    self.track_call(&call_id);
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
    Ok(())
  }

  fn merge_legacy_function_call_delta(&mut self, function_call: &Value, events: &mut Vec<StreamEvent>) {
    if !function_call.is_object() {
      return;
    }

    let explicit_call_id = get_first_str(function_call, &["id", "call_id"]).map(ToString::to_string);
    let name = get_str(function_call, "name").map(ToString::to_string);
    let call_id = self.resolve_tool_call_id(Some(0), explicit_call_id, name.clone());
    self.index_to_call_id.insert(0, call_id.clone());

    let arguments_delta = chat_arguments_text(function_call).unwrap_or_default();

    events.push(StreamEvent::ToolCallDelta {
      call_id: call_id.clone(),
      name: name.clone(),
      arguments_delta: arguments_delta.clone(),
    });

    self.track_call(&call_id);
    let state = self.tool_calls.entry(call_id).or_default();
    if let Some(name) = name {
      state.name = Some(name);
    }
    if !arguments_delta.is_empty() {
      state.arguments.push_str(&arguments_delta);
    }
  }

  fn merge_tool_call_snapshot(&mut self, tool_call: &Value) -> Result<(), ToolBatchError> {
    if !tool_call.is_object() {
      return Ok(());
    }

    let index = tool_call.get("index").and_then(Value::as_i64);
    let explicit_call_id = get_first_str(tool_call, &["id", "call_id"]).map(ToString::to_string);
    let function = tool_call.get("function").unwrap_or(&Value::Null);
    let name = get_str(function, "name").map(ToString::to_string);
    let call_id = self.resolve_tool_call_id(index, explicit_call_id, name.clone());
    self.bind_index(index, &call_id)?;

    let arguments = chat_arguments_text(function);
    let thought = get_str(tool_call, "thought").map(ToString::to_string);

    self.track_call(&call_id);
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
    Ok(())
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
            Some(format!("{trimmed}:{}", index.unwrap_or(0)))
          }
        })
      })
      .unwrap_or_else(|| format!("call_{}", index.unwrap_or(self.tool_calls.len() as i64)))
  }

  /// Ends the stream at transport EOF. A stream that never reported a
  /// `finish_reason` (nor `[DONE]`) was cut off and ends with an
  /// `unexpected_eof` error instead of `Done`.
  pub fn finish(&mut self) -> Vec<StreamEvent> {
    if self.finished {
      return Vec::new();
    }

    self.finished = true;
    if self.finish_reason.is_none() && self.rejected.is_none() {
      return vec![unexpected_eof_error()];
    }
    self.flush_terminal_events()
  }

  fn flush_terminal_events(&mut self) -> Vec<StreamEvent> {
    let mut events = Vec::new();

    if let Some(error) = &self.rejected {
      emit_rejected_batch(&mut events, self.usage.as_ref(), error);
      return events;
    }

    self.emit_pending_calls(&mut events);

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
  /// `function_call` output item id (`fc_*`) -> `call_id`, learned from
  /// `response.output_item.added`; argument delta/done events only carry the
  /// item id.
  item_call_ids: HashMap<String, String>,
  /// `output_index` -> `call_id` for providers that omit `item_id`.
  output_call_ids: HashMap<u64, String>,
  /// Reasoning items reported so far, keyed by item id or output index, and
  /// whether their ciphertext was part of the report.
  reasoning_items: HashMap<String, bool>,
  /// `(item_id, summary_index)` of the last reasoning summary delta, to
  /// separate the parts of a multi-part summary.
  reasoning_summary: Option<(String, u64)>,
  /// Each `function_call` item completed so far: its item key, call id and
  /// arguments, the batch the stream is checked against.
  completed_calls: Vec<(String, String, Value)>,
  /// Why the tool calls of this response can not run. The stream still reads
  /// usage to its end, then ends with this error instead of `Done`.
  rejected: Option<ToolBatchError>,
}

impl OpenaiResponsesStreamParser {
  pub fn push_frame(&mut self, frame: SseFrame) -> Result<Vec<StreamEvent>, StreamParseError> {
    if self.finished {
      return Ok(Vec::new());
    }

    if frame.data == "[DONE]" {
      self.finished = true;
      return Ok(self.flush_terminal_events(true));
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

    let terminal = matches!(
      event_name,
      "response.completed" | "response.incomplete" | "response.failed" | "response.error" | "error"
    );
    if self.rejected.is_none() || terminal {
      self.handle_event(event_name, &json, &mut events);
    }
    match event_name {
      "response.completed" | "response.incomplete" => {
        if let Some(usage) = self.usage.take() {
          self.usage = Some(usage.into_final());
        }
        // An incomplete response may stop inside a call's arguments: only
        // calls that already completed are executable.
        events.extend(self.flush_terminal_events(event_name == "response.completed"));
        self.finished = true;
      }
      "response.failed" | "response.error" | "error" => {
        // A failure is the single authoritative terminal: drop buffered tool
        // calls and never report `Done`.
        if let Some(usage) = self.usage.take() {
          let usage = usage.into_final();
          events.push(StreamEvent::Usage { usage: usage.clone() });
          self.usage = Some(usage);
        }
        let payload = if event_name == "response.failed" {
          json.get("response").unwrap_or(&Value::Null)
        } else {
          &json
        };
        events.push(parse_stream_error(payload));
        self.finished = true;
      }
      _ => {}
    }

    Ok(events)
  }

  /// Resolves the `call_id` of a function call argument event, which may
  /// identify its item only by `item_id` or `output_index`.
  fn resolve_event_call_id(&self, json: &Value) -> String {
    if let Some(call_id) = get_str(json, "call_id") {
      return call_id.to_string();
    }
    let item_id = get_str(json, "item_id");
    if let Some(call_id) = item_id.and_then(|item_id| self.item_call_ids.get(item_id)) {
      return call_id.clone();
    }
    let output_index = json.get("output_index").and_then(Value::as_u64);
    if let Some(call_id) = output_index.and_then(|index| self.output_call_ids.get(&index)) {
      return call_id.clone();
    }
    match (item_id, output_index) {
      (Some(item_id), _) => item_id.to_string(),
      (None, Some(index)) => format!("output_{index}"),
      (None, None) => format!("call_{}", self.tool_calls.len()),
    }
  }

  /// Resolves the `call_id` of a `function_call` output item and remembers its
  /// item id and output index for the argument events that follow.
  fn register_function_call_item(&mut self, json: &Value, item: &Value) -> String {
    let item_id = get_str(item, "id");
    let output_index = json.get("output_index").and_then(Value::as_u64);
    let call_id = get_str(item, "call_id")
      .map(ToString::to_string)
      .or_else(|| item_id.and_then(|item_id| self.item_call_ids.get(item_id).cloned()))
      .or_else(|| output_index.and_then(|index| self.output_call_ids.get(&index).cloned()))
      .or_else(|| item_id.map(ToString::to_string))
      .unwrap_or_else(|| match output_index {
        Some(index) => format!("output_{index}"),
        None => format!("call_{}", self.tool_calls.len()),
      });
    if let Some(item_id) = item_id {
      self.item_call_ids.insert(item_id.to_string(), call_id.clone());
    }
    if let Some(index) = output_index {
      self.output_call_ids.insert(index, call_id.clone());
    }
    call_id
  }

  /// Reports the continuation state of a `reasoning` item. `key` identifies
  /// the item across the stream and the final `response.completed` output: its
  /// id, else its output index. An item is reported once with its ciphertext;
  /// an id-only item is reported without one and again once the ciphertext
  /// arrives.
  fn handle_reasoning_item(&mut self, item: &Value, key: Option<String>, events: &mut Vec<StreamEvent>) {
    let encrypted_content = get_str(item, "encrypted_content").filter(|value| !value.is_empty());
    let id = get_str(item, "id");
    if encrypted_content.is_none() && id.is_none() {
      return;
    }
    let key = id.map(ToString::to_string).or(key);
    if let Some(key) = &key {
      match self.reasoning_items.get(key) {
        Some(true) => return,
        Some(false) if encrypted_content.is_none() => return,
        _ => {}
      }
      self.reasoning_items.insert(key.clone(), encrypted_content.is_some());
    }
    events.push(StreamEvent::ReasoningSignature {
      signature: encrypted_content.map(ToString::to_string),
      id: id.map(ToString::to_string),
      redacted: false,
      origin: Some(ReasoningOrigin::OpenaiResponses),
    });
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
      "response.reasoning.delta" | "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" => {
        let reasoning = get_first_str_or(json, &["delta", "text"], "");
        if event_name == "response.reasoning_summary_text.delta" && !reasoning.is_empty() {
          let item_id = get_str_or(json, "item_id", "").to_string();
          let summary_index = json.get("summary_index").and_then(Value::as_u64).unwrap_or_default();
          let next_part = matches!(
            &self.reasoning_summary,
            Some((previous_item, previous_index)) if *previous_item == item_id && *previous_index != summary_index
          );
          if next_part {
            events.push(StreamEvent::ReasoningDelta {
              text: RESPONSES_SUMMARY_SEPARATOR.to_string(),
            });
          }
          self.reasoning_summary = Some((item_id, summary_index));
        }
        if !reasoning.is_empty() {
          events.push(StreamEvent::ReasoningDelta {
            text: reasoning.to_string(),
          });
        }
      }
      "response.function_call_arguments.delta" | "response.function_call.delta" => {
        let call_id = self.resolve_event_call_id(json);
        let delta = get_first_str_or(json, &["delta", "arguments_delta", "arguments"], "").to_string();

        let state = self.tool_calls.entry(call_id.clone()).or_default();
        if let Some(name) = get_str(json, "name") {
          state.name = Some(name.to_string());
        }
        if !delta.is_empty() {
          state.arguments.push_str(&delta);
        }

        events.push(StreamEvent::ToolCallDelta {
          call_id,
          name: state.name.clone(),
          arguments_delta: delta,
        });
      }
      "response.function_call_arguments.done" | "response.function_call.done" => {
        let call_id = self.resolve_event_call_id(json);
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
            let call_id = self.register_function_call_item(json, &item);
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
            let call_id = get_first_str_or(&item, &["call_id", "id"], "call_0").to_string();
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
        match get_str_or(&item, "type", "") {
          "function_call" => {
            let call_id = self.register_function_call_item(json, &item);
            let state = self.tool_calls.entry(call_id.clone()).or_default();
            if let Some(name) = get_str(&item, "name") {
              state.name = Some(name.to_string());
            }
            if let Some(arguments) = get_str(&item, "arguments") {
              state.arguments = arguments.to_string();
            }
            let arguments = match item.get("arguments") {
              Some(Value::Null) => Value::Null,
              _ if state.arguments.is_empty() => Value::Object(Map::new()),
              _ => parse_json_string(&state.arguments),
            };
            let key = get_str(&item, "id")
              .map(ToString::to_string)
              .or_else(|| {
                json
                  .get("output_index")
                  .and_then(Value::as_u64)
                  .map(|index| format!("output:{index}"))
              })
              .unwrap_or_else(|| call_id.clone());
            if !self.completed_calls.iter().any(|(completed, ..)| *completed == key) {
              self.completed_calls.push((key, call_id.clone(), arguments));
            }
            if let Err(error) = check_tool_batch(
              self
                .completed_calls
                .iter()
                .map(|(_, call_id, arguments)| (Some(call_id.as_str()), arguments)),
            ) {
              self.rejected = Some(error);
              return;
            }
            let state = self.tool_calls.entry(call_id.clone()).or_default();
            maybe_emit_tool_call(events, &call_id, state);
          }
          "reasoning" => {
            let key = json
              .get("output_index")
              .and_then(Value::as_u64)
              .map(|index| format!("output:{index}"));
            self.handle_reasoning_item(&item, key, events);
          }
          _ => {}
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
          .filter(|usage| !usage.is_null())
          .map(|usage| usage_from_responses(Some(usage), 0, 0))
        {
          self.usage = Some(parsed_usage);
        }
        // Some servers only report `encrypted_content` in the final response.
        if event_name == "response.completed"
          && let Some(output) = response.get("output").and_then(Value::as_array)
        {
          for (index, item) in output.iter().enumerate() {
            if get_str(item, "type") == Some("reasoning") {
              self.handle_reasoning_item(item, Some(format!("output:{index}")), events);
            }
          }
        }
      }
      _ => {}
    }
  }

  /// Ends the stream at transport EOF. Without `response.completed`,
  /// `response.incomplete` or `[DONE]` the stream was cut off: it ends with an
  /// `unexpected_eof` error and buffered tool calls are dropped.
  pub fn finish(&mut self) -> Vec<StreamEvent> {
    if self.finished {
      return Vec::new();
    }

    self.finished = true;
    if let Some(error) = &self.rejected {
      let mut events = Vec::new();
      emit_rejected_batch(&mut events, self.usage.as_ref(), error);
      return events;
    }
    vec![unexpected_eof_error()]
  }

  fn flush_terminal_events(&mut self, flush_pending_tool_calls: bool) -> Vec<StreamEvent> {
    let mut events = Vec::new();

    if let Some(error) = &self.rejected {
      emit_rejected_batch(&mut events, self.usage.as_ref(), error);
      return events;
    }

    if flush_pending_tool_calls {
      for (call_id, state) in &mut self.tool_calls {
        maybe_emit_tool_call(&mut events, call_id, state);
      }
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
  /// Thinking block index -> signature accumulated from `signature_delta`,
  /// emitted when the block stops.
  thinking_signatures: HashMap<i64, String>,
  /// Why the tool calls of this response can not run. The stream still reads
  /// usage to its end, then ends with this error instead of `Done`.
  rejected: Option<ToolBatchError>,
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
  /// Function calls by slot. Gemini frames carry only new parts, indexed from
  /// 0 in every frame, so each new call takes the next free slot.
  tool_calls: BTreeMap<usize, GeminiToolCallState>,
  next_tool_slot: usize,
  /// Slot of the function call that is the preceding part (across frames),
  /// which a following signature-only part belongs to.
  last_call_slot: Option<usize>,
  citation_by_index: BTreeMap<usize, String>,
  /// Why the tool calls of this response can not run. The stream still reads
  /// usage to its end, then ends with this error instead of `Done`.
  rejected: Option<ToolBatchError>,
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

    if json.get("error").is_some() {
      // An upstream error is the single authoritative terminal: buffered tool
      // calls are dropped and no `Done` follows.
      self.finished = true;
      events.push(parse_stream_error(&json));
      return Ok(events);
    }

    if self.stream_id.is_none() {
      self.stream_id = get_first_str(&json, &["responseId", "id"]).map(ToString::to_string);
    }
    if self.stream_model.is_none() {
      self.stream_model = get_first_str(&json, &["modelVersion", "model"]).map(ToString::to_string);
    }
    if let Some(raw) = json.get("usageMetadata").filter(|usage| !usage.is_null()) {
      self.usage = Some(merge_gemini_usage(self.usage.as_ref(), raw));
    }

    if !self.started && (self.stream_id.is_some() || self.stream_model.is_some() || json.get("candidates").is_some()) {
      events.push(StreamEvent::MessageStart {
        id: self.stream_id.clone(),
        model: self.stream_model.clone(),
      });
      self.started = true;
    }

    if self.rejected.is_none()
      && let Some(candidates) = json.get("candidates").and_then(Value::as_array)
      && let Some(candidate) = candidates.first()
      && let Err(error) = self.handle_candidate(candidate, &mut events)
    {
      self.rejected = Some(error);
    }
    if let Some(usage) = self.usage.take() {
      let usage = if self.finish_reason.is_some() || self.rejected.is_some() {
        usage.into_final()
      } else {
        usage
      };
      events.push(StreamEvent::Usage { usage: usage.clone() });
      self.usage = Some(usage);
    }

    Ok(events)
  }

  fn handle_candidate(&mut self, candidate: &Value, events: &mut Vec<StreamEvent>) -> Result<(), ToolBatchError> {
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
      // The calls of one frame are distinct parts: check them as a batch
      // before an explicit id merges two of them into one slot.
      let empty = Value::Object(Map::new());
      check_tool_batch(
        parts
          .iter()
          .filter_map(|part| part.get("functionCall").or_else(|| part.get("function_call")))
          .map(|call| {
            (
              get_first_str(call, &["id", "callId", "call_id"]),
              call.get("args").unwrap_or(&empty),
            )
          }),
      )?;
      for (index, part) in parts.iter().enumerate() {
        self.handle_part(index, part, events);
      }
    }
    Ok(())
  }

  fn handle_part(&mut self, index: usize, part: &Value, events: &mut Vec<StreamEvent>) {
    let signature = get_first_str(part, &["thoughtSignature", "thought_signature"]);
    if let Some(text) = get_str(part, "text") {
      let is_thought = part.get("thought").and_then(Value::as_bool).unwrap_or(false);
      // An empty answer part only carrying a signature belongs to the function
      // call right before it, like a signature-only part.
      if text.is_empty()
        && !is_thought
        && let Some(signature) = signature
        && self.attach_signature_to_previous_call(signature)
      {
        return;
      }
      self.last_call_slot = None;
      let mut content = Vec::new();
      let state = self.text_parts.entry(index).or_default();
      if state.is_reasoning != is_thought {
        // Switching between thought and answer text starts a new part: the
        // previous text is no longer a prefix baseline.
        state.text.clear();
        state.signature = None;
        state.is_reasoning = is_thought;
      }
      let delta = diff_stream_text(&state.text, text);
      state.text = text.to_string();
      if !delta.is_empty() {
        if is_thought {
          content.push(StreamEvent::ReasoningDelta { text: delta });
        } else {
          content.push(StreamEvent::TextDelta { text: delta });
        }
      }
      // The signature follows the content of the part that carries it.
      if let Some(signature) = signature
        && state.signature.as_deref() != Some(signature)
      {
        state.signature = Some(signature.to_string());
        let origin = if is_thought {
          ReasoningOrigin::GeminiThought
        } else {
          ReasoningOrigin::GeminiPartSignature
        };
        content.push(reasoning_signature(signature, None, false, origin));
      }
      self.emit_content(events, content);
      return;
    }

    let function_call = part.get("functionCall").or_else(|| part.get("function_call"));
    if let Some(function_call) = function_call {
      let name = get_str(function_call, "name").unwrap_or_default().to_string();
      let explicit_id = get_first_str(function_call, &["id", "callId", "call_id"]);
      let existing_slot = explicit_id.and_then(|explicit_id| {
        self
          .tool_calls
          .iter()
          .find(|(_, state)| state.call_id == explicit_id)
          .map(|(slot, _)| *slot)
      });
      let slot = existing_slot.unwrap_or_else(|| {
        let slot = index.max(self.next_tool_slot);
        self.next_tool_slot = slot + 1;
        slot
      });
      let call_id = explicit_id.map(ToString::to_string).unwrap_or_else(|| {
        if name.is_empty() {
          format!("call_{slot}")
        } else {
          format!("{name}:{slot}")
        }
      });
      self.last_call_slot = Some(slot);
      let next_arguments = stringify_json(function_call.get("args").unwrap_or(&Value::Object(Map::new())));
      let state = self.tool_calls.entry(slot).or_default();
      let delta = diff_stream_text(&state.arguments, &next_arguments);
      state.call_id = call_id.clone();
      state.name = name.clone();
      state.arguments = next_arguments;
      if let Some(signature) = signature {
        state.signature = Some(signature.to_string());
      }
      if !delta.is_empty() || !state.emitted {
        events.push(StreamEvent::ToolCallDelta {
          call_id,
          name: Some(name),
          arguments_delta: delta,
        });
      }
      return;
    }

    if let Some(function_response) = part.get("functionResponse").or_else(|| part.get("function_response")) {
      let name = get_str(function_response, "name").unwrap_or("call");
      let response = function_response.get("response").unwrap_or(&Value::Null);
      let output = response.get("output").cloned().unwrap_or_else(|| response.clone());
      let is_error = response.get("is_error").and_then(Value::as_bool);
      events.push(StreamEvent::ToolResult {
        call_id: get_first_str(response, &["call_id", "callId"])
          .map(ToString::to_string)
          .unwrap_or_else(|| format!("{name}:{index}")),
        output,
        is_error,
      });
      self.last_call_slot = None;
      return;
    }

    // A signature-only part belongs to the part before it: a function call
    // still waiting for its signature, otherwise whatever was streamed last.
    let Some(signature) = signature else {
      return;
    };
    if self.attach_signature_to_previous_call(signature) {
      return;
    }
    let signature = reasoning_signature(signature, None, false, ReasoningOrigin::GeminiPartSignature);
    self.emit_content(events, vec![signature]);
  }

  fn attach_signature_to_previous_call(&mut self, signature: &str) -> bool {
    if let Some(state) = self.last_call_slot.and_then(|slot| self.tool_calls.get_mut(&slot))
      && !state.emitted
      && state.signature.is_none()
    {
      state.signature = Some(signature.to_string());
      return true;
    }
    false
  }

  /// Streams content in part order. A function call's place is its first
  /// `ToolCallDelta`, so nothing waits behind a call that is still buffered.
  fn emit_content(&mut self, events: &mut Vec<StreamEvent>, content: Vec<StreamEvent>) {
    events.extend(content);
  }

  /// The `ToolCall` of a buffered function call, followed by its thought
  /// signature.
  fn release_call(state: &mut GeminiToolCallState, events: &mut Vec<StreamEvent>) {
    if state.emitted {
      return;
    }
    let arguments = if state.arguments.is_empty() {
      Value::Object(Map::new())
    } else {
      parse_json_string(&state.arguments)
    };
    events.push(StreamEvent::ToolCall {
      call_id: state.call_id.clone(),
      name: state.name.clone(),
      arguments,
      thought: None,
    });
    if let Some(signature) = &state.signature {
      events.push(reasoning_signature(
        signature,
        None,
        false,
        ReasoningOrigin::GeminiPartSignature,
      ));
    }
    state.emitted = true;
  }

  /// Ends the stream at transport EOF. Gemini has no terminal event besides
  /// a candidate `finishReason` (or `[DONE]`): without one the stream was cut
  /// off and ends with an `unexpected_eof` error, dropping buffered tool calls.
  pub fn finish(&mut self) -> Vec<StreamEvent> {
    if self.finished {
      return Vec::new();
    }

    self.finished = true;
    if self.finish_reason.is_none() && self.rejected.is_none() {
      return vec![unexpected_eof_error()];
    }
    self.flush_terminal_events()
  }

  fn flush_terminal_events(&mut self) -> Vec<StreamEvent> {
    let mut events = Vec::new();
    if let Some(error) = &self.rejected {
      emit_rejected_batch(&mut events, self.usage.as_ref(), error);
      return events;
    }
    let has_tool_calls = !self.tool_calls.is_empty();

    for state in self.tool_calls.values_mut() {
      Self::release_call(state, &mut events);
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

/// Applies a cumulative usage report over the usage seen so far, field by
/// field: a count the report omits or sends as `null` keeps its earlier value,
/// an explicit count (zero included) replaces it.
fn merge_openai_usage(previous: Option<&CoreUsage>, raw: &Value) -> CoreUsage {
  let fresh = usage_from_openai(Some(raw), 0, 0);
  let Some(previous) = previous else {
    return fresh;
  };
  let prompt_tokens = get_u32(raw, "prompt_tokens").unwrap_or(previous.prompt_tokens);
  let completion_tokens = get_u32(raw, "completion_tokens").unwrap_or(previous.completion_tokens);
  CoreUsage {
    prompt_tokens,
    completion_tokens,
    total_tokens: get_u32(raw, "total_tokens").unwrap_or(prompt_tokens.saturating_add(completion_tokens)),
    cached_tokens: fresh.cached_tokens.or(previous.cached_tokens),
    cache_write_tokens: fresh.cache_write_tokens.or(previous.cache_write_tokens),
    reasoning_tokens: fresh.reasoning_tokens.or(previous.reasoning_tokens),
    reported: true,
    final_reported: false,
  }
}

/// Field by field merge of a Gemini `usageMetadata` snapshot, as for
/// [`merge_openai_usage`].
fn merge_gemini_usage(previous: Option<&CoreUsage>, raw: &Value) -> CoreUsage {
  let fresh = usage_from_gemini(Some(raw), 0, 0);
  let Some(previous) = previous else {
    return fresh;
  };
  let present = |key: &str| get_u32(raw, key);
  let prompt_tokens = present("promptTokenCount").unwrap_or(previous.prompt_tokens);
  let completion_tokens = present("candidatesTokenCount").unwrap_or(previous.completion_tokens);
  let reasoning_tokens = match present("thoughtsTokenCount") {
    Some(count) => (count > 0).then_some(count),
    None => previous.reasoning_tokens,
  };
  let cached_tokens = match present("cachedContentTokenCount") {
    Some(count) => (count > 0).then_some(count),
    None => previous.cached_tokens,
  };
  CoreUsage {
    prompt_tokens,
    completion_tokens,
    total_tokens: present("totalTokenCount").unwrap_or(
      prompt_tokens
        .saturating_add(completion_tokens)
        .saturating_add(reasoning_tokens.unwrap_or_default()),
    ),
    cached_tokens,
    cache_write_tokens: None,
    reasoning_tokens,
    reported: true,
    final_reported: false,
  }
}

/// Merges a `message_delta` usage into the usage seen so far. Anthropic
/// reports cumulative counts; each count the delta omits or sends as `null`
/// keeps its earlier value.
fn merge_anthropic_delta_usage(previous: Option<&CoreUsage>, delta: &Value) -> CoreUsage {
  let previous = previous.cloned().unwrap_or_default();
  let input = get_u32(delta, "input_tokens").unwrap_or_else(|| previous.uncached_prompt_tokens());
  let read = get_u32(delta, "cache_read_input_tokens").unwrap_or(previous.cached_tokens.unwrap_or_default());
  let write = get_u32(delta, "cache_creation_input_tokens").unwrap_or(previous.cache_write_tokens.unwrap_or_default());
  let output = get_u32(delta, "output_tokens").unwrap_or(previous.completion_tokens);
  let prompt_tokens = input.saturating_add(read).saturating_add(write);
  CoreUsage {
    prompt_tokens,
    completion_tokens: output,
    total_tokens: prompt_tokens.saturating_add(output),
    cached_tokens: (read > 0).then_some(read),
    cache_write_tokens: (write > 0).then_some(write),
    reasoning_tokens: previous.reasoning_tokens,
    reported: true,
    final_reported: false,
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

    if event_name == "error" {
      // An upstream error is the single authoritative terminal: buffered tool
      // calls are dropped and no `Done` follows.
      self.finished = true;
      events.push(parse_stream_error(&json));
      return Ok(events);
    }

    let terminal_or_usage = matches!(event_name, "message_delta" | "message_stop");
    if (self.rejected.is_none() || terminal_or_usage) && self.handle_event(event_name, &json, &mut events) {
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
            .filter(|usage| !usage.is_null())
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
            let call_id = get_first_str_or(&block, &["id"], "call_0").to_string();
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
          "thinking" => {
            if let Some(signature) = get_str(&block, "signature")
              && !signature.is_empty()
            {
              self.thinking_signatures.insert(index, signature.to_string());
            }
          }
          "redacted_thinking" => {
            if let Some(data) = get_str(&block, "data") {
              events.push(reasoning_signature(data, None, true, ReasoningOrigin::Anthropic));
            }
          }
          "tool_result" => {
            let call_id = get_first_str_or(&block, &["tool_use_id", "id"], "call_0").to_string();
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
          "signature_delta" => {
            if let Some(signature) = get_str(&delta, "signature") {
              self.thinking_signatures.entry(index).or_default().push_str(signature);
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
        if let Some(signature) = self.thinking_signatures.remove(&index)
          && !signature.is_empty()
        {
          events.push(reasoning_signature(&signature, None, false, ReasoningOrigin::Anthropic));
        }
        if self.tool_blocks.get(&index).is_some_and(|block| !block.emitted) {
          // The calls completed so far and this one form the batch to check.
          if let Err(error) = self.check_blocks(|block_index, block| block.emitted || *block_index == index) {
            self.rejected = Some(error);
          } else if let Some(block_state) = self.tool_blocks.get_mut(&index) {
            block_state.emit(events);
          }
        }
      }
      "message_delta" => {
        if let Some(delta) = json.get("delta")
          && let Some(reason) = get_str(delta, "stop_reason")
        {
          self.finish_reason = Some(map_anthropic_finish_reason(reason));
        }

        if let Some(delta) = json.get("usage").filter(|usage| !usage.is_null()) {
          let usage = merge_anthropic_delta_usage(self.usage.as_ref(), delta);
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
      _ => {}
    }

    false
  }

  /// Ends the stream at transport EOF. Without `message_stop` (or `[DONE]`)
  /// the stream was cut off: it ends with an `unexpected_eof` error and
  /// buffered tool calls are dropped.
  pub fn finish(&mut self) -> Vec<StreamEvent> {
    if self.finished {
      return Vec::new();
    }

    self.finished = true;
    if let Some(error) = &self.rejected {
      let mut events = Vec::new();
      emit_rejected_batch(&mut events, self.usage.as_ref(), error);
      return events;
    }
    vec![unexpected_eof_error()]
  }

  /// [`check_tool_batch`] over the tool blocks `include` selects.
  fn check_blocks(&self, include: impl Fn(&i64, &AnthropicToolBlockState) -> bool) -> Result<(), ToolBatchError> {
    let mut blocks: Vec<_> = self
      .tool_blocks
      .iter()
      .filter(|(index, block)| include(index, block))
      .collect();
    blocks.sort_by_key(|(index, _)| **index);
    let batch: Vec<_> = blocks
      .into_iter()
      .map(|(_, block)| (block.call_id.as_str(), block.arguments()))
      .collect();
    check_tool_batch(batch.iter().map(|(call_id, arguments)| (Some(*call_id), arguments)))
  }

  fn flush_terminal_events(&mut self) -> Vec<StreamEvent> {
    let mut events = Vec::new();

    if self.rejected.is_none()
      && let Err(error) = self.check_blocks(|_, _| true)
    {
      self.rejected = Some(error);
    }
    if let Some(error) = &self.rejected {
      emit_rejected_batch(&mut events, self.usage.as_ref(), error);
      return events;
    }

    let mut pending: Vec<_> = self
      .tool_blocks
      .iter_mut()
      .filter(|(_, block)| !block.emitted)
      .collect();
    pending.sort_by_key(|(index, _)| **index);
    for (_, block_state) in pending {
      block_state.emit(&mut events);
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
  fn anthropic_cache_write_usage_survives_output_delta() {
    let mut parser = AnthropicStreamParser::default();
    parser.push_frame(frame(json!({"type":"message_start","message":{"id":"provider-id","usage":{"input_tokens":3,"cache_read_input_tokens":2,"cache_creation_input_tokens":4,"output_tokens":0}}}))).unwrap();
    parser
      .push_frame(frame(
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}),
      ))
      .unwrap();
    let terminal = parser.push_frame(frame(json!({"type":"message_stop"}))).unwrap();
    assert!(terminal.iter().any(|event| matches!(event, StreamEvent::Usage { usage } if usage.prompt_tokens == 9 && usage.cached_tokens == Some(2) && usage.cache_write_tokens == Some(4) && usage.completion_tokens == 7 && usage.final_reported)));

    let mut parser = AnthropicStreamParser::default();
    parser
      .push_frame(frame(
        json!({"type":"message_start","message":{"id":"provider-id","usage":{"input_tokens":3,"output_tokens":0}}}),
      ))
      .unwrap();
    let delta = parser
      .push_frame(frame(
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":3,"cache_read_input_tokens":2,"cache_creation_input_tokens":4,"output_tokens":7}}),
      ))
      .unwrap();
    assert!(delta.iter().any(|event| matches!(event, StreamEvent::Usage { usage } if usage.prompt_tokens == 9 && usage.cached_tokens == Some(2) && usage.cache_write_tokens == Some(4))));
  }

  #[test]
  fn anthropic_delta_keeps_cache_counts_through_null_and_partial_usage() {
    let start = json!({"type":"message_start","message":{"id":"provider-id","usage":{"input_tokens":3,"cache_read_input_tokens":2,"cache_creation_input_tokens":4,"output_tokens":0}}});
    let counts = |usage: &CoreUsage| {
      (
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.total_tokens,
        usage.cached_tokens,
        usage.cache_write_tokens,
      )
    };

    let mut parser = AnthropicStreamParser::default();
    parser.push_frame(frame(start.clone())).unwrap();
    let events = parser
      .push_frame(frame(json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":null,"cache_read_input_tokens":null,"output_tokens":7}})))
      .unwrap();
    let usage = last_usage(&events).unwrap();
    assert_eq!(counts(&usage), (9, 7, 16, Some(2), Some(4)));

    let mut parser = AnthropicStreamParser::default();
    parser.push_frame(frame(start)).unwrap();
    parser
      .push_frame(frame(
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}),
      ))
      .unwrap();
    let events = parser
      .push_frame(frame(
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":3}}),
      ))
      .unwrap();
    let usage = last_usage(&events).unwrap();
    assert_eq!(counts(&usage), (9, 7, 16, Some(2), Some(4)));
  }

  fn last_usage(events: &[StreamEvent]) -> Option<CoreUsage> {
    events.iter().rev().find_map(|event| match event {
      StreamEvent::Usage { usage } | StreamEvent::Done { usage: Some(usage), .. } => Some(usage.clone()),
      _ => None,
    })
  }

  #[test]
  fn stream_encoders_round_trip_cache_and_reasoning_usage() {
    use crate::stream::{AnthropicStreamEncoder, OpenaiChatStreamEncoder, OpenaiResponsesStreamEncoder};

    let usage = CoreUsage {
      prompt_tokens: 33,
      completion_tokens: 7,
      total_tokens: 40,
      cached_tokens: Some(20),
      cache_write_tokens: Some(10),
      reasoning_tokens: Some(2),
      reported: true,
      final_reported: true,
    };
    let stream = [
      StreamEvent::MessageStart {
        id: Some("id_1".to_string()),
        model: Some("m".to_string()),
      },
      StreamEvent::TextDelta { text: "hi".to_string() },
      StreamEvent::Done {
        finish_reason: Some("stop".to_string()),
        usage: Some(usage),
      },
    ];
    let counts = |usage: CoreUsage| {
      (
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.cached_tokens,
        usage.cache_write_tokens,
        usage.reasoning_tokens,
      )
    };
    fn parse<P: StreamingEventParser>(mut parser: P, frames: Vec<SseFrame>) -> Vec<StreamEvent> {
      assert!(frames.iter().all(|frame| !frame.data.contains("final_reported")));
      let mut events = Vec::new();
      for frame in frames {
        events.extend(parser.push_frame(frame).unwrap());
      }
      events.extend(parser.finish());
      events
    }

    let mut chat = OpenaiChatStreamEncoder::default();
    let frames = stream.iter().flat_map(|event| chat.push_event(event)).collect();
    let events = parse(OpenaiChatStreamParser::default(), frames);
    assert_eq!(
      counts(last_usage(&events).unwrap()),
      (33, 7, Some(20), Some(10), Some(2))
    );

    let mut responses = OpenaiResponsesStreamEncoder::default();
    let frames = stream.iter().flat_map(|event| responses.push_event(event)).collect();
    let events = parse(OpenaiResponsesStreamParser::default(), frames);
    assert_eq!(
      counts(last_usage(&events).unwrap()),
      (33, 7, Some(20), Some(10), Some(2))
    );

    let mut anthropic = AnthropicStreamEncoder::default();
    let frames = stream.iter().flat_map(|event| anthropic.push_event(event)).collect();
    let events = parse(AnthropicStreamParser::default(), frames);
    assert_eq!(counts(last_usage(&events).unwrap()), (33, 7, Some(20), Some(10), None));
  }

  #[test]
  fn gemini_stream_maps_thoughts_token_count_to_reasoning_tokens() {
    let mut parser = GeminiStreamParser::default();
    let events = parser
      .push_frame(frame(json!({"responseId":"r1","candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2,"thoughtsTokenCount":5,"cachedContentTokenCount":4,"totalTokenCount":17}})))
      .unwrap();
    assert!(events.iter().any(|event| matches!(event, StreamEvent::Usage { usage } if usage.reasoning_tokens == Some(5) && usage.cached_tokens == Some(4) && usage.total_tokens == 17)));
  }

  fn push_all<P: StreamingEventParser>(parser: &mut P, frames: Vec<Value>) -> Vec<StreamEvent> {
    let mut events = Vec::new();
    for value in frames {
      events.extend(parser.push_frame(frame(value)).unwrap());
    }
    events
  }

  fn count<F: Fn(&StreamEvent) -> bool>(events: &[StreamEvent], predicate: F) -> usize {
    events.iter().filter(|event| predicate(event)).count()
  }

  fn assert_single_error_terminal(events: &[StreamEvent], code: &str) {
    assert_eq!(
      count(events, |event| matches!(event, StreamEvent::ToolCall { .. })),
      0,
      "{events:#?}"
    );
    assert_eq!(
      count(events, |event| matches!(event, StreamEvent::Done { .. })),
      0,
      "{events:#?}"
    );
    assert_eq!(
      count(events, |event| matches!(event, StreamEvent::Error { .. })),
      1,
      "{events:#?}"
    );
    assert!(
      matches!(events.last(), Some(StreamEvent::Error { code: Some(found), .. }) if found == code),
      "{events:#?}"
    );
  }

  fn responses_interleaved_tool_calls() -> Vec<Value> {
    vec![
      json!({"type":"response.created","response":{"id":"resp_h","model":"vf","status":"in_progress"}}),
      json!({"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_a","call_id":"call_a","name":"read","arguments":""}}),
      json!({"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_b","call_id":"call_b","name":"write","arguments":""}}),
      json!({"type":"response.function_call_arguments.delta","item_id":"fc_a","output_index":0,"delta":"{\"path\":"}),
      json!({"type":"response.function_call_arguments.delta","item_id":"fc_b","output_index":1,"delta":"{\"text\":"}),
      json!({"type":"response.function_call_arguments.delta","item_id":"fc_a","output_index":0,"delta":"\"a.txt\"}"}),
      json!({"type":"response.function_call_arguments.delta","item_id":"fc_b","output_index":1,"delta":"\"hi\"}"}),
      json!({"type":"response.function_call_arguments.done","item_id":"fc_b","output_index":1,"arguments":"{\"text\":\"hi\"}"}),
      json!({"type":"response.function_call_arguments.done","item_id":"fc_a","output_index":0,"arguments":"{\"path\":\"a.txt\"}"}),
      json!({"type":"response.output_item.done","output_index":1,"item":{"type":"function_call","id":"fc_b","call_id":"call_b","name":"write","arguments":"{\"text\":\"hi\"}"}}),
      json!({"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_a","call_id":"call_a","name":"read","arguments":"{\"path\":\"a.txt\"}"}}),
      json!({"type":"response.completed","response":{"id":"resp_h","model":"vf","status":"completed","usage":{"input_tokens":3,"output_tokens":2,"total_tokens":5}}}),
    ]
  }

  #[test]
  fn responses_interleaved_tool_calls_resolve_call_id_from_item_id() {
    let mut parser = OpenaiResponsesStreamParser::default();
    let mut events = push_all(&mut parser, responses_interleaved_tool_calls());
    events.extend(parser.finish());

    assert_eq!(
      count(&events, |event| matches!(
        event,
        StreamEvent::ToolCallDelta { call_id, .. } | StreamEvent::ToolCall { call_id, .. } if call_id == "call_0"
      )),
      0,
      "{events:#?}"
    );
    for (call_id, name, arguments) in [
      ("call_a", "read", json!({"path":"a.txt"})),
      ("call_b", "write", json!({"text":"hi"})),
    ] {
      assert_eq!(
        count(&events, |event| matches!(
          event,
          StreamEvent::ToolCall { call_id: found, .. } if found == call_id
        )),
        1,
        "{events:#?}"
      );
      assert!(events.iter().any(|event| matches!(
        event,
        StreamEvent::ToolCall { call_id: found, name: found_name, arguments: found_arguments, .. }
          if found == call_id && found_name == name && found_arguments == &arguments
      )));
      let streamed: String = events
        .iter()
        .filter_map(|event| match event {
          StreamEvent::ToolCallDelta {
            call_id: found,
            name: Some(found_name),
            arguments_delta,
          } if found == call_id && found_name == name => Some(arguments_delta.as_str()),
          _ => None,
        })
        .collect();
      assert_eq!(parse_json_string(&streamed), arguments, "{events:#?}");
    }
    assert_eq!(
      count(&events, |event| matches!(event, StreamEvent::ToolCallDelta { .. })),
      4
    );
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::Done { .. })), 1);
    assert!(matches!(events.last(), Some(StreamEvent::Done { .. })), "{events:#?}");
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::Error { .. })), 0);
  }

  #[test]
  fn responses_reasoning_text_and_summary_events_stream_reasoning() {
    let mut parser = OpenaiResponsesStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"type":"response.created","response":{"id":"resp_r","model":"vf","status":"in_progress"}}),
        json!({"type":"response.reasoning_text.delta","item_id":"rs_1","output_index":0,"content_index":0,"delta":"raw "}),
        json!({"type":"response.reasoning_summary_text.delta","item_id":"rs_1","output_index":0,"summary_index":0,"delta":"summary"}),
        json!({"type":"response.reasoning.delta","delta":" legacy"}),
        json!({"type":"response.reasoning_text.done","item_id":"rs_1","text":"raw "}),
        json!({"type":"response.completed","response":{"id":"resp_r","status":"completed"}}),
      ],
    );
    events.extend(parser.finish());

    let reasoning: Vec<_> = events
      .iter()
      .filter_map(|event| match event {
        StreamEvent::ReasoningDelta { text } => Some(text.as_str()),
        _ => None,
      })
      .collect();
    assert_eq!(reasoning, vec!["raw ", "summary", " legacy"]);
    assert!(matches!(events.last(), Some(StreamEvent::Done { .. })));
  }

  #[test]
  fn responses_failure_drops_buffered_tool_calls_and_reports_single_error() {
    let mut frames = responses_interleaved_tool_calls();
    frames.truncate(5);
    frames.push(json!({"type":"response.failed","response":{"id":"resp_h","status":"failed","error":{"code":"server_error","message":"boom"},"usage":{"input_tokens":3,"output_tokens":1,"total_tokens":4}}}));
    frames.push(json!({"type":"response.completed","response":{"id":"resp_h","status":"completed"}}));
    let mut parser = OpenaiResponsesStreamParser::default();
    let mut events = push_all(&mut parser, frames);
    events.extend(parser.finish());

    assert_single_error_terminal(&events, "server_error");
    assert!(
      events
        .iter()
        .any(|event| matches!(event, StreamEvent::Error { message, .. } if message == "boom"))
    );
    assert!(
      events
        .iter()
        .any(|event| matches!(event, StreamEvent::Usage { usage } if usage.final_reported))
    );

    for error in [
      json!({"type":"error","code":"rate_limit_exceeded","message":"slow down"}),
      json!({"type":"response.error","error":{"code":"rate_limit_exceeded","message":"slow down"}}),
    ] {
      let mut frames = responses_interleaved_tool_calls();
      frames.truncate(5);
      frames.push(error);
      let mut parser = OpenaiResponsesStreamParser::default();
      let mut events = push_all(&mut parser, frames);
      events.extend(parser.finish());
      assert_single_error_terminal(&events, "rate_limit_exceeded");
    }
  }

  #[test]
  fn truncated_streams_end_with_unexpected_eof_instead_of_done() {
    let mut responses = responses_interleaved_tool_calls();
    responses.truncate(6);
    let mut parser = OpenaiResponsesStreamParser::default();
    let mut events = push_all(&mut parser, responses);
    events.extend(parser.finish());
    assert_single_error_terminal(&events, "unexpected_eof");

    let mut parser = OpenaiChatStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"id":"chat_t","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_t","type":"function","function":{"name":"read","arguments":"{\"pa"}}]},"finish_reason":null}]}),
      ],
    );
    events.extend(parser.finish());
    assert_single_error_terminal(&events, "unexpected_eof");

    let mut parser = AnthropicStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"type":"message_start","message":{"id":"msg_t","model":"claude","usage":{"input_tokens":3,"output_tokens":0}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_t","name":"read","input":{}}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"pa"}}),
      ],
    );
    events.extend(parser.finish());
    assert_single_error_terminal(&events, "unexpected_eof");

    let mut parser = GeminiStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"responseId":"gem_t","candidates":[{"content":{"parts":[{"functionCall":{"name":"read","args":{"path":"a"}}}]}}]}),
      ],
    );
    events.extend(parser.finish());
    assert_single_error_terminal(&events, "unexpected_eof");
  }

  #[test]
  fn upstream_errors_drop_buffered_tool_calls_across_protocols() {
    let mut parser = OpenaiChatStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"id":"chat_e","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_e","type":"function","function":{"name":"read","arguments":"{\"pa"}}]},"finish_reason":null}]}),
        json!({"error":{"code":"overloaded","message":"busy"}}),
      ],
    );
    events.extend(parser.finish());
    assert_single_error_terminal(&events, "overloaded");

    let mut parser = AnthropicStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"type":"message_start","message":{"id":"msg_e","model":"claude","usage":{"input_tokens":3,"output_tokens":0}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_e","name":"read","input":{}}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"pa"}}),
        json!({"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}),
      ],
    );
    events.extend(parser.finish());
    assert_single_error_terminal(&events, "overloaded_error");

    let mut parser = GeminiStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"responseId":"gem_e","candidates":[{"content":{"parts":[{"functionCall":{"name":"read","args":{"path":"a"}}}]}}]}),
        json!({"error":{"code":503,"status":"UNAVAILABLE","message":"unavailable"}}),
      ],
    );
    events.extend(parser.finish());
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::ToolCall { .. })), 0);
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::Done { .. })), 0);
    assert!(
      matches!(events.last(), Some(StreamEvent::Error { message, .. }) if message == "unavailable"),
      "{events:#?}"
    );
  }

  #[test]
  fn anthropic_stream_keeps_thinking_signature_and_redacted_thinking() {
    let mut parser = AnthropicStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"type":"message_start","message":{"id":"msg_s","model":"claude","usage":{"input_tokens":3,"output_tokens":0}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me think"}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_a"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"redacted_blob"}}),
        json!({"type":"content_block_stop","index":1}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}),
        json!({"type":"message_stop"}),
      ],
    );
    events.extend(parser.finish());

    let reasoning: Vec<_> = events
      .iter()
      .filter(|event| {
        matches!(
          event,
          StreamEvent::ReasoningDelta { .. } | StreamEvent::ReasoningSignature { .. }
        )
      })
      .cloned()
      .collect();
    assert_eq!(
      reasoning,
      vec![
        StreamEvent::ReasoningDelta {
          text: "Let me think".to_string()
        },
        StreamEvent::ReasoningSignature {
          signature: Some("sig_a".to_string()),
          id: None,
          redacted: false,
          origin: Some(ReasoningOrigin::Anthropic),
        },
        StreamEvent::ReasoningSignature {
          signature: Some("redacted_blob".to_string()),
          id: None,
          redacted: true,
          origin: Some(ReasoningOrigin::Anthropic),
        },
      ]
    );
    assert!(matches!(events.last(), Some(StreamEvent::Done { .. })));

    // The Anthropic encoder replays both blocks for a downstream client.
    let reparsed = parse_anthropic_stream(&super::super::encode_anthropic_stream(&events)).unwrap();
    assert!(reparsed.iter().any(|event| matches!(
      event,
      StreamEvent::ReasoningSignature { signature, redacted: false, .. } if signature.as_deref() == Some("sig_a")
    )));
    assert!(reparsed.iter().any(|event| matches!(
      event,
      StreamEvent::ReasoningSignature { signature, redacted: true, .. } if signature.as_deref() == Some("redacted_blob")
    )));
  }

  #[test]
  fn gemini_stream_places_thought_signature_after_its_part() {
    let mut parser = GeminiStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"responseId":"gem_s","candidates":[{"content":{"parts":[{"text":"plan","thought":true}]}}]}),
        json!({"responseId":"gem_s","candidates":[{"content":{"parts":[{"functionCall":{"name":"read","args":{"path":"a"}},"thoughtSignature":"gsig_1"}]},"finishReason":"STOP"}]}),
      ],
    );
    events.extend(parser.finish());

    let tool_call = events
      .iter()
      .position(|event| matches!(event, StreamEvent::ToolCall { call_id, .. } if call_id == "read:0"))
      .unwrap();
    let signature = events
      .iter()
      .position(|event| {
        matches!(event, StreamEvent::ReasoningSignature { signature, redacted: false, .. } if signature.as_deref() == Some("gsig_1"))
      })
      .unwrap();
    assert_eq!(signature, tool_call + 1, "{events:#?}");
    assert_eq!(
      count(&events, |event| matches!(event, StreamEvent::ReasoningSignature { .. })),
      1
    );
    assert!(matches!(
      events.last(),
      Some(StreamEvent::Done { finish_reason: Some(reason), .. }) if reason == "tool_calls"
    ));
  }

  fn signatures(events: &[StreamEvent]) -> Vec<(String, Option<ReasoningOrigin>)> {
    events
      .iter()
      .filter_map(|event| match event {
        StreamEvent::ReasoningSignature { signature, origin, .. } => {
          Some((signature.clone().unwrap_or_default(), *origin))
        }
        _ => None,
      })
      .collect()
  }

  #[test]
  fn gemini_parallel_function_calls_across_frames_keep_their_own_slots_and_signatures() {
    let mut parser = GeminiStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"responseId":"gem_p","candidates":[{"content":{"parts":[{"functionCall":{"name":"read","args":{"path":"a"}},"thoughtSignature":"sig_read"}]}}]}),
        json!({"responseId":"gem_p","candidates":[{"content":{"parts":[{"functionCall":{"name":"write","args":{"text":"hi"}}}]},"finishReason":"STOP"}]}),
      ],
    );
    events.extend(parser.finish());

    let calls: Vec<_> = events
      .iter()
      .filter_map(|event| match event {
        StreamEvent::ToolCall {
          call_id,
          name,
          arguments,
          ..
        } => Some((call_id.as_str(), name.as_str(), arguments.clone())),
        _ => None,
      })
      .collect();
    assert_eq!(
      calls,
      vec![
        ("read:0", "read", json!({"path":"a"})),
        ("write:1", "write", json!({"text":"hi"})),
      ]
    );
    let read = events
      .iter()
      .position(|event| matches!(event, StreamEvent::ToolCall { call_id, .. } if call_id == "read:0"))
      .unwrap();
    assert!(matches!(
      &events[read + 1],
      StreamEvent::ReasoningSignature { signature, origin: Some(ReasoningOrigin::GeminiPartSignature), .. }
        if signature.as_deref() == Some("sig_read")
    ));
    assert_eq!(signatures(&events).len(), 1, "{events:#?}");
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::Done { .. })), 1);
  }

  #[test]
  fn gemini_thought_to_answer_switch_resets_the_prefix_baseline() {
    let mut parser = GeminiStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"candidates":[{"content":{"parts":[{"text":"The","thought":true,"thoughtSignature":"sig_t"}]}}]}),
        json!({"candidates":[{"content":{"parts":[{"text":"The answer"}]},"finishReason":"STOP"}]}),
      ],
    );
    events.extend(parser.finish());

    let deltas: Vec<_> = events
      .iter()
      .filter_map(|event| match event {
        StreamEvent::ReasoningDelta { text } => Some(("reasoning", text.as_str())),
        StreamEvent::TextDelta { text } => Some(("text", text.as_str())),
        _ => None,
      })
      .collect();
    assert_eq!(deltas, vec![("reasoning", "The"), ("text", "The answer")]);
    assert_eq!(
      signatures(&events),
      vec![("sig_t".to_string(), Some(ReasoningOrigin::GeminiThought))]
    );
  }

  #[test]
  fn gemini_signature_only_parts_follow_the_part_before_them() {
    let mut parser = GeminiStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"candidates":[{"content":{"parts":[{"text":"hi"},{"thoughtSignature":"sig_text"}]}}]}),
        json!({"candidates":[{"content":{"parts":[{"functionCall":{"name":"read","args":{}}},{"thoughtSignature":"sig_call"}]},"finishReason":"STOP"}]}),
      ],
    );
    events.extend(parser.finish());

    let text = events
      .iter()
      .position(|event| matches!(event, StreamEvent::TextDelta { text } if text == "hi"))
      .unwrap();
    assert!(matches!(
      &events[text + 1],
      StreamEvent::ReasoningSignature { signature, origin: Some(ReasoningOrigin::GeminiPartSignature), .. }
        if signature.as_deref() == Some("sig_text")
    ));
    let call = events
      .iter()
      .position(|event| matches!(event, StreamEvent::ToolCall { call_id, .. } if call_id == "read:0"))
      .unwrap();
    assert!(matches!(
      &events[call + 1],
      StreamEvent::ReasoningSignature { signature, origin: Some(ReasoningOrigin::GeminiPartSignature), .. }
        if signature.as_deref() == Some("sig_call")
    ));
    assert_eq!(signatures(&events).len(), 2);
  }

  #[test]
  fn responses_completed_output_backfills_encrypted_reasoning_once() {
    let completed = json!({"type":"response.completed","response":{"id":"resp_c","status":"completed","output":[
      {"type":"reasoning","id":"rs_done","summary":[],"encrypted_content":"enc_done"},
      {"type":"reasoning","id":"rs_late","summary":[],"encrypted_content":"enc_late"}
    ]}});
    let mut parser = OpenaiResponsesStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"type":"response.created","response":{"id":"resp_c","status":"in_progress"}}),
        json!({"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_done","summary":[],"encrypted_content":"enc_done"}}),
        completed,
      ],
    );
    events.extend(parser.finish());

    assert_eq!(
      signatures(&events),
      vec![
        ("enc_done".to_string(), Some(ReasoningOrigin::OpenaiResponses)),
        ("enc_late".to_string(), Some(ReasoningOrigin::OpenaiResponses)),
      ]
    );
    assert!(matches!(events.last(), Some(StreamEvent::Done { .. })));
  }

  #[test]
  fn responses_multi_part_summary_streams_with_separator() {
    let mut parser = OpenaiResponsesStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"type":"response.created","response":{"id":"resp_s","status":"in_progress"}}),
        json!({"type":"response.reasoning_summary_text.delta","item_id":"rs_1","summary_index":0,"delta":"first"}),
        json!({"type":"response.reasoning_summary_text.delta","item_id":"rs_1","summary_index":0,"delta":" part"}),
        json!({"type":"response.reasoning_summary_text.delta","item_id":"rs_1","summary_index":1,"delta":"second"}),
        json!({"type":"response.completed","response":{"id":"resp_s","status":"completed"}}),
      ],
    );
    events.extend(parser.finish());

    let reasoning: String = events
      .iter()
      .filter_map(|event| match event {
        StreamEvent::ReasoningDelta { text } => Some(text.as_str()),
        _ => None,
      })
      .collect();
    assert_eq!(reasoning, format!("first part{RESPONSES_SUMMARY_SEPARATOR}second"));
  }

  /// Message order under the stream event contract: a call sits at its first
  /// event, a signature right after the call completed just before it.
  fn placed(events: &[StreamEvent]) -> Vec<String> {
    let mut order: Vec<String> = Vec::new();
    let mut after_call: Option<String> = None;
    for event in events {
      let previous_call = after_call.take();
      match event {
        StreamEvent::ToolCallDelta { call_id, .. } | StreamEvent::ToolCall { call_id, .. } => {
          let token = format!("call {call_id}");
          if !order.contains(&token) {
            order.push(token);
          }
          if matches!(event, StreamEvent::ToolCall { .. }) {
            after_call = Some(call_id.clone());
          }
        }
        StreamEvent::TextDelta { text } => order.push(format!("text {text}")),
        StreamEvent::ReasoningSignature { signature, .. } => {
          let token = format!("sig {}", signature.as_deref().unwrap_or_default());
          match previous_call.and_then(|id| order.iter().position(|item| *item == format!("call {id}"))) {
            Some(position) => order.insert(position + 1, token),
            None => order.push(token),
          }
        }
        _ => {}
      }
    }
    order
  }

  #[test]
  fn gemini_trailing_signatures_keep_their_place_after_their_parts() {
    let mut parser = GeminiStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"candidates":[{"content":{"parts":[{"functionCall":{"name":"read","args":{}}}]}}]}),
        json!({"candidates":[{"content":{"parts":[{"thoughtSignature":"sig_a"}]}}]}),
        json!({"candidates":[{"content":{"parts":[{"functionCall":{"name":"write","args":{}}},{"text":"","thoughtSignature":"sig_b"},{"text":"after"},{"thoughtSignature":"sig_c"}]},"finishReason":"STOP"}]}),
      ],
    );
    events.extend(parser.finish());

    assert_eq!(
      placed(&events),
      vec![
        "call read:0",
        "sig sig_a",
        "call write:1",
        "sig sig_b",
        "text after",
        "sig sig_c"
      ]
    );
    assert!(matches!(events.last(), Some(StreamEvent::Done { .. })));
  }

  #[test]
  fn openai_streams_report_cache_and_reasoning_counts() {
    let mut parser = OpenaiChatStreamParser::default();
    let mut events = parser
      .push_frame(frame(json!({"id":"c1","model":"m","choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":9,"total_tokens":29,"prompt_tokens_details":{"cached_tokens":4,"cache_write_tokens":6},"completion_tokens_details":{"reasoning_tokens":3}}})))
      .unwrap();
    events.extend(parser.finish());
    let usage = last_usage(&events).unwrap();
    assert_eq!(
      (
        usage.cached_tokens,
        usage.cache_write_tokens,
        usage.reasoning_tokens,
        usage.uncached_prompt_tokens()
      ),
      (Some(4), Some(6), Some(3), 10)
    );

    let mut parser = OpenaiResponsesStreamParser::default();
    let events = parser
      .push_frame(frame(json!({"type":"response.completed","response":{"id":"r1","model":"m","status":"completed","usage":{"input_tokens":20,"output_tokens":9,"total_tokens":29,"input_tokens_details":{"cached_tokens":4},"output_tokens_details":{"reasoning_tokens":5}}}})))
      .unwrap();
    let usage = last_usage(&events).unwrap();
    assert_eq!(
      (
        usage.cached_tokens,
        usage.cache_write_tokens,
        usage.reasoning_tokens,
        usage.final_reported
      ),
      (Some(4), None, Some(5), true)
    );
  }

  #[test]
  fn anthropic_late_cache_write_is_split_out_of_the_prompt() {
    let mut parser = AnthropicStreamParser::default();
    parser
      .push_frame(frame(json!({"type":"message_start","message":{"id":"m1","usage":{"input_tokens":30,"cache_read_input_tokens":5,"output_tokens":0}}})))
      .unwrap();
    // The write count only arrives with the final delta, which repeats the
    // uncached input count.
    let events = parser
      .push_frame(frame(json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":10,"cache_creation_input_tokens":20,"output_tokens":4}})))
      .unwrap();
    let usage = last_usage(&events).unwrap();
    assert_eq!(
      (
        usage.prompt_tokens,
        usage.cached_tokens,
        usage.cache_write_tokens,
        usage.uncached_prompt_tokens()
      ),
      (35, Some(5), Some(20), 10)
    );
  }

  #[test]
  fn repeated_usage_reports_are_snapshots_not_increments() {
    // Every protocol reports cumulative usage: a repeated report replaces the
    // earlier one and the terminal `Done` carries the last snapshot once.
    let mut parser = OpenaiChatStreamParser::default();
    let mut events = Vec::new();
    for value in [
      json!({"id":"c1","model":"m","choices":[{"delta":{"content":"hi"}}],"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11}}),
      json!({"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}),
    ] {
      events.extend(parser.push_frame(frame(value)).unwrap());
    }
    events.extend(
      parser
        .push_frame(SseFrame {
          event: None,
          data: "[DONE]".to_string(),
        })
        .unwrap(),
    );
    events.extend(parser.finish());
    assert_single_done_usage(&events, (10, 2, 12));

    let mut parser = AnthropicStreamParser::default();
    let mut events = Vec::new();
    for value in [
      json!({"type":"message_start","message":{"id":"m1","usage":{"input_tokens":10,"output_tokens":1}}}),
      json!({"type":"message_delta","delta":{},"usage":{"output_tokens":1}}),
      json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}),
      json!({"type":"message_stop"}),
    ] {
      events.extend(parser.push_frame(frame(value)).unwrap());
    }
    events.extend(parser.finish());
    assert_single_done_usage(&events, (10, 2, 12));

    let mut parser = GeminiStreamParser::default();
    let mut events = Vec::new();
    for value in [
      json!({"responseId":"g1","candidates":[{"content":{"role":"model","parts":[{"text":"h"}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":1,"totalTokenCount":11}}),
      json!({"candidates":[{"content":{"role":"model","parts":[{"text":"i"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2,"totalTokenCount":12}}),
    ] {
      events.extend(parser.push_frame(frame(value)).unwrap());
    }
    events.extend(parser.finish());
    assert_single_done_usage(&events, (10, 2, 12));

    let mut parser = OpenaiResponsesStreamParser::default();
    let mut events = Vec::new();
    let completed = json!({"type":"response.completed","response":{"id":"r1","model":"m","status":"completed","usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}});
    events.extend(parser.push_frame(frame(completed.clone())).unwrap());
    events.extend(parser.push_frame(frame(completed)).unwrap());
    events.extend(
      parser
        .push_frame(SseFrame {
          event: None,
          data: "[DONE]".to_string(),
        })
        .unwrap(),
    );
    events.extend(parser.finish());
    assert_single_done_usage(&events, (10, 2, 12));
  }

  fn assert_single_done_usage(events: &[StreamEvent], expected: (u32, u32, u32)) {
    let done = events
      .iter()
      .filter_map(|event| match event {
        StreamEvent::Done { usage, .. } => Some(usage.clone()),
        _ => None,
      })
      .collect::<Vec<_>>();
    assert_eq!(done.len(), 1, "{events:?}");
    let usage = done[0].clone().unwrap();
    assert_eq!(
      (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens),
      expected
    );
    assert!(usage.final_reported);
    let last = last_usage(events).unwrap();
    assert_eq!(last, usage);
  }

  #[test]
  fn anthropic_encoder_keeps_every_thinking_block_and_signature_in_order() {
    use crate::stream::AnthropicStreamEncoder;

    let signature = |value: &str, redacted: bool| StreamEvent::ReasoningSignature {
      signature: Some(value.to_string()),
      id: None,
      redacted,
      origin: Some(ReasoningOrigin::Anthropic),
    };
    let stream = vec![
      StreamEvent::MessageStart {
        id: Some("msg_1".to_string()),
        model: Some("claude".to_string()),
      },
      StreamEvent::ReasoningDelta {
        text: "first".to_string(),
      },
      signature("sig_1", false),
      StreamEvent::ReasoningDelta {
        text: "second".to_string(),
      },
      signature("sig_2", false),
      // A signature with no thinking text before it.
      signature("sig_3", false),
      signature("opaque", true),
      StreamEvent::TextDelta {
        text: "answer".to_string(),
      },
      StreamEvent::ReasoningDelta {
        text: "third".to_string(),
      },
      signature("sig_4", false),
      StreamEvent::ToolCall {
        call_id: "toolu_1".to_string(),
        name: "read".to_string(),
        arguments: json!({ "path": "a" }),
        thought: None,
      },
      StreamEvent::Done {
        finish_reason: Some("tool_calls".to_string()),
        usage: None,
      },
    ];

    let mut encoder = AnthropicStreamEncoder::default();
    let frames: Vec<SseFrame> = stream.iter().flat_map(|event| encoder.push_event(event)).collect();
    let mut started = Vec::new();
    for frame in &frames {
      let value: Value = serde_json::from_str(&frame.data).unwrap_or(Value::Null);
      if value["type"] == "content_block_start" {
        started.push(value["index"].as_i64().unwrap());
      }
    }
    assert_eq!(started, (0..started.len() as i64).collect::<Vec<_>>(), "block indices");

    let mut parser = AnthropicStreamParser::default();
    let mut events = Vec::new();
    for frame in frames {
      events.extend(parser.push_frame(frame).unwrap());
    }
    events.extend(parser.finish());
    let order: Vec<String> = events
      .iter()
      .filter_map(|event| match event {
        StreamEvent::ReasoningDelta { text } => Some(format!("thinking {text}")),
        StreamEvent::ReasoningSignature {
          signature, redacted, ..
        } => Some(format!(
          "{} {}",
          if *redacted { "redacted" } else { "sig" },
          signature.as_deref().unwrap_or_default()
        )),
        StreamEvent::TextDelta { text } => Some(format!("text {text}")),
        StreamEvent::ToolCall { call_id, .. } => Some(format!("call {call_id}")),
        _ => None,
      })
      .collect();
    assert_eq!(
      order,
      vec![
        "thinking first",
        "sig sig_1",
        "thinking second",
        "sig sig_2",
        "sig sig_3",
        "redacted opaque",
        "text answer",
        "thinking third",
        "sig sig_4",
        "call toolu_1",
      ]
    );
  }

  #[test]
  fn gemini_buffered_calls_keep_their_place_between_parts() {
    let mut parser = GeminiStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"candidates":[{"content":{"parts":[{"functionCall":{"name":"read","args":{"path":"a"}}}]}}]}),
        json!({"candidates":[{"content":{"parts":[{"text":"between"}]}}]}),
        json!({"candidates":[{"content":{"parts":[{"functionCall":{"name":"write","args":{"path":"b"}}},{"text":"after"}]},"finishReason":"STOP"}]}),
      ],
    );
    events.extend(parser.finish());

    // Text streams as it arrives; each call keeps the place of its first
    // event.
    assert_eq!(
      placed(&events),
      vec!["call read:0", "text between", "call write:1", "text after"]
    );
  }

  #[test]
  fn chat_final_tool_call_array_completes_in_wire_order() {
    let mut parser = OpenaiChatStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"id":"c1","model":"m","choices":[{"message":{"role":"assistant","tool_calls":[
        {"id":"call_z","type":"function","function":{"name":"read","arguments":"{\"path\":\"z\"}"}},
        {"id":"call_a","type":"function","function":{"name":"read","arguments":"{\"path\":\"a\"}"}}
      ]},"finish_reason":"tool_calls"}]}),
      ],
    );
    events.extend(parser.finish());
    assert_eq!(placed(&events), vec!["call call_z", "call call_a"]);
  }

  #[test]
  fn chat_non_string_arguments_stay_visible_to_decoding() {
    let mut parser = OpenaiChatStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"id":"c1","model":"m","choices":[{"message":{"role":"assistant","tool_calls":[
        {"id":"call_1","type":"function","function":{"name":"read","arguments":["not","an","object"]}}
      ]},"finish_reason":"tool_calls"}]}),
      ],
    );
    events.extend(parser.finish());
    assert!(events.iter().any(|event| matches!(
      event,
      StreamEvent::ToolCall { arguments, .. } if *arguments == json!(["not", "an", "object"])
    )));
  }

  #[test]
  fn sparse_usage_keeps_absent_resets_zero() {
    let usage_of = |events: &[StreamEvent]| last_usage(events).unwrap();

    // Chat: a later report omits the prompt side, sends null or explicit zero.
    let mut parser = OpenaiChatStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"id":"c1","model":"m","choices":[{"delta":{"content":"hi"}}],"usage":{"prompt_tokens":10,"prompt_tokens_details":{"cached_tokens":3,"cache_write_tokens":2}}}),
        json!({"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":null,"completion_tokens":4}}),
      ],
    );
    events.extend(parser.finish());
    let usage = usage_of(&events);
    assert_eq!(
      (
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.total_tokens,
        usage.cached_tokens,
        usage.cache_write_tokens,
        usage.uncached_prompt_tokens()
      ),
      (10, 4, 14, Some(3), Some(2), 5)
    );
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::Done { .. })), 1);

    let mut parser = OpenaiChatStreamParser::default();
    let events = push_all(
      &mut parser,
      vec![
        json!({"id":"c2","model":"m","choices":[{"delta":{"content":"hi"}}],"usage":{"prompt_tokens":10,"prompt_tokens_details":{"cached_tokens":3}}}),
        json!({"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":0}}}),
      ],
    );
    assert_eq!(usage_of(&events).cached_tokens, Some(0));

    // Cache reads and writes larger than the prompt leave no uncached input.
    let mut parser = OpenaiChatStreamParser::default();
    let events = push_all(
      &mut parser,
      vec![
        json!({"id":"c3","model":"m","choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"prompt_tokens_details":{"cached_tokens":4,"cache_write_tokens":3}}}),
      ],
    );
    assert_eq!(usage_of(&events).uncached_prompt_tokens(), 0);

    // Gemini: the last chunk only carries candidates.
    let mut parser = GeminiStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"responseId":"g1","candidates":[{"content":{"role":"model","parts":[{"text":"a"}]}}],"usageMetadata":{"promptTokenCount":20,"cachedContentTokenCount":6,"thoughtsTokenCount":4}}),
        json!({"candidates":[{"content":{"role":"model","parts":[{"text":"b"}]},"finishReason":"STOP"}],"usageMetadata":{"candidatesTokenCount":7}}),
      ],
    );
    events.extend(parser.finish());
    let usage = usage_of(&events);
    assert_eq!(
      (
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.total_tokens,
        usage.cached_tokens,
        usage.reasoning_tokens
      ),
      (20, 7, 31, Some(6), Some(4))
    );

    let mut parser = GeminiStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"responseId":"g2","candidates":[{"content":{"role":"model","parts":[{"text":"a"}]}}],"usageMetadata":{"promptTokenCount":20,"cachedContentTokenCount":6}}),
        json!({"candidates":[{"content":{"role":"model","parts":[{"text":"b"}]},"finishReason":"STOP"}],"usageMetadata":{"cachedContentTokenCount":0,"candidatesTokenCount":2}}),
      ],
    );
    events.extend(parser.finish());
    assert_eq!(usage_of(&events).cached_tokens, None);
  }

  #[test]
  fn responses_preserves_id_only_and_anonymous_items() {
    let completed = json!({"type":"response.completed","response":{"id":"resp_r","status":"completed","output":[
      {"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"enc_1"},
      {"type":"reasoning","summary":[],"encrypted_content":"enc_streamed"},
      {"type":"reasoning","summary":[],"encrypted_content":"enc_two"},
      {"type":"reasoning","summary":[],"encrypted_content":"enc_three"}
    ]}});
    let mut parser = OpenaiResponsesStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"type":"response.created","response":{"id":"resp_r","status":"in_progress"}}),
        json!({"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[]}}),
        json!({"type":"response.output_item.done","output_index":1,"item":{"type":"reasoning","summary":[],"encrypted_content":"enc_streamed"}}),
        completed.clone(),
        completed,
      ],
    );
    events.extend(parser.finish());

    let reported: Vec<(Option<String>, Option<String>)> = events
      .iter()
      .filter_map(|event| match event {
        StreamEvent::ReasoningSignature { signature, id, .. } => Some((signature.clone(), id.clone())),
        _ => None,
      })
      .collect();
    assert_eq!(
      reported,
      vec![
        (None, Some("rs_1".to_string())),
        (Some("enc_streamed".to_string()), None),
        (Some("enc_1".to_string()), Some("rs_1".to_string())),
        (Some("enc_two".to_string()), None),
        (Some("enc_three".to_string()), None),
      ]
    );
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::Done { .. })), 1);

    // Re-encoding an id-only item never invents an empty ciphertext.
    let mut encoder = crate::stream::OpenaiResponsesStreamEncoder::default();
    // It waits for a ciphertext that may still come, and is written at the
    // end of the stream when none does.
    let mut frames = encoder.push_event(&StreamEvent::ReasoningSignature {
      signature: None,
      id: Some("rs_1".to_string()),
      redacted: false,
      origin: Some(ReasoningOrigin::OpenaiResponses),
    });
    frames.extend(encoder.finish());
    let item = frames
      .iter()
      .filter_map(|frame| serde_json::from_str::<Value>(&frame.data).ok())
      .find(|value| value["type"] == "response.output_item.done")
      .unwrap()["item"]
      .clone();
    assert_eq!(item["id"], "rs_1");
    assert!(item.get("encrypted_content").is_none(), "{item}");
  }

  #[test]
  fn null_usage_is_no_report() {
    let mut parser = OpenaiResponsesStreamParser::default();
    let events = push_all(
      &mut parser,
      vec![json!({"type":"response.completed","response":{"id":"r1","status":"completed","usage":null}})],
    );
    assert!(last_usage(&events).is_none(), "{events:?}");

    let mut parser = AnthropicStreamParser::default();
    let events = push_all(
      &mut parser,
      vec![
        json!({"type":"message_start","message":{"id":"m1","usage":null}}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":null}),
        json!({"type":"message_stop"}),
      ],
    );
    assert!(last_usage(&events).is_none(), "{events:?}");

    // An explicit all-zero report is still a report.
    let mut parser = OpenaiResponsesStreamParser::default();
    let events = push_all(
      &mut parser,
      vec![
        json!({"type":"response.completed","response":{"id":"r2","status":"completed","usage":{"input_tokens":0,"output_tokens":0,"total_tokens":0}}}),
      ],
    );
    assert!(last_usage(&events).is_some_and(|usage| usage.reported && usage.total_tokens == 0));
  }

  #[test]
  fn responses_late_ciphertext_reencodes_one_item_in_place() {
    use crate::stream::OpenaiResponsesStreamEncoder;

    let mut parser = OpenaiResponsesStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"type":"response.created","response":{"id":"resp_l","status":"in_progress"}}),
        json!({"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[]}}),
        json!({"type":"response.output_item.done","output_index":1,"item":{"type":"reasoning","id":"rs_2","summary":[]}}),
        json!({"type":"response.output_text.delta","delta":"Hi."}),
        json!({"type":"response.completed","response":{"id":"resp_l","status":"completed","output":[
          {"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"enc_1"},
          {"type":"reasoning","id":"rs_2","summary":[]}
        ]}}),
      ],
    );
    events.extend(parser.finish());

    let mut encoder = OpenaiResponsesStreamEncoder::default();
    let frames: Vec<SseFrame> = events.iter().flat_map(|event| encoder.push_event(event)).collect();
    let items: Vec<Value> = frames
      .iter()
      .filter_map(|frame| serde_json::from_str::<Value>(&frame.data).ok())
      .filter(|value| value["type"] == "response.output_item.done" && value["item"]["type"] == "reasoning")
      .collect();
    assert_eq!(items.len(), 2, "{items:#?}");
    assert_eq!(items[0]["item"]["id"], "rs_1");
    assert_eq!(items[0]["item"]["encrypted_content"], "enc_1");
    assert_eq!(items[1]["item"]["id"], "rs_2");
    assert!(items[1]["item"].get("encrypted_content").is_none());
    assert_ne!(items[0]["output_index"], items[1]["output_index"]);

    let mut reparser = OpenaiResponsesStreamParser::default();
    let mut reparsed = Vec::new();
    for frame in frames {
      reparsed.extend(reparser.push_frame(frame).unwrap());
    }
    reparsed.extend(reparser.finish());
    let signatures: Vec<_> = reparsed
      .iter()
      .filter_map(|event| match event {
        StreamEvent::ReasoningSignature { signature, id, .. } => Some((signature.clone(), id.clone())),
        _ => None,
      })
      .collect();
    assert_eq!(
      signatures,
      vec![
        (Some("enc_1".to_string()), Some("rs_1".to_string())),
        (None, Some("rs_2".to_string())),
      ]
    );
  }

  /// Runs `frames` to the end of the stream.
  fn run_to_end<P: StreamingEventParser>(mut parser: P, frames: Vec<Value>) -> Vec<StreamEvent> {
    let mut events = push_all(&mut parser, frames);
    events.extend(parser.finish());
    events
  }

  /// A batch the shared rule rejects ends in one `Error` with `code`, no
  /// `Done`, and the usage reported before it.
  fn assert_rejected(events: &[StreamEvent], code: &str, total_tokens: Option<u32>) {
    assert_eq!(
      count(events, |event| matches!(event, StreamEvent::Done { .. })),
      0,
      "{events:#?}"
    );
    assert_eq!(
      count(events, |event| matches!(event, StreamEvent::Error { .. })),
      1,
      "{events:#?}"
    );
    assert!(
      matches!(events.last(), Some(StreamEvent::Error { code: Some(found), .. }) if found == code),
      "{events:#?}"
    );
    assert_eq!(
      last_usage(events).map(|usage| usage.total_tokens),
      total_tokens,
      "{events:#?}"
    );
  }

  #[test]
  fn chat_tool_batches_follow_the_shared_rule_and_keep_their_usage() {
    let usage = json!({"prompt_tokens":10,"completion_tokens":2,"total_tokens":12});
    let final_array = |calls: Value| json!({"id":"c1","model":"m","choices":[{"message":{"role":"assistant","tool_calls":calls},"finish_reason":"tool_calls"}],"usage":usage});
    let repeated = json!([
      {"id":"x","type":"function","function":{"name":"read","arguments":"{}"}},
      {"id":"x","type":"function","function":{"name":"write","arguments":"{}"}}
    ]);

    // Usage on the rejected frame itself.
    let events = run_to_end(OpenaiChatStreamParser::default(), vec![final_array(repeated.clone())]);
    assert_rejected(&events, "duplicate_tool_call", Some(12));
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::ToolCall { .. })), 0);

    // Usage in a later usage-only chunk, then `[DONE]`.
    let mut parser = OpenaiChatStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"id":"c1","model":"m","choices":[{"message":{"role":"assistant","tool_calls":repeated},"finish_reason":"tool_calls"}]}),
        json!({"id":"c1","model":"m","choices":[],"usage":usage}),
      ],
    );
    events.extend(
      parser
        .push_frame(SseFrame {
          event: None,
          data: "[DONE]".to_string(),
        })
        .unwrap(),
    );
    assert_rejected(&events, "duplicate_tool_call", Some(12));

    // Null arguments, alone or after a valid call.
    for calls in [
      json!([{"id":"x","type":"function","function":{"name":"read","arguments":null}}]),
      json!([
        {"id":"ok","type":"function","function":{"name":"read","arguments":"{}"}},
        {"id":"x","type":"function","function":{"name":"read","arguments":"null"}}
      ]),
    ] {
      let events = run_to_end(OpenaiChatStreamParser::default(), vec![final_array(calls)]);
      assert_rejected(&events, "invalid_tool_arguments", Some(12));
      assert_eq!(count(&events, |event| matches!(event, StreamEvent::ToolCall { .. })), 0);
    }

    // One id at two delta indices is two calls that can not be told apart.
    let events = run_to_end(
      OpenaiChatStreamParser::default(),
      vec![
        json!({"id":"c2","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"x","function":{"name":"read","arguments":"{}"}}]}}]}),
        json!({"choices":[{"delta":{"tool_calls":[{"index":1,"id":"x","function":{"name":"write","arguments":"{}"}}]}}]}),
        json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":usage}),
      ],
    );
    assert_rejected(&events, "duplicate_tool_call", Some(12));
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::ToolCall { .. })), 0);

    // The same id across streamed deltas and its final snapshot is one call.
    let events = run_to_end(
      OpenaiChatStreamParser::default(),
      vec![
        json!({"id":"c3","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"x","function":{"name":"read","arguments":"{\"pa"}}]}}]}),
        json!({"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"x","type":"function","function":{"name":"read","arguments":"{\"path\":\"a\"}"}}]},"finish_reason":"tool_calls"}]}),
      ],
    );
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::ToolCall { .. })), 1);
    assert!(matches!(events.last(), Some(StreamEvent::Done { .. })));

    // Calls without ids keep one call per index, even under one name.
    let events = run_to_end(
      OpenaiChatStreamParser::default(),
      vec![
        json!({"id":"c4","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"read","arguments":"{}"}},{"index":1,"function":{"name":"read","arguments":"{}"}}]}}]}),
        json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
      ],
    );
    let ids: Vec<_> = events
      .iter()
      .filter_map(|event| match event {
        StreamEvent::ToolCall { call_id, .. } => Some(call_id.as_str()),
        _ => None,
      })
      .collect();
    assert_eq!(ids, ["read:0", "read:1"]);
    assert!(matches!(events.last(), Some(StreamEvent::Done { .. })));
  }

  #[test]
  fn other_stream_parsers_apply_the_shared_tool_batch_rule() {
    // Responses: two output items naming one call id, then null arguments.
    let item = |id: &str, call_id: &str, index: u64, arguments: Value| json!({"type":"response.output_item.done","output_index":index,"item":{"type":"function_call","id":id,"call_id":call_id,"name":"read","arguments":arguments}});
    let completed = json!({"type":"response.completed","response":{"id":"r1","status":"completed","usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}});
    let events = run_to_end(
      OpenaiResponsesStreamParser::default(),
      vec![
        json!({"type":"response.created","response":{"id":"r1","model":"m"}}),
        item("fc_a", "x", 0, json!("{}")),
        item("fc_b", "x", 1, json!("{}")),
        completed.clone(),
      ],
    );
    assert_rejected(&events, "duplicate_tool_call", Some(12));
    let events = run_to_end(
      OpenaiResponsesStreamParser::default(),
      vec![
        json!({"type":"response.created","response":{"id":"r1","model":"m"}}),
        item("fc_a", "x", 0, Value::Null),
        completed.clone(),
      ],
    );
    assert_rejected(&events, "invalid_tool_arguments", Some(12));
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::ToolCall { .. })), 0);
    // One item reported twice is still one call.
    let events = run_to_end(
      OpenaiResponsesStreamParser::default(),
      vec![
        json!({"type":"response.created","response":{"id":"r1","model":"m"}}),
        item("fc_a", "x", 0, json!("{}")),
        item("fc_a", "x", 0, json!("{}")),
        completed,
      ],
    );
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::ToolCall { .. })), 1);
    assert!(matches!(events.last(), Some(StreamEvent::Done { .. })));

    // Anthropic: two tool_use blocks naming one id.
    let block = |index: u64, id: &str| {
      [
        json!({"type":"content_block_start","index":index,"content_block":{"type":"tool_use","id":id,"name":"read","input":{}}}),
        json!({"type":"content_block_delta","index":index,"delta":{"type":"input_json_delta","partial_json":"{}"}}),
        json!({"type":"content_block_stop","index":index}),
      ]
    };
    let mut frames = vec![
      json!({"type":"message_start","message":{"id":"a1","model":"m","usage":{"input_tokens":10,"output_tokens":0}}}),
    ];
    frames.extend(block(0, "x"));
    frames.extend(block(1, "x"));
    frames.push(json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}));
    frames.push(json!({"type":"message_stop"}));
    let events = run_to_end(AnthropicStreamParser::default(), frames);
    assert_rejected(&events, "duplicate_tool_call", Some(12));
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::ToolCall { .. })), 1);

    // Gemini: one frame with two parts naming one id, or null arguments.
    let usage = json!({"promptTokenCount":10,"candidatesTokenCount":2,"totalTokenCount":12});
    for (parts, code) in [
      (
        json!([{"functionCall":{"id":"x","name":"read","args":{}}},{"functionCall":{"id":"x","name":"write","args":{}}}]),
        "duplicate_tool_call",
      ),
      (
        json!([{"functionCall":{"id":"x","name":"read","args":null}}]),
        "invalid_tool_arguments",
      ),
    ] {
      let events = run_to_end(
        GeminiStreamParser::default(),
        vec![
          json!({"responseId":"g1","candidates":[{"content":{"parts":parts},"finishReason":"STOP"}],"usageMetadata":usage}),
        ],
      );
      assert_rejected(&events, code, Some(12));
      assert_eq!(count(&events, |event| matches!(event, StreamEvent::ToolCall { .. })), 0);
    }
  }
}
