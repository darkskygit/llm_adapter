use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::{Map, Value};

use super::{
  super::{
    core::{CoreUsage, ReasoningOrigin, StreamEvent},
    protocol::{
      map_anthropic_finish_reason, map_gemini_finish_reason, map_responses_finish_reason,
      openai::{RESPONSES_SUMMARY_SEPARATOR, chat_reasoning},
      usage_from_anthropic, usage_from_gemini, usage_from_openai, usage_from_responses,
    },
    utils::{
      get_first_non_empty_str, get_first_str, get_first_str_or, get_str, get_str_or, get_u32, parse_json_ref,
      synthesize_tool_call_id,
    },
  },
  SseFrame, StreamParseError,
  calls::{CallAssembly, WireArguments},
  sse::parse_sse_frames,
};

#[derive(Debug, Clone, Default)]
struct GeminiTextPartState {
  text: String,
  is_reasoning: bool,
  signature: Option<String>,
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
  /// One call per `tool_calls` index.
  calls: CallAssembly,
  slot_by_index: HashMap<i64, usize>,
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

/// The id of a Chat call that has none on the wire: from its name and index.
fn chat_call_id(explicit_id: Option<&str>, name: Option<&str>, index: Option<i64>, count: usize) -> String {
  if let Some(id) = explicit_id {
    return id.to_string();
  }
  match name.map(str::trim).filter(|name| !name.is_empty()) {
    Some(name) => synthesize_tool_call_id(name, usize::try_from(index.unwrap_or(0)).unwrap_or_default()),
    None => format!("call_{}", index.unwrap_or(count as i64)),
  }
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

    if let Some(choices) = json.get("choices").and_then(Value::as_array) {
      for choice in choices {
        if self.calls.is_rejected() {
          break;
        }
        self.handle_choice(choice, &mut events);
      }
    }

    if let Some(raw) = json.get("usage").filter(|usage| !usage.is_null()) {
      let parsed_usage = merge_openai_usage(self.usage.as_ref(), raw);
      let usage = if self.finish_reason.is_some() || self.calls.is_rejected() {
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
          let function = tool_call.get("function").unwrap_or(&Value::Null);
          let index = tool_call.get("index").and_then(Value::as_i64);
          self.merge_tool_call_delta(tool_call, function, index, events);
        }
      }

      // Some OpenAI-compatible providers still emit the legacy function_call
      // shape: one call, at index 0.
      if let Some(function_call) = delta.get("function_call").filter(|value| value.is_object()) {
        self.merge_tool_call_delta(function_call, function_call, Some(0), events);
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
      // Each item of a complete array is its own call: two items never fold
      // into one record.
      let mut claimed = Vec::new();
      for tool_call in tool_calls.iter().filter(|tool_call| tool_call.is_object()) {
        let function = tool_call.get("function").unwrap_or(&Value::Null);
        let slot = self.snapshot_slot(tool_call, &claimed);
        let slot = self.calls.restate(
          slot,
          get_str(function, "name"),
          function.get("arguments").map(WireArguments::stated),
        );
        claimed.push(slot);
        let call = self.calls.get_mut(slot);
        if !call.is_published()
          && let Some(thought) = get_str(tool_call, "thought")
        {
          call.thought = Some(thought.to_string());
        }
      }
    }

    if let Some(reason) = get_str(choice, "finish_reason") {
      self.finish_reason = Some(reason.to_string());
      if reason == "tool_calls" {
        self.calls.publish_all(events);
      }
    }
  }

  /// The call a streamed fragment belongs to: the one at its index, unless it
  /// names another id; else, without an index, the one with its id; else a
  /// new call.
  fn delta_slot(&mut self, index: Option<i64>, explicit_id: Option<&str>, name: Option<&str>) -> usize {
    if let Some(index) = index
      && let Some(&slot) = self.slot_by_index.get(&index)
      && explicit_id.is_none_or(|id| self.calls.get(slot).call_id == id)
    {
      return slot;
    }
    if index.is_none()
      && let Some(id) = explicit_id
      && let Some(slot) = self.calls.find(|call| call.call_id == id)
    {
      return slot;
    }
    let slot = self.calls.add(chat_call_id(explicit_id, name, index, self.calls.len()));
    if let Some(index) = index {
      self.slot_by_index.insert(index, slot);
    }
    slot
  }

  /// The call an item of a complete array completes: the streamed call at its
  /// index or with its id, unless an earlier item of the array took it.
  fn snapshot_slot(&mut self, tool_call: &Value, claimed: &[usize]) -> usize {
    let index = tool_call.get("index").and_then(Value::as_i64);
    let explicit_id = get_first_non_empty_str(tool_call, &["id", "call_id"]);
    let free = |slot: &usize| !claimed.contains(slot);
    if let Some(slot) = index.and_then(|index| self.slot_by_index.get(&index).copied())
      && free(&slot)
      && explicit_id.is_none_or(|id| self.calls.get(slot).call_id == id)
    {
      return slot;
    }
    if let Some(id) = explicit_id
      && let Some(slot) = self.calls.find(|call| call.call_id == id).filter(free)
    {
      return slot;
    }
    let name = get_str(tool_call.get("function").unwrap_or(&Value::Null), "name");
    let slot = self.calls.add(chat_call_id(explicit_id, name, index, self.calls.len()));
    if let Some(index) = index {
      self.slot_by_index.insert(index, slot);
    }
    slot
  }

  fn merge_tool_call_delta(
    &mut self,
    tool_call: &Value,
    function: &Value,
    index: Option<i64>,
    events: &mut Vec<StreamEvent>,
  ) {
    let explicit_id = get_first_non_empty_str(tool_call, &["id", "call_id"]);
    let name = get_str(function, "name");
    let slot = self.delta_slot(index, explicit_id, name);

    let arguments_delta = chat_arguments_text(function).unwrap_or_default();
    let call = self.calls.get_mut(slot);
    if let Some(name) = name {
      call.name = Some(name.to_string());
    }
    // An explicit null stands until a fragment replaces it.
    if function.get("arguments").is_some_and(Value::is_null) && call.arguments == WireArguments::Unstated {
      call.arguments = WireArguments::Null;
    }
    call.arguments.append(&arguments_delta);
    if let Some(thought) = get_str(tool_call, "thought") {
      call.thought = Some(thought.to_string());
    }
    events.push(StreamEvent::ToolCallDelta {
      call_id: call.call_id.clone(),
      name: name.map(ToString::to_string),
      arguments_delta,
    });
  }

  /// Ends the stream at transport EOF. A stream that never reported a
  /// `finish_reason` (nor `[DONE]`) was cut off and ends with an
  /// `unexpected_eof` error instead of `Done`.
  pub fn finish(&mut self) -> Vec<StreamEvent> {
    if self.finished {
      return Vec::new();
    }

    self.finished = true;
    if self.finish_reason.is_none() && !self.calls.is_rejected() {
      return vec![unexpected_eof_error()];
    }
    self.flush_terminal_events()
  }

  fn flush_terminal_events(&mut self) -> Vec<StreamEvent> {
    let mut events = Vec::new();

    self.calls.publish_all(&mut events);
    if self.calls.end_rejected(&mut events, self.usage.as_ref()) {
      return events;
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
  /// One call per `function_call` output item. `call_id` only pairs results:
  /// two items naming one `call_id` stay two calls.
  calls: CallAssembly,
  /// Output item id (`fc_*`) and output index -> slot; argument events may
  /// carry either.
  slot_by_item: HashMap<String, usize>,
  slot_by_output: HashMap<u64, usize>,
  /// Slots whose `call_id` came from an explicit wire `call_id` field rather
  /// than a provisional `item_id` or `output_index`.
  authoritative_call_id: HashSet<usize>,
  /// Argument deltas buffered while a slot's `call_id` is still provisional.
  pending_deltas: HashMap<usize, Vec<(Option<String>, String)>>,
  /// Reasoning items reported so far, keyed by item id or output index, and
  /// whether their ciphertext was part of the report.
  reasoning_items: HashMap<String, bool>,
  /// `(item_id, summary_index)` of the last reasoning summary delta, to
  /// separate the parts of a multi-part summary.
  reasoning_summary: Option<(String, u64)>,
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
    if !self.calls.is_rejected() || terminal {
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

  /// The call an event or output item belongs to, by its item id, else its
  /// output index, else (for an argument event) its `call_id`. A new position
  /// adds a call whose id is the item's `call_id`, else its item id.
  fn item_slot(&mut self, json: &Value, item: Option<&Value>) -> usize {
    let source = item.unwrap_or(json);
    let item_id = get_str(source, if item.is_some() { "id" } else { "item_id" });
    let output_index = json.get("output_index").and_then(Value::as_u64);
    let call_id = get_first_non_empty_str(source, &["call_id"]);
    let by_item = item_id.and_then(|item_id| self.slot_by_item.get(item_id).copied());
    // An output index only stands for the item when no other item id holds it.
    let by_output = output_index
      .and_then(|index| self.slot_by_output.get(&index).copied())
      .filter(|slot| {
        item_id.is_none_or(|item_id| {
          !self
            .slot_by_item
            .iter()
            .any(|(other, bound)| bound == slot && other != item_id)
        })
      });
    let by_call_id = if item.is_none() && item_id.is_none() && output_index.is_none() {
      call_id.and_then(|call_id| self.calls.find(|call| call.call_id == call_id))
    } else {
      None
    };
    let slot = by_item.or(by_output).or(by_call_id).unwrap_or_else(|| {
      let id = call_id
        .or(item_id)
        .map(ToString::to_string)
        .unwrap_or_else(|| match output_index {
          Some(index) => format!("output_{index}"),
          None => format!("call_{}", self.calls.len()),
        });
      self.calls.add(id)
    });
    if let Some(call_id) = call_id {
      let call = self.calls.get_mut(slot);
      if !call.is_published() {
        call.call_id = call_id.to_string();
      }
      self.authoritative_call_id.insert(slot);
    }
    if let Some(item_id) = item_id {
      self.slot_by_item.insert(item_id.to_string(), slot);
    }
    if let Some(index) = output_index {
      self.slot_by_output.insert(index, slot);
    }
    slot
  }

  fn flush_pending_deltas(&mut self, slot: usize, events: &mut Vec<StreamEvent>) {
    let Some(deltas) = self.pending_deltas.remove(&slot) else {
      return;
    };
    let call = self.calls.get(slot);
    let call_id = call.call_id.clone();
    let fallback_name = call.name.clone();
    for (name, arguments_delta) in deltas {
      events.push(StreamEvent::ToolCallDelta {
        call_id: call_id.clone(),
        name: name.or_else(|| fallback_name.clone()),
        arguments_delta,
      });
    }
  }

  fn flush_all_pending_deltas(&mut self, events: &mut Vec<StreamEvent>) {
    let mut slots: Vec<usize> = self.pending_deltas.keys().copied().collect();
    slots.sort_unstable();
    for slot in slots {
      self.flush_pending_deltas(slot, events);
    }
  }

  fn restate_slot(
    &mut self,
    slot: usize,
    name: Option<&str>,
    arguments: Option<WireArguments>,
    item_id: Option<&str>,
  ) -> usize {
    let restated = self.calls.restate(slot, name, arguments);
    if restated != slot {
      if self.authoritative_call_id.contains(&slot) {
        self.authoritative_call_id.insert(restated);
      }
      if let Some(deltas) = self.pending_deltas.remove(&slot) {
        self.pending_deltas.entry(restated).or_default().extend(deltas);
      }
      self.slot_by_item.retain(|_, bound| *bound != slot);
      self.slot_by_output.retain(|_, bound| *bound != slot);
      if let Some(item_id) = item_id {
        self.slot_by_item.insert(item_id.to_string(), restated);
      }
    }
    restated
  }

  /// Applies what a `function_call` item states to its call and returns the
  /// slot that holds it.
  fn apply_item(&mut self, slot: usize, item: &Value, events: &mut Vec<StreamEvent>) -> usize {
    let call = self.calls.get_mut(slot);
    if !call.is_published()
      && let Some(call_id) = get_first_non_empty_str(item, &["call_id"])
    {
      call.call_id = call_id.to_string();
      self.authoritative_call_id.insert(slot);
    }
    let arguments = match item.get("arguments") {
      // An empty text before any argument event is a placeholder.
      Some(Value::String(text)) if text.is_empty() => None,
      arguments => arguments.map(WireArguments::stated),
    };
    let restated = self.restate_slot(slot, get_str(item, "name"), arguments, get_str(item, "id"));
    if self.authoritative_call_id.contains(&restated) {
      self.flush_pending_deltas(restated, events);
    }
    restated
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
        let slot = self.item_slot(json, None);
        let delta = get_first_str_or(json, &["delta", "arguments_delta", "arguments"], "").to_string();

        let call = self.calls.get_mut(slot);
        if let Some(name) = get_str(json, "name") {
          call.name = Some(name.to_string());
        }
        call.arguments.append(&delta);

        if self.authoritative_call_id.contains(&slot) {
          self.flush_pending_deltas(slot, events);
          let call = self.calls.get(slot);
          events.push(StreamEvent::ToolCallDelta {
            call_id: call.call_id.clone(),
            name: call.name.clone(),
            arguments_delta: delta,
          });
        } else {
          let name = call.name.clone();
          self.pending_deltas.entry(slot).or_default().push((name, delta));
        }
      }
      "response.function_call_arguments.done" | "response.function_call.done" => {
        let slot = self.item_slot(json, None);
        let slot = self.restate_slot(
          slot,
          get_str(json, "name"),
          json.get("arguments").map(WireArguments::stated),
          get_str(json, "item_id"),
        );
        if self.authoritative_call_id.contains(&slot) {
          self.flush_pending_deltas(slot, events);
          self.calls.publish([slot], events);
        }
      }
      "response.output_item.added" => {
        let item = json.get("item").cloned().unwrap_or_else(|| json.clone());
        match get_str_or(&item, "type", "") {
          "function_call" => {
            let slot = self.item_slot(json, Some(&item));
            self.apply_item(slot, &item, events);
          }
          "function_call_output" => {
            let call_id = get_first_non_empty_str(&item, &["call_id", "id"])
              .unwrap_or("call_0")
              .to_string();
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
            let slot = self.item_slot(json, Some(&item));
            let slot = self.apply_item(slot, &item, events);
            if !self.calls.get(slot).is_published() && self.calls.get(slot).name.is_some() {
              self.flush_pending_deltas(slot, events);
            }
            self.calls.publish([slot], events);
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
        // The final output completes what the stream left incomplete; some
        // servers only report `encrypted_content` there.
        if event_name == "response.completed"
          && let Some(output) = response.get("output").and_then(Value::as_array)
        {
          for (index, item) in output.iter().enumerate() {
            match get_str(item, "type") {
              Some("reasoning") => self.handle_reasoning_item(item, Some(format!("output:{index}")), events),
              Some("function_call") if !self.calls.is_rejected() => {
                let position = serde_json::json!({ "output_index": index });
                let slot = self.item_slot(&position, Some(item));
                self.apply_item(slot, item, events);
              }
              _ => {}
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
    let mut events = Vec::new();
    if self.calls.end_rejected(&mut events, self.usage.as_ref()) {
      return events;
    }
    vec![unexpected_eof_error()]
  }

  fn flush_terminal_events(&mut self, flush_pending_tool_calls: bool) -> Vec<StreamEvent> {
    let mut events = Vec::new();

    if !self.calls.is_rejected() {
      self.flush_all_pending_deltas(&mut events);
    }
    if flush_pending_tool_calls {
      self.calls.publish_all(&mut events);
    }
    if self.calls.end_rejected(&mut events, self.usage.as_ref()) {
      return events;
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
  /// One call per `tool_use` content block.
  calls: CallAssembly,
  slot_by_block: HashMap<i64, usize>,
  /// Thinking block index -> signature accumulated from `signature_delta`,
  /// emitted when the block stops.
  thinking_signatures: HashMap<i64, String>,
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
  /// One call per function call. Gemini frames carry only new parts, indexed
  /// from 0 in every frame; a part repeating a call's id and name updates it.
  calls: CallAssembly,
  /// The number a new call without an id is named after: the next free one.
  next_tool_slot: usize,
  /// The function call that is the preceding part (across frames), which a
  /// following signature-only part belongs to.
  last_call_slot: Option<usize>,
  /// The calls the parts of the current frame stated.
  frame_calls: Vec<usize>,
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

    if !self.calls.is_rejected()
      && let Some(candidates) = json.get("candidates").and_then(Value::as_array)
      && let Some(candidate) = candidates.first()
    {
      self.handle_candidate(candidate, &mut events);
    }
    if let Some(usage) = self.usage.take() {
      let usage = if self.finish_reason.is_some() || self.calls.is_rejected() {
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
      self.frame_calls.clear();
      for (index, part) in parts.iter().enumerate() {
        self.handle_part(index, part, events);
      }
    }
  }

  fn handle_part(&mut self, index: usize, part: &Value, events: &mut Vec<StreamEvent>) {
    // A function call part may carry its signature inside `functionCall`.
    let signature = get_first_non_empty_str(part, &["thoughtSignature", "thought_signature"]).or_else(|| {
      part
        .get("functionCall")
        .or_else(|| part.get("function_call"))
        .and_then(|function_call| get_first_non_empty_str(function_call, &["thoughtSignature", "thought_signature"]))
    });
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
      let explicit_id = get_first_non_empty_str(function_call, &["id", "callId", "call_id"]);
      // A part in a later frame naming a call's id restates that call; two
      // parts of one frame are always two calls.
      let existing = explicit_id.and_then(|explicit_id| {
        self
          .calls
          .find(|call| call.call_id == explicit_id && !call.is_published())
          .filter(|slot| !self.frame_calls.contains(slot))
      });
      let arguments = function_call
        .get("args")
        .map(WireArguments::stated)
        .unwrap_or_else(|| WireArguments::Value(Value::Object(Map::new())));
      let previous = existing
        .map(|slot| self.calls.get(slot).arguments.text())
        .unwrap_or_default();
      let slot = existing.unwrap_or_else(|| {
        let number = index.max(self.next_tool_slot);
        self.next_tool_slot = number + 1;
        let call_id = explicit_id
          .map(ToString::to_string)
          .unwrap_or_else(|| synthesize_tool_call_id(&name, number));
        self.calls.add(call_id)
      });
      // A call without `args` takes none; an explicit `null` stays visible.
      let slot = self.calls.restate(slot, Some(&name), Some(arguments));
      self.frame_calls.push(slot);
      self.last_call_slot = Some(slot);
      let call = self.calls.get_mut(slot);
      let delta = diff_stream_text(&previous, &call.arguments.text());
      if let Some(signature) = signature {
        call.follow_up = Some(reasoning_signature(
          signature,
          None,
          false,
          ReasoningOrigin::GeminiPartSignature,
        ));
      }
      events.push(StreamEvent::ToolCallDelta {
        call_id: call.call_id.clone(),
        name: Some(name),
        arguments_delta: delta,
      });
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
    if let Some(slot) = self.last_call_slot {
      let call = self.calls.get_mut(slot);
      if !call.is_published() && call.follow_up.is_none() {
        call.follow_up = Some(reasoning_signature(
          signature,
          None,
          false,
          ReasoningOrigin::GeminiPartSignature,
        ));
        return true;
      }
    }
    false
  }

  /// Streams content in part order. A function call's place is its first
  /// `ToolCallDelta`, so nothing waits behind a call that is still buffered.
  fn emit_content(&mut self, events: &mut Vec<StreamEvent>, content: Vec<StreamEvent>) {
    events.extend(content);
  }

  /// Ends the stream at transport EOF. Gemini has no terminal event besides
  /// a candidate `finishReason` (or `[DONE]`): without one the stream was cut
  /// off and ends with an `unexpected_eof` error, dropping buffered tool calls.
  pub fn finish(&mut self) -> Vec<StreamEvent> {
    if self.finished {
      return Vec::new();
    }

    self.finished = true;
    if self.finish_reason.is_none() && !self.calls.is_rejected() {
      return vec![unexpected_eof_error()];
    }
    self.flush_terminal_events()
  }

  fn flush_terminal_events(&mut self) -> Vec<StreamEvent> {
    let mut events = Vec::new();
    self.calls.publish_all(&mut events);
    if self.calls.end_rejected(&mut events, self.usage.as_ref()) {
      return events;
    }
    let has_tool_calls = !self.calls.is_empty();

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
    timings: fresh.timings.or_else(|| previous.timings.clone()),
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
    timings: previous.timings.clone(),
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
    timings: previous.timings,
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
    if (!self.calls.is_rejected() || terminal_or_usage) && self.handle_event(event_name, &json, &mut events) {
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
            let call_id = get_first_non_empty_str(&block, &["id"]).unwrap_or("call_0");
            // A block started again at its index restates its call.
            let slot = match self.slot_by_block.get(&index) {
              Some(&slot) if self.calls.get(slot).call_id == call_id => slot,
              _ => self.calls.add(call_id.to_string()),
            };
            // The initial input stands unless argument deltas follow.
            let slot = self.calls.restate(
              slot,
              Some(get_str_or(&block, "name", "")),
              block.get("input").map(WireArguments::stated),
            );
            self.slot_by_block.insert(index, slot);
            let call = self.calls.get_mut(slot);
            if let Some(thought) = get_str(&block, "thought") {
              call.thought = Some(thought.to_string());
            }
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
          "signature_delta" => {
            if let Some(signature) = get_str(&delta, "signature") {
              self.thinking_signatures.entry(index).or_default().push_str(signature);
            }
          }
          "input_json_delta" => {
            if let Some(partial_json) = get_str(&delta, "partial_json")
              && let Some(&slot) = self.slot_by_block.get(&index)
            {
              let call = self.calls.get_mut(slot);
              call.arguments.append(partial_json);
              events.push(StreamEvent::ToolCallDelta {
                call_id: call.call_id.clone(),
                name: call.name.clone(),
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
        if let Some(&slot) = self.slot_by_block.get(&index) {
          self.calls.publish([slot], events);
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
    let mut events = Vec::new();
    if self.calls.end_rejected(&mut events, self.usage.as_ref()) {
      return events;
    }
    vec![unexpected_eof_error()]
  }

  fn flush_terminal_events(&mut self) -> Vec<StreamEvent> {
    let mut events = Vec::new();

    self.calls.publish_all(&mut events);
    if self.calls.end_rejected(&mut events, self.usage.as_ref()) {
      return events;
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
  use crate::utils::parse_json_string;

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

    let timings = crate::core::CoreTimings {
      queue_ms: Some(1.2),
      prefill_ms: Some(25.0),
      decode_ms: Some(140.0),
      prefill_tokens: Some(33),
      prefill_tok_s: Some(1320.0),
      decode_tok_s: Some(50.0),
    };
    let usage = CoreUsage {
      prompt_tokens: 33,
      completion_tokens: 7,
      total_tokens: 40,
      cached_tokens: Some(20),
      cache_write_tokens: Some(10),
      reasoning_tokens: Some(2),
      reported: true,
      timings: Some(timings.clone()),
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
    let chat_usage = last_usage(&events).unwrap();
    assert_eq!(chat_usage.timings, Some(timings.clone()));
    assert_eq!(counts(chat_usage), (33, 7, Some(20), Some(10), Some(2)));

    let mut responses = OpenaiResponsesStreamEncoder::default();
    let frames = stream.iter().flat_map(|event| responses.push_event(event)).collect();
    let events = parse(OpenaiResponsesStreamParser::default(), frames);
    let responses_usage = last_usage(&events).unwrap();
    assert_eq!(responses_usage.timings, Some(timings));
    assert_eq!(counts(responses_usage), (33, 7, Some(20), Some(10), Some(2)));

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
      .position(|event| matches!(event, StreamEvent::ToolCall { call_id, .. } if call_id == "read_0"))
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
        ("read_0", "read", json!({"path":"a"})),
        ("write_1", "write", json!({"text":"hi"})),
      ]
    );
    let read = events
      .iter()
      .position(|event| matches!(event, StreamEvent::ToolCall { call_id, .. } if call_id == "read_0"))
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
      .position(|event| matches!(event, StreamEvent::ToolCall { call_id, .. } if call_id == "read_0"))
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
        "call read_0",
        "sig sig_a",
        "call write_1",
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
      vec!["call read_0", "text between", "call write_1", "text after"]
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
    assert_eq!(ids, ["read_0", "read_1"]);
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

  #[test]
  fn every_parser_publishes_calls_through_one_checked_exit() {
    let responses_completed = |output: Value| json!({"type":"response.completed","response":{"id":"r","model":"m","status":"completed","output":output,"usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}});
    let created = json!({"type":"response.created","response":{"id":"r","model":"m"}});
    let added = |id: &str, index: u64| json!({"type":"response.output_item.added","output_index":index,"item":{"type":"function_call","id":id,"call_id":"x","name":"read","arguments":""}});
    let arguments_done = |id: &str, index: u64, arguments: Value| json!({"type":"response.function_call_arguments.done","output_index":index,"item_id":id,"arguments":arguments});
    let item = |id: &str| json!({"type":"function_call","id":id,"call_id":"x","name":"read","arguments":"{}"});

    // Chat: `null` as streamed text is null arguments too.
    let events = run_to_end(
      OpenaiChatStreamParser::default(),
      vec![
        json!({"id":"c","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"x","function":{"name":"read","arguments":"nu"}}]}}]}),
        json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ll"}}]}}]}),
        json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}),
      ],
    );
    assert_rejected(&events, "invalid_tool_arguments", Some(12));
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::ToolCall { .. })), 0);

    // Chat: a JSON null in a delta stands until a fragment replaces it.
    for (fragments, rejected) in [(vec![], true), (vec!["{}"], false)] {
      let mut frames = vec![
        json!({"id":"c","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"x","function":{"name":"read","arguments":null}}]}}]}),
      ];
      for fragment in fragments {
        frames.push(json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":fragment}}]}}]}));
      }
      frames.push(json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}));
      let events = run_to_end(OpenaiChatStreamParser::default(), frames);
      if rejected {
        assert_rejected(&events, "invalid_tool_arguments", Some(12));
      } else {
        assert!(matches!(events.last(), Some(StreamEvent::Done { .. })), "{events:#?}");
      }
    }

    // Responses: argument completion alone, with null as JSON or as text.
    for arguments in [Value::Null, json!("null")] {
      let events = run_to_end(
        OpenaiResponsesStreamParser::default(),
        vec![
          created.clone(),
          added("a", 0),
          arguments_done("a", 0, arguments),
          responses_completed(json!([])),
        ],
      );
      assert_rejected(&events, "invalid_tool_arguments", Some(12));
      assert_eq!(count(&events, |event| matches!(event, StreamEvent::ToolCall { .. })), 0);
    }
    // Responses: two items naming one call id, completed by arguments alone or
    // by the final output alone.
    for frames in [
      vec![
        created.clone(),
        added("a", 0),
        added("b", 1),
        arguments_done("a", 0, json!("{}")),
        arguments_done("b", 1, json!("{}")),
        responses_completed(json!([])),
      ],
      vec![created.clone(), responses_completed(json!([item("a"), item("b")]))],
    ] {
      let events = run_to_end(OpenaiResponsesStreamParser::default(), frames);
      assert_rejected(&events, "duplicate_tool_call", Some(12));
    }
    // Responses: an item done reported again without its id is the same call.
    let events = run_to_end(
      OpenaiResponsesStreamParser::default(),
      vec![
        created.clone(),
        json!({"type":"response.output_item.done","output_index":0,"item":item("fc0")}),
        json!({"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","call_id":"x","name":"read","arguments":"{}"}}),
        responses_completed(json!([])),
      ],
    );
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::ToolCall { .. })), 1);
    assert!(matches!(events.last(), Some(StreamEvent::Done { .. })), "{events:#?}");

    // Anthropic: the initial input stands when no delta follows.
    let anthropic = |input: Value| {
      vec![
        json!({"type":"message_start","message":{"id":"a","model":"m","usage":{"input_tokens":10,"output_tokens":0}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"x","name":"read","input":input}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}),
        json!({"type":"message_stop"}),
      ]
    };
    let events = run_to_end(AnthropicStreamParser::default(), anthropic(Value::Null));
    assert_rejected(&events, "invalid_tool_arguments", Some(12));
    let events = run_to_end(AnthropicStreamParser::default(), anthropic(json!({"path":"a"})));
    assert!(events.iter().any(|event| matches!(
      event,
      StreamEvent::ToolCall { arguments, .. } if *arguments == json!({"path":"a"})
    )));

    // Gemini: one id under another name in a later frame is another call; the
    // same call reported again stays one.
    let gemini = |second: &str| {
      vec![
        json!({"responseId":"g","candidates":[{"content":{"parts":[{"functionCall":{"id":"x","name":"read","args":{}}}]}}]}),
        json!({"responseId":"g","candidates":[{"content":{"parts":[{"functionCall":{"id":"x","name":second,"args":{}}}]}}]}),
        json!({"responseId":"g","candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2,"totalTokenCount":12}}),
      ]
    };
    let events = run_to_end(GeminiStreamParser::default(), gemini("write"));
    assert_rejected(&events, "duplicate_tool_call", Some(12));
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::ToolCall { .. })), 0);
    let events = run_to_end(GeminiStreamParser::default(), gemini("read"));
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::ToolCall { .. })), 1);
    assert!(matches!(events.last(), Some(StreamEvent::Done { .. })), "{events:#?}");
  }

  /// How the second statement of call `x` reaches the parser.
  #[derive(Clone, Copy, Debug, PartialEq)]
  enum Restatement {
    /// A sibling position in the same frame.
    SameFrame,
    /// The same position again in a later frame.
    LaterFrame,
  }

  /// Frames stating call `x` as `first`, then as `second`, each a name and
  /// its arguments.
  type Framing = fn(Restatement, (&str, &Value), (&str, &Value)) -> Vec<Value>;

  fn chat_framing(how: Restatement, first: (&str, &Value), second: (&str, &Value)) -> Vec<Value> {
    let item = |(name, arguments): (&str, &Value)| {
      let arguments = if arguments.is_null() {
        Value::Null
      } else {
        json!(arguments.to_string())
      };
      json!({"id":"x","type":"function","function":{"name":name,"arguments":arguments}})
    };
    let usage = json!({"prompt_tokens":10,"completion_tokens":2,"total_tokens":12});
    match how {
      Restatement::SameFrame => vec![
        json!({"id":"c","model":"m","choices":[{"message":{"role":"assistant","tool_calls":[item(first),item(second)]},"finish_reason":"tool_calls"}],"usage":usage}),
      ],
      Restatement::LaterFrame => vec![
        json!({"id":"c","model":"m","choices":[{"message":{"role":"assistant","tool_calls":[item(first)]}}]}),
        json!({"choices":[{"message":{"role":"assistant","tool_calls":[item(second)]},"finish_reason":"tool_calls"}],"usage":usage}),
      ],
    }
  }

  fn responses_framing(how: Restatement, first: (&str, &Value), second: (&str, &Value)) -> Vec<Value> {
    let item = |id: &str, (name, arguments): (&str, &Value)| {
      let arguments = if arguments.is_null() {
        Value::Null
      } else {
        json!(arguments.to_string())
      };
      json!({"type":"function_call","id":id,"call_id":"x","name":name,"arguments":arguments})
    };
    let created = json!({"type":"response.created","response":{"id":"r","model":"m"}});
    let completed = |output: Value| json!({"type":"response.completed","response":{"id":"r","model":"m","status":"completed","output":output,"usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}});
    match how {
      Restatement::SameFrame => vec![created, completed(json!([item("fa", first), item("fb", second)]))],
      Restatement::LaterFrame => vec![
        created,
        json!({"type":"response.output_item.added","output_index":0,"item":item("fa", first)}),
        json!({"type":"response.output_item.done","output_index":0,"item":item("fa", second)}),
        completed(json!([])),
      ],
    }
  }

  fn anthropic_framing(how: Restatement, first: (&str, &Value), second: (&str, &Value)) -> Vec<Value> {
    let start = |index: u64, (name, input): (&str, &Value)| json!({"type":"content_block_start","index":index,"content_block":{"type":"tool_use","id":"x","name":name,"input":input}});
    let stop = |index: u64| json!({"type":"content_block_stop","index":index});
    let mut frames = vec![
      json!({"type":"message_start","message":{"id":"a","model":"m","usage":{"input_tokens":10,"output_tokens":0}}}),
    ];
    match how {
      Restatement::SameFrame => frames.extend([start(0, first), stop(0), start(1, second), stop(1)]),
      Restatement::LaterFrame => frames.extend([start(0, first), start(0, second), stop(0)]),
    }
    frames.extend([
      json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}),
      json!({"type":"message_stop"}),
    ]);
    frames
  }

  fn gemini_framing(how: Restatement, first: (&str, &Value), second: (&str, &Value)) -> Vec<Value> {
    let part = |(name, args): (&str, &Value)| json!({"functionCall":{"id":"x","name":name,"args":args}});
    let frame = |parts: Value| json!({"responseId":"g","candidates":[{"content":{"role":"model","parts":parts}}]});
    let end = json!({"responseId":"g","candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2,"totalTokenCount":12}});
    match how {
      Restatement::SameFrame => vec![frame(json!([part(first), part(second)])), end],
      Restatement::LaterFrame => vec![frame(json!([part(first)])), frame(json!([part(second)])), end],
    }
  }

  fn run_framing(protocol: usize, frames: Vec<Value>) -> Vec<StreamEvent> {
    match protocol {
      0 => run_to_end(OpenaiChatStreamParser::default(), frames),
      1 => run_to_end(OpenaiResponsesStreamParser::default(), frames),
      2 => run_to_end(AnthropicStreamParser::default(), frames),
      _ => run_to_end(GeminiStreamParser::default(), frames),
    }
  }

  /// One table decides, for every protocol, what a call stated twice under
  /// one id becomes: two sibling positions are two calls, so the id repeats;
  /// a later statement of the same position under its name updates the call,
  /// and under another name is another call.
  #[test]
  fn a_call_stated_twice_means_the_same_on_every_protocol() {
    let framings: [(&str, Framing); 4] = [
      ("chat", chat_framing),
      ("responses", responses_framing),
      ("anthropic", anthropic_framing),
      ("gemini", gemini_framing),
    ];
    let first_arguments = json!({"a":0});
    let mut cells = 0;
    let mut failed = Vec::new();
    for (protocol, (protocol_name, framing)) in framings.into_iter().enumerate() {
      for how in [Restatement::SameFrame, Restatement::LaterFrame] {
        for second_name in ["read", "write"] {
          for second_arguments in [json!({"a":0}), json!({"a":1}), Value::Null] {
            cells += 1;
            // `Ok` is the one call published; `Err` the terminal error code.
            let expected: Result<(&str, &Value), &str> = match (how, second_name, &second_arguments) {
              (Restatement::SameFrame, ..) | (_, "write", _) => Err("duplicate_tool_call"),
              (_, _, Value::Null) => Err("invalid_tool_arguments"),
              _ => Ok(("read", &second_arguments)),
            };
            let events = run_framing(
              protocol,
              framing(how, ("read", &first_arguments), (second_name, &second_arguments)),
            );
            let calls: Vec<_> = events
              .iter()
              .filter_map(|event| match event {
                StreamEvent::ToolCall { name, arguments, .. } => Some((name.as_str(), arguments)),
                _ => None,
              })
              .collect();
            let outcome: Result<(&str, &Value), &str> = match events.last() {
              Some(StreamEvent::Done { .. }) if calls.len() == 1 => Ok(calls[0]),
              Some(StreamEvent::Error { code: Some(code), .. })
                if count(&events, |event| matches!(event, StreamEvent::Error { .. })) == 1
                  && !events.iter().any(|event| matches!(event, StreamEvent::Done { .. }))
                  && last_usage(&events).map(|usage| usage.total_tokens) == Some(12) =>
              {
                Err(code.as_str())
              }
              _ => Err("unexpected end"),
            };
            if outcome != expected {
              failed.push(format!(
                "{protocol_name} {how:?} second={second_name} {second_arguments}: expected {expected:?}, got \
                 {outcome:?}"
              ));
            }
          }
        }
      }
    }
    assert_eq!(cells, 48);
    assert!(
      failed.is_empty(),
      "{} of {cells} cells differ:\n{}",
      failed.len(),
      failed.join("\n")
    );
  }

  /// Each completed call with the Gemini part signature that follows it.
  fn gemini_calls_with_signatures(events: &[StreamEvent]) -> Vec<(String, String, Value, Option<String>)> {
    events
      .iter()
      .enumerate()
      .filter_map(|(index, event)| match event {
        StreamEvent::ToolCall {
          call_id,
          name,
          arguments,
          thought,
        } => {
          assert_eq!(thought, &None, "a Gemini signature never rides on the call");
          let signature = match events.get(index + 1) {
            Some(StreamEvent::ReasoningSignature {
              signature,
              origin: Some(ReasoningOrigin::GeminiPartSignature),
              ..
            }) => signature.clone(),
            _ => None,
          };
          Some((call_id.clone(), name.clone(), arguments.clone(), signature))
        }
        _ => None,
      })
      .collect()
  }

  #[test]
  fn gemini_stream_should_preserve_tool_call_thought_signature_and_valid_ids() {
    let is_valid_id =
      |id: &str| !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');

    // 1. camelCase, snake_case or nested signatures, an empty signature and a
    //    parallel call without one.
    for (part, expected) in [
      (
        json!({ "functionCall": { "name": "doc_search", "args": { "query": "a" } }, "thoughtSignature": "sig_camel" }),
        Some("sig_camel"),
      ),
      (
        json!({ "functionCall": { "name": "doc_search", "args": { "query": "a" } }, "thought_signature": "sig_snake" }),
        Some("sig_snake"),
      ),
      (
        json!({ "functionCall": { "name": "doc_search", "args": { "query": "a" }, "thoughtSignature": "sig_nested" } }),
        Some("sig_nested"),
      ),
      (
        json!({ "functionCall": { "name": "doc_search", "args": { "query": "a" } }, "thoughtSignature": "" }),
        None,
      ),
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
                part,
                { "functionCall": { "name": "doc_read", "args": { "docId": "1" } } }
              ]
            },
            "finishReason": "STOP"
          }]
        })))
        .unwrap();
      events.extend(parser.finish());

      let calls = gemini_calls_with_signatures(&events);
      assert_eq!(calls.len(), 2, "{expected:?}");
      assert_eq!(calls[0].1, "doc_search");
      assert_eq!(calls[0].3.as_deref(), expected);
      assert_eq!(calls[0].0, "doc_search_1");
      assert_eq!(calls[1].1, "doc_read");
      assert_eq!(calls[1].3, None);
      assert!(is_valid_id(&calls[1].0), "invalid call_id: {}", calls[1].0);
    }

    // 2. Separate SSE chunks delivering distinct functionCalls at part index 0
    //    and explicit call_id preservation.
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

    let calls = gemini_calls_with_signatures(&events);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].0, "fc_explicit_1");
    assert_eq!(calls[0].2, json!({ "query": "first" }));
    assert_eq!(calls[0].3.as_deref(), Some("sig_chunk_1"));
    assert!(is_valid_id(&calls[1].0), "invalid call_id: {}", calls[1].0);
    assert_ne!(calls[0].0, calls[1].0);
    assert_eq!(calls[1].2, json!({ "query": "second" }));
    assert_eq!(calls[1].3.as_deref(), Some("sig_chunk_2"));
  }

  #[test]
  fn gemini_identical_calls_without_ids_in_two_frames_are_two_calls() {
    let mut parser = GeminiStreamParser::default();
    let part = json!({ "functionCall": { "name": "refresh", "args": {} } });
    let mut events = parser
      .push_frame(frame(
        json!({ "candidates": [{ "content": { "role": "model", "parts": [part.clone()] } }] }),
      ))
      .unwrap();
    events.extend(
      parser
        .push_frame(frame(json!({
          "candidates": [{ "content": { "role": "model", "parts": [part] }, "finishReason": "STOP" }]
        })))
        .unwrap(),
    );
    events.extend(parser.finish());

    let calls = gemini_calls_with_signatures(&events);
    assert_eq!(
      calls
        .iter()
        .map(|(id, name, arguments, _)| (id.as_str(), name.as_str(), arguments.clone()))
        .collect::<Vec<_>>(),
      [("refresh_0", "refresh", json!({})), ("refresh_1", "refresh", json!({}))]
    );
  }

  #[test]
  fn responses_function_call_deltas_before_item_done_do_not_drift_call_id() {
    let mut parser = OpenaiResponsesStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"type":"response.created","response":{"id":"resp_drift","model":"vf","status":"in_progress"}}),
        json!({"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"delta":"{\"path\":"}),
        json!({"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"delta":"\"a.txt\"}"}),
        json!({"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read","arguments":"{\"path\":\"a.txt\"}"}}),
        json!({"type":"response.completed","response":{"id":"resp_drift","model":"vf","status":"completed","usage":{"input_tokens":3,"output_tokens":2,"total_tokens":5}}}),
      ],
    );
    events.extend(parser.finish());

    assert_eq!(
      count(&events, |event| matches!(
        event,
        StreamEvent::ToolCallDelta { call_id, .. } | StreamEvent::ToolCall { call_id, .. } if call_id == "fc_1"
      )),
      0,
      "provisional item_id must not leak into tool call events: {events:#?}"
    );
    assert_eq!(
      count(&events, |event| matches!(
        event,
        StreamEvent::ToolCall { call_id, name, arguments, .. }
          if call_id == "call_1" && name == "read" && *arguments == json!({"path":"a.txt"})
      )),
      1,
      "{events:#?}"
    );
    let streamed: String = events
      .iter()
      .filter_map(|event| match event {
        StreamEvent::ToolCallDelta {
          call_id,
          arguments_delta,
          ..
        } if call_id == "call_1" => Some(arguments_delta.as_str()),
        _ => None,
      })
      .collect();
    assert_eq!(parse_json_string(&streamed), json!({"path":"a.txt"}), "{events:#?}");
    assert!(matches!(events.last(), Some(StreamEvent::Done { .. })), "{events:#?}");
    assert_eq!(count(&events, |event| matches!(event, StreamEvent::Error { .. })), 0);
  }

  #[test]
  fn responses_arguments_done_without_call_id_waits_for_item_done() {
    let mut parser = OpenaiResponsesStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"type":"response.created","response":{"id":"resp_wait","model":"vf","status":"in_progress"}}),
        json!({"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_1","name":"read","arguments":""}}),
        json!({"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"delta":"{\"path\":"}),
        json!({"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"delta":"\"a.txt\"}"}),
        json!({"type":"response.function_call_arguments.done","item_id":"fc_1","output_index":0,"arguments":"{\"path\":\"a.txt\"}"}),
        json!({"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read","arguments":"{\"path\":\"a.txt\"}"}}),
        json!({"type":"response.completed","response":{"id":"resp_wait","model":"vf","status":"completed","usage":{"input_tokens":3,"output_tokens":2,"total_tokens":5}}}),
      ],
    );
    events.extend(parser.finish());

    assert_eq!(
      count(&events, |event| matches!(
        event,
        StreamEvent::ToolCallDelta { call_id, .. } | StreamEvent::ToolCall { call_id, .. } if call_id == "fc_1"
      )),
      0,
      "provisional fc_1 must not leak: {events:#?}"
    );
    assert_eq!(
      count(&events, |event| matches!(
        event,
        StreamEvent::ToolCall { call_id, name, arguments, .. }
          if call_id == "call_1" && name == "read" && *arguments == json!({"path":"a.txt"})
      )),
      1,
      "{events:#?}"
    );
    let streamed: String = events
      .iter()
      .filter_map(|event| match event {
        StreamEvent::ToolCallDelta {
          call_id,
          name: Some(name),
          arguments_delta,
        } if call_id == "call_1" && name == "read" => Some(arguments_delta.as_str()),
        _ => None,
      })
      .collect();
    assert_eq!(parse_json_string(&streamed), json!({"path":"a.txt"}), "{events:#?}");

    // Server that never sends `call_id` still completes cleanly at terminal
    // flush.
    let mut parser = OpenaiResponsesStreamParser::default();
    let mut events = push_all(
      &mut parser,
      vec![
        json!({"type":"response.created","response":{"id":"resp_only","model":"vf","status":"in_progress"}}),
        json!({"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_only","name":"read","arguments":""}}),
        json!({"type":"response.function_call_arguments.delta","item_id":"fc_only","output_index":0,"delta":"{\"path\":\"b.txt\"}"}),
        json!({"type":"response.function_call_arguments.done","item_id":"fc_only","output_index":0,"arguments":"{\"path\":\"b.txt\"}"}),
        json!({"type":"response.completed","response":{"id":"resp_only","model":"vf","status":"completed","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}),
      ],
    );
    events.extend(parser.finish());
    assert_eq!(
      count(&events, |event| matches!(
        event,
        StreamEvent::ToolCall { call_id, name, arguments, .. }
          if call_id == "fc_only" && name == "read" && *arguments == json!({"path":"b.txt"})
      )),
      1,
      "{events:#?}"
    );
    assert!(matches!(events.last(), Some(StreamEvent::Done { .. })), "{events:#?}");
  }
}
