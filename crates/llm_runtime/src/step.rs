use std::collections::{HashMap, HashSet};

use llm_adapter::{
  backend::ChatProtocol,
  core::{CoreContent, CoreMessage, CoreRequest, CoreRole},
  protocol::anthropic,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{AccumulatedToolCall, RoundOutcome, ToolResultMessage};

/// The real target a model step was sent to, and the only target its private
/// continuation state may be replayed to.
///
/// `provider` is a stable, non-secret backend identity chosen by the host: it
/// tells apart managed and user keys, endpoints or deployments, accounts and
/// configuration generations. `protocol` is the dialect actually spoken and
/// `model` the final model name sent on the wire.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayKey {
  pub provider: String,
  pub protocol: ChatProtocol,
  pub model: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ReplayError {
  /// The target needs continuation state the history can not give it, so
  /// the request was never sent.
  #[error("target can not replay this history: {reason}")]
  TargetCannotReplay { reason: String },
  /// A trusted turn record that is damaged, of an unknown version or does
  /// not pair its calls and results.
  #[error("invalid turn record: {reason}")]
  InvalidRecord { reason: String },
  /// The request is not for the target named for it, so private state can
  /// not be chosen for it. Nothing was sent.
  #[error("request does not match its replay target: {reason}")]
  TargetMismatch { reason: String },
}

/// Version of the [`OpaqueTurn`] record layout.
const TURN_RECORD_VERSION: u32 = 1;

/// The private record of one finished turn: every step it added with its
/// source, ordered private content and paired results, ending with the
/// answer. Store [`Self::as_bytes`] with the turn on the server side and hand
/// them back to [`StepHistory::restore_trusted_turn`]. The bytes hold opaque
/// provider state: keep them out of client payloads, logs and public events.
#[derive(Clone, PartialEq, Eq)]
pub struct OpaqueTurn {
  bytes: Vec<u8>,
}

/// Shows the record's size, never its content.
impl std::fmt::Debug for OpaqueTurn {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("OpaqueTurn").field("bytes", &self.bytes.len()).finish()
  }
}

impl OpaqueTurn {
  pub(crate) fn new(steps: Vec<Step>) -> Result<Self, ReplayError> {
    let record = TurnRecord {
      version: TURN_RECORD_VERSION,
      steps,
    };
    let bytes = serde_json::to_vec(&record).map_err(|error| ReplayError::InvalidRecord {
      reason: error.to_string(),
    })?;
    Ok(Self { bytes })
  }

  #[must_use]
  pub fn as_bytes(&self) -> &[u8] {
    &self.bytes
  }

  #[must_use]
  pub fn into_bytes(self) -> Vec<u8> {
    self.bytes
  }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TurnRecord {
  version: u32,
  steps: Vec<Step>,
}

/// One model step with the target it came from and its paired tool results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Step {
  /// `None` when the host did not identify the target: such a step is never
  /// replayed with its private state.
  pub(crate) source: Option<ReplayKey>,
  pub(crate) assistant: CoreMessage,
  pub(crate) results: Vec<CoreMessage>,
}

#[derive(Debug, Clone, PartialEq)]
enum Entry {
  /// A message the host authorized as visible history. It carries no private
  /// state.
  Public(CoreMessage),
  /// A step the library produced or the host restored from its own records.
  Step(Step),
}

/// Conversation history that knows which target produced each model step.
///
/// Visible messages enter through [`Self::from_public`] and
/// [`Self::extend_public`], which drop any private continuation state they
/// carry. Private state only comes from steps the library produced, from
/// [`Self::restore_trusted_turn`] with a record the host stored itself and
/// checked the caller may read, or from [`Self::append_trusted_step`].
#[derive(Clone, Default, PartialEq)]
pub struct StepHistory {
  entries: Vec<Entry>,
}

/// Shows its size, never the private content of its steps.
impl std::fmt::Debug for StepHistory {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("StepHistory")
      .field("entries", &self.entries.len())
      .finish()
  }
}

impl StepHistory {
  /// History from visible messages only. Whatever source a message claims,
  /// its private continuation state is dropped.
  pub fn from_public(messages: impl IntoIterator<Item = CoreMessage>) -> Self {
    let mut history = Self::default();
    history.extend_public(messages);
    history
  }

  /// Number of public messages and steps.
  #[must_use]
  pub fn len(&self) -> usize {
    self.entries.len()
  }

  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.entries.is_empty()
  }

  pub(crate) fn truncate(&mut self, len: usize) {
    self.entries.truncate(len);
  }

  pub fn extend_public(&mut self, messages: impl IntoIterator<Item = CoreMessage>) {
    // A message left empty by dropping private state has nothing to replay.
    self.entries.extend(messages.into_iter().filter_map(|message| {
      let public = public_message(&message);
      if public.content.is_empty() && !message.content.is_empty() {
        None
      } else {
        Some(Entry::Public(public))
      }
    }));
  }

  /// Appends a finished step and its tool results. The results must pair
  /// one to one with the step's calls; on any mismatch the history is left
  /// unchanged.
  pub fn append(&mut self, outcome: RoundOutcome, results: &[ToolResultMessage]) -> Result<(), PairError> {
    self.append_step(outcome, results).map(|_| ())
  }

  pub(crate) fn append_step(
    &mut self,
    outcome: RoundOutcome,
    results: &[ToolResultMessage],
  ) -> Result<Step, PairError> {
    let results = pair_results(outcome.calls(), results)?;
    let step = Step {
      source: outcome.source,
      assistant: outcome.assistant,
      results,
    };
    self.entries.push(Entry::Step(step.clone()));
    Ok(step)
  }

  /// Appends a step the host restored from its own committed records: the
  /// verified source, the assistant message as the provider produced it and
  /// the results already committed for its calls.
  pub fn append_trusted_step(
    &mut self,
    source: ReplayKey,
    assistant: CoreMessage,
    results: &[ToolResultMessage],
  ) -> Result<(), PairError> {
    if assistant.role != CoreRole::Assistant {
      return Err(PairError::NotAssistant);
    }
    let calls = assistant_calls(&assistant);
    let results = pair_results(&calls, results)?;
    self.entries.push(Entry::Step(Step {
      source: Some(source),
      assistant,
      results,
    }));
    Ok(())
  }

  /// Appends the steps of a turn record the host stored itself. Only pass
  /// records read back from the host's own storage after checking the caller
  /// may read them, never client payloads, public events or imports. A
  /// damaged, unknown or inconsistent record is an error and changes nothing.
  pub fn restore_trusted_turn(&mut self, bytes: &[u8]) -> Result<(), ReplayError> {
    let invalid = |reason: String| ReplayError::InvalidRecord { reason };
    let record: TurnRecord = serde_json::from_slice(bytes).map_err(|error| invalid(error.to_string()))?;
    if record.version != TURN_RECORD_VERSION {
      return Err(invalid(format!("unknown version {}", record.version)));
    }
    // A finished turn ends with the model's answer, a step without calls.
    if record
      .steps
      .last()
      .is_none_or(|step| !assistant_calls(&step.assistant).is_empty())
    {
      return Err(invalid("the record does not end with an answer".to_string()));
    }
    for step in &record.steps {
      if step.assistant.role != CoreRole::Assistant {
        return Err(invalid("a step does not hold an assistant message".to_string()));
      }
      let results = step
        .results
        .iter()
        .map(|message| match (&message.role, message.content.as_slice()) {
          (
            CoreRole::Tool,
            [
              CoreContent::ToolResult {
                call_id,
                output,
                is_error,
              },
            ],
          ) => Ok(ToolResultMessage {
            call_id: call_id.clone(),
            output: output.clone(),
            is_error: *is_error,
          }),
          _ => Err(invalid("a step result is not one tool result".to_string())),
        })
        .collect::<Result<Vec<_>, _>>()?;
      let paired =
        pair_results(&assistant_calls(&step.assistant), &results).map_err(|error| invalid(error.to_string()))?;
      if paired != step.results {
        return Err(invalid("step results are not in call order".to_string()));
      }
    }
    self.entries.extend(record.steps.into_iter().map(Entry::Step));
    Ok(())
  }

  #[cfg(test)]
  pub(crate) fn push_step(&mut self, step: Step) {
    self.entries.push(Entry::Step(step));
  }

  /// The messages `target` may see: steps it produced keep their private
  /// state in place, every other step keeps only its public content.
  pub(crate) fn for_target(&self, target: Option<&ReplayKey>) -> Vec<CoreMessage> {
    let mut messages = Vec::new();
    for entry in &self.entries {
      match entry {
        Entry::Public(message) => messages.push(message.clone()),
        Entry::Step(step) => {
          if target.is_some() && target == step.source.as_ref() {
            messages.push(step.assistant.clone());
          } else {
            let public = public_message(&step.assistant);
            // Only private blocks and no calls: nothing is left for another
            // target.
            if !public.content.is_empty() || !step.results.is_empty() {
              messages.push(public);
            }
          }
          messages.extend(step.results.iter().cloned());
        }
      }
    }
    messages
  }
}

/// Builds the request for one candidate: `base` with the history projected
/// for `target`. Steps that target produced keep their private state in
/// place; every other step, and every step when the target is unknown
/// (`None`), keeps only its public content. Tool call ids stay for pairing.
pub fn prepare_step(
  base: &CoreRequest,
  history: &StepHistory,
  target: Option<&ReplayKey>,
) -> Result<CoreRequest, ReplayError> {
  prepare_projected(base, history, target, target.map(|target| target.protocol))
}

/// [`prepare_step`] with the target's protocol given apart from its trusted
/// identity: a candidate may know the dialect it speaks without a provider
/// identity that private state could be replayed to.
pub(crate) fn prepare_projected(
  base: &CoreRequest,
  history: &StepHistory,
  target: Option<&ReplayKey>,
  protocol: Option<ChatProtocol>,
) -> Result<CoreRequest, ReplayError> {
  if let Some(target) = target {
    if target.provider.is_empty() {
      return Err(ReplayError::TargetMismatch {
        reason: "the target has an empty provider identity".to_string(),
      });
    }
    if target.model != base.model {
      return Err(ReplayError::TargetMismatch {
        reason: format!("the request is for `{}`, the target is `{}`", base.model, target.model),
      });
    }
  }
  let mut request = base.clone();
  request.messages = history.for_target(target);
  // Cache breakpoints index the messages they were set for.
  if request.messages != base.messages
    && let Some(cache) = &mut request.prompt_cache
  {
    cache.breakpoints.clear();
  }
  if protocol == Some(ChatProtocol::AnthropicMessages) {
    check_anthropic_thinking(&request)?;
  }
  Ok(request)
}

/// With thinking enabled, Anthropic only accepts a tool-using assistant turn
/// that starts with the thinking block it signed. Stripped foreign state can
/// not be rebuilt, so such a history fails before anything is sent.
fn check_anthropic_thinking(request: &CoreRequest) -> Result<(), ReplayError> {
  // Only a turn that continues after tool results needs its signed thinking.
  if request.messages.last().map(|message| &message.role) != Some(&CoreRole::Tool) {
    return Ok(());
  }
  let body = anthropic::request::encode(request, false);
  let thinking = body["thinking"]["type"].as_str();
  if thinking.is_none() || thinking == Some("disabled") {
    return Ok(());
  }
  let Some(last_tool_turn) = body["messages"].as_array().and_then(|messages| {
    messages.iter().rev().find(|message| {
      message["role"] == "assistant"
        && message["content"]
          .as_array()
          .is_some_and(|blocks| blocks.iter().any(|block| block["type"] == "tool_use"))
    })
  }) else {
    return Ok(());
  };
  let starts_with_thinking = last_tool_turn["content"]
    .as_array()
    .and_then(|blocks| blocks.first())
    .is_some_and(|block| matches!(block["type"].as_str(), Some("thinking" | "redacted_thinking")));
  if starts_with_thinking {
    Ok(())
  } else {
    Err(ReplayError::TargetCannotReplay {
      reason: "the last tool-using assistant turn has no thinking block this target signed".to_string(),
    })
  }
}

/// `message` without private continuation state: reasoning signatures,
/// ciphertext and item ids, redacted blocks, their origin and tool thoughts.
/// Tool call ids stay, results need them.
pub(crate) fn public_message(message: &CoreMessage) -> CoreMessage {
  CoreMessage {
    role: message.role.clone(),
    content: message
      .content
      .iter()
      .filter_map(|content| match content {
        CoreContent::Reasoning { redacted: true, .. } => None,
        CoreContent::Reasoning { text, .. } if text.is_empty() => None,
        CoreContent::Reasoning { text, .. } => Some(CoreContent::Reasoning {
          text: text.clone(),
          signature: None,
          id: None,
          redacted: false,
          origin: None,
        }),
        CoreContent::ToolCall {
          call_id,
          name,
          arguments,
          ..
        } => Some(CoreContent::ToolCall {
          call_id: call_id.clone(),
          name: name.clone(),
          arguments: arguments.clone(),
          thought: None,
        }),
        other => Some(other.clone()),
      })
      .collect(),
  }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PairError {
  #[error("a step must hold an assistant message")]
  NotAssistant,
  #[error("a tool call of this step has an empty id")]
  EmptyCallId,
  #[error("tool call `{call_id}` appears twice in one step")]
  DuplicateCall { call_id: String },
  #[error("tool result `{call_id}` appears twice")]
  DuplicateResult { call_id: String },
  #[error("tool call `{call_id}` has no result")]
  MissingResult { call_id: String },
  #[error("tool result `{call_id}` matches no call of this step")]
  UnknownResult { call_id: String },
}

/// The call ids of one step, each non-empty and used once.
pub(crate) fn check_calls(calls: &[AccumulatedToolCall]) -> Result<HashSet<&str>, PairError> {
  let mut call_ids = HashSet::new();
  for call in calls {
    if call.id.is_empty() {
      return Err(PairError::EmptyCallId);
    }
    if !call_ids.insert(call.id.as_str()) {
      return Err(PairError::DuplicateCall {
        call_id: call.id.clone(),
      });
    }
  }
  Ok(call_ids)
}

/// Pairs one step's tool results with its calls, one to one by call id, and
/// returns the tool messages in the calls' order. Nothing is returned unless
/// the whole batch pairs.
pub fn pair_results(
  calls: &[AccumulatedToolCall],
  results: &[ToolResultMessage],
) -> Result<Vec<CoreMessage>, PairError> {
  let call_ids = check_calls(calls)?;
  let mut by_id = HashMap::new();
  for result in results {
    if !call_ids.contains(result.call_id.as_str()) {
      return Err(PairError::UnknownResult {
        call_id: result.call_id.clone(),
      });
    }
    if by_id.insert(result.call_id.as_str(), result).is_some() {
      return Err(PairError::DuplicateResult {
        call_id: result.call_id.clone(),
      });
    }
  }
  calls
    .iter()
    .map(|call| {
      let result = by_id.get(call.id.as_str()).ok_or_else(|| PairError::MissingResult {
        call_id: call.id.clone(),
      })?;
      Ok(CoreMessage {
        role: CoreRole::Tool,
        content: vec![CoreContent::ToolResult {
          call_id: result.call_id.clone(),
          output: result.output.clone(),
          is_error: result.is_error,
        }],
      })
    })
    .collect()
}

/// The tool calls of an assistant message, in order.
fn assistant_calls(assistant: &CoreMessage) -> Vec<AccumulatedToolCall> {
  assistant
    .content
    .iter()
    .filter_map(|content| match content {
      CoreContent::ToolCall {
        call_id,
        name,
        arguments,
        thought,
      } => Some(AccumulatedToolCall {
        id: call_id.clone(),
        name: name.clone(),
        args: arguments.clone(),
        raw_arguments_text: None,
        argument_parse_error: None,
        thought: thought.clone(),
      }),
      _ => None,
    })
    .collect()
}

#[cfg(test)]
mod tests {
  use llm_adapter::core::{CoreContent, CoreMessage, CoreRole};
  use serde_json::json;

  use super::{PairError, StepHistory, pair_results};
  use crate::{AccumulatedToolCall, RoundOutcome, ToolResultMessage};

  fn call(id: &str) -> AccumulatedToolCall {
    AccumulatedToolCall {
      id: id.to_string(),
      name: "read".to_string(),
      args: json!({}),
      raw_arguments_text: None,
      argument_parse_error: None,
      thought: None,
    }
  }

  fn result(id: &str) -> ToolResultMessage {
    ToolResultMessage {
      call_id: id.to_string(),
      output: json!({ "id": id }),
      is_error: None,
    }
  }

  fn result_ids(messages: &[CoreMessage]) -> Vec<String> {
    messages
      .iter()
      .flat_map(|message| &message.content)
      .filter_map(|content| match content {
        CoreContent::ToolResult { call_id, .. } => Some(call_id.clone()),
        _ => None,
      })
      .collect()
  }

  #[test]
  fn pair_results_is_atomic() {
    let calls = [call("z"), call("a")];

    // Results in reverse order come back in call order.
    let paired = pair_results(&calls, &[result("a"), result("z")]).unwrap();
    assert_eq!(result_ids(&paired), ["z", "a"]);
    assert!(paired.iter().all(|message| message.role == CoreRole::Tool));

    let cases = [
      (
        vec![call("z"), call("z")],
        vec![result("z")],
        PairError::DuplicateCall { call_id: "z".into() },
      ),
      (
        calls.to_vec(),
        vec![result("z"), result("z"), result("a")],
        PairError::DuplicateResult { call_id: "z".into() },
      ),
      (
        calls.to_vec(),
        vec![result("z")],
        PairError::MissingResult { call_id: "a".into() },
      ),
      (
        calls.to_vec(),
        vec![result("z"), result("a"), result("q")],
        PairError::UnknownResult { call_id: "q".into() },
      ),
      (vec![call("")], vec![result("")], PairError::EmptyCallId),
    ];
    for (calls, results, expected) in cases {
      assert_eq!(pair_results(&calls, &results), Err(expected.clone()), "{expected}");

      // A failed append leaves the history exactly as it was.
      let mut history = StepHistory::from_public([CoreMessage {
        role: CoreRole::User,
        content: vec![CoreContent::Text { text: "hi".into() }],
      }]);
      let before = history.clone();
      let outcome = RoundOutcome {
        calls,
        ..RoundOutcome::empty()
      };
      assert_eq!(history.append(outcome, &results), Err(expected));
      assert_eq!(history, before);
    }

    // Different steps may reuse a call id.
    let mut history = StepHistory::default();
    for _ in 0..2 {
      let outcome = RoundOutcome {
        calls: vec![call("call_1")],
        ..RoundOutcome::empty()
      };
      history.append(outcome, &[result("call_1")]).unwrap();
    }
    assert_eq!(result_ids(&history.for_target(None)), ["call_1", "call_1"]);
  }

  #[test]
  fn prepare_step_requires_the_request_to_match_its_target() {
    use llm_adapter::{backend::ChatProtocol, core::CoreRequest};

    use super::{ReplayError, ReplayKey, Step, prepare_step};

    let key = |provider: &str, model: &str| ReplayKey {
      provider: provider.to_string(),
      protocol: ChatProtocol::OpenaiChatCompletions,
      model: model.to_string(),
    };
    let base = |model: &str| CoreRequest {
      model: model.to_string(),
      messages: Vec::new(),
      stream: true,
      max_tokens: None,
      temperature: None,
      tools: Vec::new(),
      tool_choice: None,
      include: None,
      reasoning: None,
      response_schema: None,
      prompt_cache: None,
      parallel_tool_calls: None,
    };
    let mut history = StepHistory::default();
    history.push_step(Step {
      source: Some(key("acme", "m1")),
      assistant: CoreMessage {
        role: CoreRole::Assistant,
        content: vec![CoreContent::ToolCall {
          call_id: "call_1".to_string(),
          name: "read".to_string(),
          arguments: json!({}),
          thought: Some("PRIVATE_THOUGHT".to_string()),
        }],
      },
      results: vec![],
    });
    let marked = |request: &CoreRequest| {
      serde_json::to_string(&request.messages)
        .unwrap()
        .contains("PRIVATE_THOUGHT")
    };

    // An old key reused for another model is refused before anything is sent.
    assert!(matches!(
      prepare_step(&base("m2"), &history, Some(&key("acme", "m1"))),
      Err(ReplayError::TargetMismatch { .. })
    ));
    // An empty identity is never a known source, not even of an empty one.
    let mut anonymous = StepHistory::default();
    anonymous.push_step(Step {
      source: Some(key("", "m1")),
      assistant: CoreMessage {
        role: CoreRole::Assistant,
        content: Vec::new(),
      },
      results: vec![],
    });
    assert!(matches!(
      prepare_step(&base("m1"), &anonymous, Some(&key("", "m1"))),
      Err(ReplayError::TargetMismatch { .. })
    ));
    assert!(marked(
      &prepare_step(&base("m1"), &history, Some(&key("acme", "m1"))).unwrap()
    ));
    assert!(!marked(&prepare_step(&base("m1"), &history, None).unwrap()));
  }

  fn request(model: &str, messages: Vec<CoreMessage>) -> llm_adapter::core::CoreRequest {
    llm_adapter::core::CoreRequest {
      model: model.to_string(),
      messages,
      stream: true,
      max_tokens: Some(4096),
      temperature: None,
      tools: Vec::new(),
      tool_choice: None,
      include: None,
      reasoning: None,
      response_schema: None,
      prompt_cache: None,
      parallel_tool_calls: None,
    }
  }

  fn anthropic_step(provider: &str, content: Vec<CoreContent>, results: Vec<CoreMessage>) -> super::Step {
    super::Step {
      source: Some(super::ReplayKey {
        provider: provider.to_string(),
        protocol: llm_adapter::backend::ChatProtocol::AnthropicMessages,
        model: "claude-sonnet-4-5".to_string(),
      }),
      assistant: CoreMessage {
        role: CoreRole::Assistant,
        content,
      },
      results,
    }
  }

  fn tool_message(call_id: &str) -> CoreMessage {
    CoreMessage {
      role: CoreRole::Tool,
      content: vec![CoreContent::ToolResult {
        call_id: call_id.to_string(),
        output: json!({}),
        is_error: None,
      }],
    }
  }

  fn user(text: &str) -> CoreMessage {
    CoreMessage {
      role: CoreRole::User,
      content: vec![CoreContent::Text { text: text.into() }],
    }
  }

  #[test]
  fn replays_drop_emptied_messages_and_stale_breakpoints() {
    use llm_adapter::core::{CorePromptCache, ReasoningOrigin};

    let redacted = CoreContent::Reasoning {
      text: String::new(),
      signature: Some("opaque".into()),
      id: None,
      redacted: true,
      origin: Some(ReasoningOrigin::Anthropic),
    };
    // A visible message that only held private state is not replayed empty.
    let history = StepHistory::from_public([
      user("hi"),
      CoreMessage {
        role: CoreRole::Assistant,
        content: vec![redacted.clone()],
      },
    ]);
    assert_eq!(history.for_target(None), vec![user("hi")]);

    let mut history = StepHistory::from_public([user("hi")]);
    history.push_step(anthropic_step("acme", vec![redacted], Vec::new()));
    assert_eq!(history.for_target(None), vec![user("hi")]);

    // Breakpoints set for other messages are dropped, the key stays.
    let mut base = request("claude-sonnet-4-5", vec![user("old")]);
    base.prompt_cache = Some(CorePromptCache {
      key: Some("k".into()),
      breakpoints: vec![0],
    });
    let prepared = super::prepare_step(&base, &history, None).unwrap();
    assert_eq!(
      prepared.prompt_cache,
      Some(CorePromptCache {
        key: Some("k".into()),
        breakpoints: Vec::new()
      })
    );
  }

  #[test]
  fn anthropic_thinking_check_only_guards_a_continuing_tool_turn() {
    use llm_adapter::backend::ChatProtocol;

    let call = CoreContent::ToolCall {
      call_id: "call_1".into(),
      name: "read".into(),
      arguments: json!({}),
      thought: None,
    };
    let mut thinking = request("claude-sonnet-4-5", Vec::new());
    thinking.reasoning = Some(json!({ "budget_tokens": 2048 }));
    let other = super::ReplayKey {
      provider: "other".into(),
      protocol: ChatProtocol::AnthropicMessages,
      model: "claude-sonnet-4-5".into(),
    };

    // A finished tool turn, an answer and a new question: nothing continues.
    let mut finished = StepHistory::from_public([user("read it")]);
    finished.push_step(anthropic_step("acme", vec![call.clone()], vec![tool_message("call_1")]));
    finished.push_step(anthropic_step(
      "acme",
      vec![CoreContent::Text { text: "done".into() }],
      Vec::new(),
    ));
    finished.extend_public([user("and now?")]);
    assert!(super::prepare_step(&thinking, &finished, Some(&other)).is_ok());

    // Continuing a tool turn whose thinking can not be replayed is refused,
    // also when only the protocol is known.
    let mut live = StepHistory::from_public([user("read it")]);
    live.push_step(anthropic_step("acme", vec![call], vec![tool_message("call_1")]));
    assert!(matches!(
      super::prepare_step(&thinking, &live, Some(&other)),
      Err(super::ReplayError::TargetCannotReplay { .. })
    ));
    assert!(matches!(
      super::prepare_projected(&thinking, &live, None, Some(ChatProtocol::AnthropicMessages)),
      Err(super::ReplayError::TargetCannotReplay { .. })
    ));
  }

  #[test]
  fn trusted_inputs_must_be_complete_assistant_steps() {
    // A step from someone else's role is refused.
    let mut history = StepHistory::default();
    let key = super::ReplayKey {
      provider: "acme".into(),
      protocol: llm_adapter::backend::ChatProtocol::AnthropicMessages,
      model: "claude-sonnet-4-5".into(),
    };
    assert_eq!(
      history.append_trusted_step(key, user("not an assistant"), &[]),
      Err(PairError::NotAssistant)
    );
    assert!(history.is_empty());

    // A record cut before its answer is refused.
    let mut steps = vec![anthropic_step(
      "acme",
      vec![CoreContent::ToolCall {
        call_id: "call_1".into(),
        name: "read".into(),
        arguments: json!({}),
        thought: None,
      }],
      vec![tool_message("call_1")],
    )];
    let cut = super::OpaqueTurn::new(steps.clone()).unwrap();
    assert!(matches!(
      history.restore_trusted_turn(cut.as_bytes()),
      Err(super::ReplayError::InvalidRecord { .. })
    ));
    steps.push(anthropic_step(
      "acme",
      vec![CoreContent::Text { text: "done".into() }],
      Vec::new(),
    ));
    let whole = super::OpaqueTurn::new(steps).unwrap();
    history.restore_trusted_turn(whole.as_bytes()).unwrap();
    assert_eq!(history.len(), 2);
  }
}
