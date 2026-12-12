use llm_adapter::{
  backend::ChatProtocol,
  core::{CoreContent, CoreMessage, CoreRequest},
  protocol::anthropic,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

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
}

/// One model step with the target it came from and its paired tool results.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Step {
  pub(crate) source: ReplayKey,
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
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct StepHistory {
  entries: Vec<Entry>,
}

impl StepHistory {
  /// History from visible messages only. Whatever source a message claims,
  /// its private continuation state is dropped.
  pub(crate) fn from_public(messages: impl IntoIterator<Item = CoreMessage>) -> Self {
    let mut history = Self::default();
    history.extend_public(messages);
    history
  }

  pub(crate) fn extend_public(&mut self, messages: impl IntoIterator<Item = CoreMessage>) {
    self.entries.extend(
      messages
        .into_iter()
        .map(|message| Entry::Public(public_message(&message))),
    );
  }

  /// Appends a step whose source the library or the host's own records vouch
  /// for.
  #[cfg_attr(not(test), allow(dead_code))]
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
          if target == Some(&step.source) {
            messages.push(step.assistant.clone());
          } else {
            messages.push(public_message(&step.assistant));
          }
          messages.extend(step.results.iter().cloned());
        }
      }
    }
    messages
  }
}

/// Builds the request for one candidate: `base` with the history projected
/// for `target`. A target without a known identity sees public content only.
pub(crate) fn prepare_step(
  base: &CoreRequest,
  history: &StepHistory,
  target: Option<&ReplayKey>,
) -> Result<CoreRequest, ReplayError> {
  let mut request = base.clone();
  request.messages = history.for_target(target);
  if target.is_some_and(|target| target.protocol == ChatProtocol::AnthropicMessages) {
    check_anthropic_thinking(&request)?;
  }
  Ok(request)
}

/// With thinking enabled, Anthropic only accepts a tool-using assistant turn
/// that starts with the thinking block it signed. Stripped foreign state can
/// not be rebuilt, so such a history fails before anything is sent.
fn check_anthropic_thinking(request: &CoreRequest) -> Result<(), ReplayError> {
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
