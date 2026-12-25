mod host;
mod r#loop;
mod plan;
mod round;
mod step;
mod tool_call;
mod types;

pub use host::{EventSink, ToolExecutor};
pub use r#loop::{LoopError, run_tool_loop};
pub use plan::{
  CompiledPlan, CompiledPlanError, CompiledRoute, RuntimeRouteEvent, RuntimeUsage, dispatch_compiled_plan,
  dispatch_compiled_round, dispatch_compiled_stream,
};
pub use round::{PreparedCandidate, RoundOutcome, StepCollector, StepError, run_prepared_stream_round_with_fallback};
pub use step::{OpaqueTurn, PairError, ReplayError, ReplayKey, StepHistory, pair_results, prepare_step};
pub use types::{
  AccumulatedToolCall, ToolCallbackRequest, ToolCallbackResponse, ToolExecutionResult, ToolLoopEvent, ToolResultMessage,
};
