# verifiable-reward Specification

## Purpose
TBD - created by archiving change scaffold-curate-mcp-harness. Update Purpose after archive.
## Requirements
### Requirement: Outcome reward (verifiable)
The system SHALL compute a binary outcome reward in {0.0, 1.0} for a trajectory by running
the scenario's programmatic `check(env)` against the final environment state. This is the
RLVR signal and SHALL NOT depend on any LLM judge.

#### Scenario: Correct migration scores 1.0, incorrect scores 0.0
- **WHEN** a trajectory leaves the target state matching the scenario's gold outcome
- **THEN** the outcome reward is 1.0; and when it does not match, the outcome reward is 0.0

### Requirement: Format reward
The system SHALL compute a format reward in [0.0, 1.0] equal to the fraction of the
trajectory's tool calls whose arguments are well-formed and valid against the called tool's
argument schema. An empty trajectory SHALL score 0.0.

#### Scenario: All tool calls well-formed
- **WHEN** every tool call in a trajectory has schema-valid arguments
- **THEN** the format reward is 1.0

#### Scenario: Some tool calls malformed
- **WHEN** half of the tool calls have invalid/missing arguments
- **THEN** the format reward is 0.5

### Requirement: Tool-selection reward
The system SHALL compute a tool-selection reward in [0.0, 1.0] measuring how close the
observed sequence of tool names is to the scenario's gold sequence, using a normalized edit
distance (1.0 = identical ordering, decreasing with insertions/deletions/substitutions).

#### Scenario: Exact gold sequence
- **WHEN** the observed tool-name sequence equals the gold sequence
- **THEN** the tool-selection reward is 1.0

#### Scenario: Divergent sequence scores lower
- **WHEN** the observed sequence has extra or missing tool calls versus the gold sequence
- **THEN** the tool-selection reward is strictly less than 1.0 and at least 0.0

### Requirement: Length/step penalty
The system SHALL compute a non-negative length penalty that grows with the number of tool
calls beyond an allowed budget, and is 0.0 when the trajectory is within budget. This
discourages reward hacking via needless tool calls.

#### Scenario: Within budget incurs no penalty
- **WHEN** a trajectory uses no more tool calls than the budget
- **THEN** the length penalty is 0.0

#### Scenario: Over budget incurs a penalty
- **WHEN** a trajectory exceeds the budget by N tool calls
- **THEN** the length penalty is positive and increases with N

### Requirement: Composite reward shaped to the trainer API
The system SHALL combine the components as
`R = w_outcome*outcome + w_format*format + w_selection*selection - w_length*length` with
configurable weights, and SHALL expose the per-component values for logging. It SHALL also
provide an adapter matching TRL's reward-function signature
(`f(prompts, completions, **kwargs) -> list[float]`) so the same reward logic can later be
passed to `GRPOTrainer` unchanged.

#### Scenario: Composite combines components with weights
- **WHEN** the composite reward is computed for a trajectory
- **THEN** it equals the weighted sum/penalty of the components and the per-component
  breakdown is available

#### Scenario: TRL adapter returns one float per completion
- **WHEN** the TRL adapter is called with a batch of completions and their scenario context
- **THEN** it returns a list of floats, one reward per completion

