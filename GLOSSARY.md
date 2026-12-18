# clemcore

A benchmark evaluates players across many game instances. Each play-through has its own history and outcome.

## Language

**Experiment**:
A named group of game instances that share settings such as difficulty.

**Game instance**:
A playable scenario within an experiment. Two experiments can use the same instance number for different scenarios.
_Avoid_: episode, sample

**Episode**:
One play-through of a game instance, from the initial state until play ends. Playing the same instance twice produces two episodes.
_Avoid_: instance, run

**Inference batch**:
A group of prompts processed together by a model. The prompts can come from different episodes at different turns.
_Avoid_: group of games

**Episode concurrency**:
The number of independent play-throughs that can make progress at the same time. Each episode has at most one unanswered turn.
_Avoid_: inference batch size
