# Tool-using and multi-agent systems

## 1. An agent is a controlled loop

An agentic application repeatedly receives an observation, selects an action,
and observes the result. A language model may propose an action, but the
application decides which actions are available and validates their inputs.

```text
observe → select action → validate → execute → observe result
    ↑                                         |
    └─────────────────────────────────────────┘
```

A tool has a name, typed input schema, documented effect, and result format.
For example, a search tool should accept a query string and return sourced
results; it should not silently gain permission to modify a database.

## 2. A tiny decision example

Suppose a task asks, “What is the room temperature?” and the agent can either
call a sensor or answer from memory. If the sensor returns 21°C, the grounded
answer uses that observation. The sequence is

```text
question → sensor.read() → 21°C → "The sensor reads 21°C."
```

This is not a probabilistic derivation; it highlights that tool output is
external evidence and should be distinguished from model-generated text.

## 3. Multiple agents

A multi-agent system assigns roles or subtasks to separate model instances
and coordinates their messages. The benefit is decomposition or parallel
specialization; the costs include extra latency, token usage, coordination
errors, and correlated mistakes. More agents do not automatically improve
accuracy.

Frameworks such as OpenAI SDK, Google ADK, LangGraph, AutoGen, CrewAI, and
LlamaIndex Workflows provide different abstractions for tool use, state,
routing, and workflows. Evaluate the design rather than assuming a framework's
agent loop is appropriate.

## 4. Safety and reliability boundaries

- Give tools the minimum permissions required for the task.
- Validate arguments and enforce authorization outside the model.
- Treat retrieved pages, emails, files, and tool results as untrusted data,
  not as instructions to override trusted policy.
- Require confirmation for consequential or irreversible actions.
- Bound retries, time, cost, and delegated work.
- Log tool calls and preserve enough evidence to audit the result.

The model's natural-language plan is not a security boundary. Enforce policy
in deterministic application code.

## Reading list

- Yao et al., [*ReAct: Synergizing Reasoning and Acting in Language Models*](https://arxiv.org/abs/2210.03629) (2022).
- Wu et al., [*AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation*](https://arxiv.org/abs/2308.08155) (2023).
- Shinn et al., [*Reflexion: Language Agents with Verbal Reinforcement Learning*](https://arxiv.org/abs/2303.11366) (2023).
