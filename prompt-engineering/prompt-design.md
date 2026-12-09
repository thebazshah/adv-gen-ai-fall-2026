# Prompt design and in-context learning

## 1. A prompt conditions a distribution

A language model predicts a continuation conditioned on the prompt:

```math
p_\theta(y\mid x),
```

where $x$ includes instructions, examples, and context, and $y$ is the
generated output. Prompting changes the condition; ordinary prompting does
not update the model parameters $\theta$.

## 2. A practical prompt structure

For a bounded task, make the requested operation, input, constraints, and
output format explicit. For example:

```text
Task: classify the review as positive or negative.
Review: "The camera is light, but the battery lasts one hour."
Return: one label and one short reason.
```

This prompt is clearer than “What do you think?” because it names the task and
constrains the response. It still cannot guarantee a correct label; the
negative battery evidence may outweigh the positive weight evidence.

## 3. Zero-shot and few-shot prompting

- **Zero-shot:** provide an instruction without demonstrations.
- **Few-shot:** include a few input-output examples in the context.
- **Reasoning prompts:** ask for intermediate analysis or a structured
  decomposition before a final answer.

Few-shot examples can establish a pattern, but example choice, order, and
format can affect results. A model can also produce a plausible-looking
explanation that does not faithfully describe its internal computation.

## 4. A disciplined iteration loop

1. Define the task and a measurable success criterion.
2. Try a short, explicit prompt on representative and edge-case inputs.
3. Inspect failures and change one prompt feature at a time.
4. Evaluate on held-out examples; do not tune only against the examples shown
   in the prompt.
5. Add output validation or a human check when the consequences warrant it.

## 5. Limitations

Prompting is not a substitute for missing knowledge, reliable retrieval,
fine-tuning, or application-level validation. Models may ignore constraints,
misread ambiguous instructions, or be manipulated by untrusted text included
in the context. Treat generated output as data to verify, not as authority.

## Reading list

- Brown et al., [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165) (2020).
- Wei et al., [*Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*](https://arxiv.org/abs/2201.11903) (2022).
- Kojima et al., [*Large Language Models are Zero-Shot Reasoners*](https://arxiv.org/abs/2205.11916) (2022).
