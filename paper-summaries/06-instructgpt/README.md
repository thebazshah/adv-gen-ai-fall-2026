# Training language models to follow instructions with human feedback

**Long Ouyang et al.** — NeurIPS 2022 ·
[arXiv:2203.02155](https://arxiv.org/abs/2203.02155).

> **In one sentence:** fine-tune a pretrained language model on human-written
> demonstrations, train a reward model from human rankings, then optimize the
> language model against that reward while constraining it to stay near its
> supervised starting point.

## Contents

1. [The alignment problem](#1-the-alignment-problem)
2. [The three-stage method](#2-the-three-stage-method)
3. [Stage 1: supervised demonstrations](#3-stage-1-supervised-demonstrations)
4. [Stage 2: learn a reward model](#4-stage-2-learn-a-reward-model)
5. [Stage 3: optimize with PPO and a KL penalty](#5-stage-3-optimize-with-ppo-and-a-kl-penalty)
6. [A tiny preference example](#6-a-tiny-preference-example)
7. [Results and limitations](#7-results-and-limitations)
8. [Equation reference](#8-equation-reference)

## 1. The alignment problem

Next-token training rewards matching text in a dataset. It does not directly
reward following a user's instruction, being useful, or avoiding harmful
responses. The paper studies whether human feedback can make a pretrained
language model's behavior better match what people prefer.

The target is not a new base architecture. InstructGPT starts from GPT-3
models and changes their fine-tuning procedure.

## 2. The three-stage method

```mermaid
flowchart TB
    P["Prompts"] --> S["1. SFT on human demonstrations"]
    S --> R["2. Reward model from ranked outputs"]
    S --> O["3. PPO optimization with KL control"]
    R --> O
    O --> I["Instruction-following model"]
```

The stages have distinct roles:

1. **SFT:** show the model examples of desired responses.
2. **Reward modeling:** learn which of several sampled responses labelers
   prefer.
3. **Reinforcement learning:** update the model to produce responses that
   score well, while regularizing its behavior toward the SFT model.

The paper also studies a PPO-ptx variant that mixes in pretraining updates to
reduce regressions on general language-model capabilities.

## 3. Stage 1: supervised demonstrations

Labelers write a target response $y$ for a prompt $x$. The supervised
fine-tuning objective maximizes the response token likelihood:

```math
\mathcal L_{\mathrm{SFT}}
= -\sum_{t=1}^{T}
\log\pi_{\mathrm{SFT}}(y_t\mid x,y_{<t}).
```

Here $\pi_{\mathrm{SFT}}$ is the policy after supervised fine-tuning. This
stage teaches a response style from demonstrations, but demonstrations alone
do not fully specify how to rank all possible outputs.

## 4. Stage 2: learn a reward model

For each prompt, sample candidate responses and collect pairwise human
preferences. A reward model assigns a scalar $r_\phi(x,y)$ to a prompt-response
pair. If labelers prefer $y_w$ over $y_l$, a common Bradley–Terry model gives

```math
p(y_w\succ y_l\mid x)
=\sigma\!\left(r_\phi(x,y_w)-r_\phi(x,y_l)\right).
```

The negative log-likelihood for that comparison is

```math
\mathcal L_{\mathrm{RM}}
=-\log\sigma\!\left(r_\phi(x,y_w)-r_\phi(x,y_l)\right).
```

The model is rewarded for assigning the preferred answer a larger score.
Pairwise rankings are useful because people can often compare two outputs
more consistently than assign an absolute quality score.

## 5. Stage 3: optimize with PPO and a KL penalty

The policy generates a response and receives its learned reward. A simplified
regularized objective is

```math
\max_\pi
\mathbb E_{y\sim\pi(\cdot\mid x)}[r_\phi(x,y)]
-\beta\,\mathrm{KL}\!\left(
  \pi(\cdot\mid x)\,\|\,\pi_{\mathrm{SFT}}(\cdot\mid x)
\right).
```

The first term favors responses with higher reward. The KL penalty discourages
the policy from moving too far from the supervised model; $\beta$ controls
that trade-off. The paper uses Proximal Policy Optimization (PPO) to optimize
the policy, with implementation-specific details beyond this simplified
objective.

For a sampled response, the token-level log-ratio contribution has the form

```math
\log\frac{\pi(y_t\mid x,y_{<t})}
{\pi_{\mathrm{SFT}}(y_t\mid x,y_{<t})}.
```

This makes deviation from the reference policy measurable during learning.

## 6. A tiny preference example

Suppose a reward model gives response A score 1.2 and response B score 0.4.
The model predicts that A is preferred with probability

```math
\begin{aligned}
p(A\succ B)
&=\sigma(1.2-0.4)\\
&=\sigma(0.8)\\
&=\frac{1}{1+e^{-0.8}}\approx0.6900.
\end{aligned}
```

If the human ranking is A over B, the comparison loss is
$-\log(0.6900)\approx0.3711$. This only illustrates the pairwise reward
model; it is not a reproduction of InstructGPT training.

## 7. Results and limitations

The authors report that labelers preferred InstructGPT outputs to GPT-3
outputs on their prompt distribution. A reported comparison found the
1.3-billion-parameter PPO-ptx model preferred over the 175-billion-parameter
GPT-3 baseline, despite being much smaller. The paper also reports improved
instruction following and human-rated helpfulness, while examining truthfulness
and toxicity.

These are results under the paper's prompts, labelers, and evaluation
protocol—not proof that human-feedback training eliminates hallucination,
bias, harmful output, or reward hacking. A learned reward model is a proxy for
preference; it can be incomplete or exploited by optimization. Human
preferences also vary, and the training/evaluation distributions limit what
can be concluded.

## 8. Equation reference

```math
\begin{aligned}
\mathcal L_{\mathrm{SFT}}
&=-\sum_t\log\pi_{\mathrm{SFT}}(y_t\mid x,y_{<t}),\\
\mathcal L_{\mathrm{RM}}
&=-\log\sigma(r_\phi(x,y_w)-r_\phi(x,y_l)),\\
J(\pi)
&=\mathbb E_\pi[r_\phi(x,y)]
-\beta\,\mathrm{KL}(\pi\|\pi_{\mathrm{SFT}}).
\end{aligned}
```

## Reading

- Ouyang et al., [*Training Language Models to Follow Instructions with
  Human Feedback*](https://arxiv.org/abs/2203.02155) (2022).
- For the GPT-3 base model, see Brown et al.,
  [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165) (2020).
