# Improving Language Understanding by Generative Pre-Training (GPT)

**Alec Radford, Karthik Narasimhan, Tim Salimans, and Ilya Sutskever**
(OpenAI), 2018 — [original paper (PDF)](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf).

> **In one sentence:** first train a causal Transformer to predict the next
> token in large unlabeled text, then adapt it to supervised language tasks
> with a small task-specific output and input arrangement.

## Contents

1. [The problem](#1-the-problem)
2. [Generative pre-training](#2-generative-pre-training)
3. [A tiny next-token example](#3-a-tiny-next-token-example)
4. [Supervised fine-tuning](#4-supervised-fine-tuning)
5. [Architecture and training](#5-architecture-and-training)
6. [Results and interpretation](#6-results-and-interpretation)
7. [Limitations and legacy](#7-limitations-and-legacy)
8. [Equation reference](#8-equation-reference)

## 1. The problem

Supervised language understanding systems typically need labeled data and
task-specific architectures. The paper asks whether a language model trained
on unlabeled text can first learn useful general representations, then adapt
to several supervised tasks with relatively little labeled data.

The paper's two stages are:

1. **Generative pre-training:** learn to continue text.
2. **Discriminative fine-tuning:** adapt the pretrained parameters to a
   labeled task.

This is GPT-1, the 2018 paper—not GPT-3 or later chat models.

## 2. Generative pre-training

The model reads a sequence from left to right. At each position it predicts
the next token from earlier tokens. The probability chain rule gives

```math
p(u_1,\ldots,u_n)
= \prod_{i=1}^{n} p(u_i\mid u_1,\ldots,u_{i-1}).
```

Taking logs converts the product into a sum. For training corpus tokens
$u_1,\ldots,u_n$, the objective is to maximize

```math
\mathcal L_{\mathrm{LM}}
= \sum_i \log p(u_i\mid u_{<i}).
```

The causal mask is essential: position $i$ cannot see later tokens. Without
it, the model could read the answer it is meant to predict.

## 3. A tiny next-token example

Suppose the vocabulary is {“red”, “blue”, EOS}. At the first position, the
model predicts
$p(\text{red})=0.6$. After “red”, it predicts
$p(\text{blue}\mid\text{red})=0.75$.

The two-token sequence “red blue” therefore has probability

```math
\begin{aligned}
p(\text{red},\text{blue})
&=p(\text{red})p(\text{blue}\mid\text{red})\\
&=(0.6)(0.75)=0.45.
\end{aligned}
```

Its negative log-likelihood is $-\log(0.45)\approx0.7985$ nats. The example
shows sequence factorization; GPT uses a neural Transformer to produce each
conditional distribution.

## 4. Supervised fine-tuning

For a labeled example with input tokens $x_1,\ldots,x_m$ and target $y$, the
model predicts the target using the final hidden state:

```math
h_m^{(L)} = \operatorname{Transformer}(x_1,\ldots,x_m)_m,
\qquad
p(y\mid x)=\operatorname{softmax}(W_yh_m^{(L)}).
```

The supervised objective maximizes the target log-probability:

```math
\mathcal L_{\mathrm{sup}}
= \sum_{(x,y)}\log p(y\mid x).
```

For multi-token outputs, such as an answer span or generated continuation,
the model scores each target token autoregressively and sums those
log-probabilities.

Task-specific input transformations let one model handle different tasks:

- **Classification:** provide the text and predict a class.
- **Entailment:** join premise and hypothesis with delimiters, then predict
  entailment, contradiction, or neutrality.
- **Similarity:** present both sentences in both orders and combine scores.
- **Question answering:** concatenate the question and context, then predict
  answer tokens.

The Transformer body is shared; task structure is expressed through the
sequence and output objective rather than a wholly separate encoder.

## 5. Architecture and training

GPT uses a **decoder-only Transformer** with masked self-attention. The paper
reports a 12-layer model with 768-dimensional states, 12 attention heads,
3072-dimensional feed-forward layers, and about 117 million parameters.
Pre-training uses BooksCorpus, selected for long contiguous text passages.

The paper also combines supervised and unsupervised objectives during
fine-tuning:

```math
\mathcal L_{\mathrm{combined}}
= \mathcal L_{\mathrm{sup}}
+ \lambda\,\mathcal L_{\mathrm{LM}}.
```

The language-model term acts as an auxiliary objective and can regularize
fine-tuning. The coefficient $\lambda$ controls its contribution.

## 6. Results and interpretation

The paper reports that generative pre-training followed by fine-tuning
improved results on 9 of 12 evaluated language-understanding tasks, including
natural-language inference, question answering, semantic similarity, and
classification. It also examines zero-shot behavior before supervised
fine-tuning.

The important contribution is the **transfer recipe**: a single generative
pre-training objective can supply features useful to a range of tasks. It is
an early GPT, not the few-shot, 175-billion-parameter GPT-3 system described
in the later 2020 paper.

## 7. Limitations and legacy

- The model is left-to-right: it cannot use future context when representing
  a token.
- The 2018 evaluation is task-specific supervised fine-tuning, not modern
  instruction following or preference alignment.
- Results reflect the paper's datasets, compute, and comparison baselines;
  they do not establish universal superiority.
- A high next-token likelihood does not guarantee factual, fair, or useful
  completions.

GPT helped establish decoder-only generative pre-training as a practical
language-modeling and transfer-learning approach. Later GPT systems changed
scale, data, and adaptation methods.

## 8. Equation reference

```math
\begin{aligned}
p(u_1,\ldots,u_n)
&= \prod_i p(u_i\mid u_{<i}),\\
\mathcal L_{\mathrm{LM}}
&= \sum_i \log p(u_i\mid u_{<i}),\\
\mathcal L_{\mathrm{sup}}
&= \sum_{(x,y)}\log p(y\mid x),\\
\mathcal L_{\mathrm{combined}}
&= \mathcal L_{\mathrm{sup}}+\lambda\mathcal L_{\mathrm{LM}}.
\end{aligned}
```

## Reading

- Radford et al., [*Improving Language Understanding by Generative
  Pre-Training*](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) (2018).
- Brown et al., [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165) (2020), for the later GPT-3 system.
