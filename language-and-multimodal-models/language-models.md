# DistilBERT, GPT-3, and BART

These models illustrate three distinct choices: compress an encoder, scale a
decoder-only model for in-context learning, or pre-train an encoder-decoder
with corrupted-text reconstruction.

## 1. DistilBERT: transfer behavior into a smaller encoder

DistilBERT trains a smaller student to imitate a larger BERT teacher. The
student can be supervised by the original masked-language objective, the
teacher's softened token probabilities, and (in the paper) a cosine loss on
hidden representations. A simplified combined objective is

```math
\mathcal L
= \alpha\,\mathcal L_{\mathrm{MLM}}
+ \beta\,T^2\,
  \mathrm{KL}\!\left(
    p_{\mathrm{teacher}}^{(T)}
    \,\|\,p_{\mathrm{student}}^{(T)}
  \right).
```

The temperature $T$ softens distributions; the $T^2$ factor compensates for
gradient scaling in the softened distillation term. The weights and exact
losses depend on the training recipe.

### Tiny distillation calculation

At $T=1$, let teacher probabilities be $[0.8808,0.1192]$ and student
probabilities be $[0.7311,0.2689]$. The teacher-to-student KL is

```math
\begin{aligned}
\mathrm{KL}(p\|q)
&=0.8808\log\frac{0.8808}{0.7311}
 +0.1192\log\frac{0.1192}{0.2689}\\
&\approx 0.0669.
\end{aligned}
```

The student is not identical to the teacher, but the KL gives a smooth signal
that carries more information than only the teacher's top class. This
two-class arithmetic is not a DistilBERT reproduction.

## 2. GPT-3: next-token prediction and in-context examples

GPT-3 is a decoder-only Transformer trained to predict the next token. At
inference, examples and instructions are placed in the context; the model
continues the sequence without updating its weights. This is called
in-context learning.

For tokens $x_1,\dots,x_n$, the objective factors as

```math
p(x_1,\ldots,x_n)
= \prod_{t=1}^{n}p(x_t\mid x_1,\ldots,x_{t-1}).
```

Few-shot prompts can demonstrate the desired input-output mapping, but they
do not guarantee correct reasoning, factuality, or robustness. The model's
output remains a sample from learned conditional patterns.

## 3. BART: denoise text with an encoder-decoder

BART corrupts text and trains an encoder-decoder to reconstruct the original.
The encoder reads the corrupted sequence bidirectionally; the decoder
generates the target autoregressively. Corruption strategies include token
masking, deletion, text infilling, sentence permutation, and document
rotation.

For source tokens $x$ and clean target tokens $y$, the reconstruction objective
is

```math
\mathcal L_{\mathrm{BART}}
= -\sum_t \log p_\theta(y_t\mid y_{<t},x_{\mathrm{corrupt}}).
```

Example: corrupt “the small red fox” by masking “small red” to get
“the [MASK] fox”; the target remains “the small red fox.” The model must infer
the missing span from both left and right context. The example illustrates
the objective, not every corruption used in BART.

## 4. Compare the modeling choices

- DistilBERT compresses a bidirectional encoder for lower-cost understanding.
- GPT-3 uses a causal decoder and can adapt behavior from prompt examples.
- BART uses a denoising encoder-decoder and is naturally suited to
  input-conditioned generation.

These are not interchangeable architectures. Compare their pre-training
objectives, inference costs, context limits, and downstream evaluations.

## Reading list

- Sanh et al., [*DistilBERT, a Distilled Version of BERT*](https://arxiv.org/abs/1910.01108) (2019).
- Brown et al., [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165) (2020).
- Lewis et al., [*BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension*](https://arxiv.org/abs/1910.13461) (2019).
- Devlin et al., [*BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*](https://arxiv.org/abs/1810.04805) (2019).
