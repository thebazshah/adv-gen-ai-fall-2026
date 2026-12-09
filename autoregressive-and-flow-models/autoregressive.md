# Autoregressive generation

## 1. Factor a joint distribution into predictions

The probability chain rule gives an exact decomposition:

```math
p(x_1,\ldots,x_n)
= \prod_{t=1}^{n} p(x_t\mid x_1,\ldots,x_{t-1}).
```

Take logarithms to see the training objective:

```math
\log p(x_1,\ldots,x_n)
= \sum_{t=1}^{n}\log p(x_t\mid x_{<t}).
```

Thus maximum likelihood trains a next-symbol predictor at every position.
Generation samples one symbol at a time and appends it to the context.

## 2. Hand-checkable sequence example

Let the vocabulary be {A, B, EOS}. Suppose the model assigns:

- $p(A)=0.6$, $p(B)=0.4$ at the first position;
- after A, $p(B\mid A)=0.75$ and $p(EOS\mid A)=0.25$.

Then the probability of sequence A, B, including its first decision, is
$p(A,B)=p(A)p(B\mid A)=(0.6)(0.75)=0.45$. Its negative log-likelihood is

```math
-\log(0.45)\approx 0.7985
```

in natural-log units. This is a two-decision toy model; real tokenizers use
large vocabularies and neural networks produce each conditional distribution.

## 3. Images as ordered symbols

An image can be flattened into pixels or discrete visual tokens and ordered
with a raster scan. A PixelCNN predicts each pixel conditioned only on earlier
pixels, enforcing a causal mask so future pixels cannot leak into the
prediction. The factorization is exact for the chosen ordering, but sampling
is sequential and can be slow.

Autoregressive image models include PixelCNN-style discrete prediction and
continuous-density approaches such as PixelSNAIL. Tokenized image models
instead predict compressed codebook indices. The representation changes the
sequence length and the modeling problem.

## 4. Strengths and limits

Likelihood is explicit and decomposes into interpretable conditional terms.
However, an exact likelihood does not automatically correlate with perceptual
quality, and sequential sampling can limit throughput. The scan order also
imposes an arbitrary direction on two-dimensional data.

## Reading list

- van den Oord et al., [*Conditional Image Generation with PixelCNN Decoders*](https://arxiv.org/abs/1606.05328) (2016).
- Chen et al., [*Generative Pretraining from Pixels*](https://arxiv.org/abs/2006.10739) (2020).
