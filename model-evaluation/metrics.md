# FID, BLEU, perplexity, and CLIPScore

No single scalar captures all dimensions of generative quality. Choose a
metric that matches the task, report its data and preprocessing, and pair it
with inspection or complementary measures.

## 1. FID: compare feature distributions

Fréchet Inception Distance (FID) fits Gaussians to real and generated image
features, then computes their Fréchet distance:

```math
\mathrm{FID}
= \|\mu_r-\mu_g\|_2^2
+ \operatorname{Tr}\!\left(
  \Sigma_r+\Sigma_g
  -2(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2})^{1/2}
\right).
```

The means compare feature centers; the covariance term compares spread and
correlation. In one dimension, covariance is variance, so for real
$\mathcal N(0,1)$ and generated $\mathcal N(1,4)$:

```math
\begin{aligned}
\mathrm{FID}
&= (0-1)^2 + 1 + 4 - 2\sqrt{1\cdot4}\\
&= 1+5-4=2.
\end{aligned}
```

This is the exact one-dimensional Gaussian calculation. Real FID depends on
the feature extractor, sample count, and preprocessing; it can be biased at
small sample sizes and may not reflect every perceptual defect.

## 2. BLEU: clipped n-gram precision with a length penalty

BLEU measures modified n-gram precision against one or more references and
applies a brevity penalty:

```math
\mathrm{BLEU}
= \mathrm{BP}\,
  \exp\!\left(\sum_{n=1}^{N}w_n\log p_n\right).
```

For candidate length $c$ and effective reference length $r$,
$\mathrm{BP}=1$ if $c>r$, otherwise $\mathrm{BP}=e^{1-r/c}$.
Modified precision clips candidate n-gram counts to the maximum reference
count.

Example: reference “a red cat”; candidate “a red dog.” Unigram matches are
“a” and “red,” so $p_1=2/3$. With equal lengths, $\mathrm{BP}=1$ and
BLEU-1 is $2/3\approx0.6667$. This does not evaluate meaning, and a different
wording with the same meaning can score poorly.

## 3. Perplexity: average next-token uncertainty

For target tokens $x_1,\ldots,x_N$, average negative log-likelihood is

```math
H = -\frac1N\sum_{t=1}^{N}\log p(x_t\mid x_{<t}),
\qquad
\mathrm{PPL}=e^H.
```

If two observed tokens have probabilities 0.5 and 0.25, then

```math
H=-\frac{\log(0.5)+\log(0.25)}{2}
\approx 1.0397,
\qquad
\mathrm{PPL}=e^H\approx2.8284.
```

Lower perplexity means better average prediction on that tokenized test set.
Comparisons require compatible tokenization and evaluation data; it is not a
direct measure of helpfulness or factual accuracy.

## 4. CLIPScore: image-text compatibility

The raw image-text cosine similarity is:

```math
\mathrm{sim}(I,T)
= \frac{f_I(I)^\top f_T(T)}
       {\|f_I(I)\|_2\,\|f_T(T)\|_2}.
```

For unit image embedding $[1,0]$ and two unit text embeddings
$[0.8,0.6]$ and $[0.6,0.8]$, the raw similarities are 0.8 and 0.6. The
reference-free CLIPScore formulation scales the nonnegative cosine by 2.5,
giving scores 2.0 and 1.5. The first caption is more aligned by this encoder's
representation. This is not a probability, and a high score does not
guarantee all details are correct.

## 5. Reporting checklist

State the exact metric implementation, model/checkpoint, preprocessing,
sample count, reference set, and uncertainty or repeated-run variation.
Pair automated metrics with human or task-specific checks when appropriate.
Metrics can be gamed and should not be treated as ground truth.

## Reading list

- Heusel et al., [*GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*](https://arxiv.org/abs/1706.08500) (2017).
- Papineni et al., [*BLEU: a Method for Automatic Evaluation of Machine Translation*](https://aclanthology.org/P02-1040/) (2002).
- Hessel et al., [*CLIPScore: A Reference-free Evaluation Metric for Image Captioning*](https://arxiv.org/abs/2104.08718) (2021).
