# Generative Adversarial Nets

**Ian Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David
Warde-Farley, Sherjil Ozair, Aaron Courville, and Yoshua Bengio** — NeurIPS
2014 · [arXiv:1406.2661](https://arxiv.org/abs/1406.2661).

> **In one sentence:** train a generator to make realistic samples and a
> discriminator to distinguish them from real data; their competition
> implicitly teaches the generator the data distribution.

## Contents

1. [The modeling problem](#1-the-modeling-problem)
2. [The two networks](#2-the-two-networks)
3. [The minimax objective](#3-the-minimax-objective)
4. [Derive the optimal discriminator](#4-derive-the-optimal-discriminator)
5. [What objective does the generator minimize?](#5-what-objective-does-the-generator-minimize)
6. [A tiny numerical example](#6-a-tiny-numerical-example)
7. [Training, results, and limitations](#7-training-results-and-limitations)
8. [Equation reference](#8-equation-reference)

## 1. The modeling problem

Likelihood-based generative models often require evaluating or approximating
a probability density. Goodfellow et al. propose a different route: define a
game in which one network generates samples and another learns to detect
them. The generator receives no direct label saying what a realistic sample
should look like; its signal comes through the discriminator.

## 2. The two networks

- The **generator** maps noise $z\sim p_z(z)$ to a sample:
  $x_g=G(z;\theta_g)$.
- The **discriminator** maps a sample to a scalar
  $D(x;\theta_d)\in(0,1)$, interpreted as the probability that $x$ is real.

The discriminator learns from real examples labeled 1 and generated examples
labeled 0. The generator tries to make $D(G(z))$ large.

## 3. The minimax objective

The original value function is

```math
\min_G\max_D V(D,G)
= \mathbb E_{x\sim p_{\mathrm{data}}}\log D(x)
+ \mathbb E_{z\sim p_z}\log(1-D(G(z))).
```

For fixed $G$, the discriminator maximizes the two log-likelihood terms. For
fixed $D$, the generator changes its samples to make the second term less
favorable to the discriminator.

## 4. Derive the optimal discriminator

At any data point $x$, the expected contribution to $V$ is

```math
f(D)=p_{\mathrm{data}}(x)\log D
+p_g(x)\log(1-D).
```

Differentiate with respect to the scalar $D$:

```math
\begin{aligned}
\frac{df}{dD}
&=\frac{p_{\mathrm{data}}(x)}{D}
-\frac{p_g(x)}{1-D}.
\end{aligned}
```

Set this derivative to zero and solve:

```math
\begin{aligned}
\frac{p_{\mathrm{data}}(x)}{D}
&=\frac{p_g(x)}{1-D},\\
p_{\mathrm{data}}(x)(1-D)
&=p_g(x)D,\\
D^*(x)
&=\frac{p_{\mathrm{data}}(x)}
{p_{\mathrm{data}}(x)+p_g(x)}.
\end{aligned}
```

When the two distributions match, $D^*(x)=1/2$ everywhere: the best
discriminator cannot distinguish real and generated samples.

Substituting $D^*$ into the value function relates the generator's idealized
criterion to Jensen–Shannon divergence. Let
$m=(p_{\mathrm{data}}+p_g)/2$:

```math
\begin{aligned}
C(G)
&=\int p_{\mathrm{data}}\log\frac{p_{\mathrm{data}}}
{p_{\mathrm{data}}+p_g}\,dx\\
&\quad+\int p_g\log\frac{p_g}
{p_{\mathrm{data}}+p_g}\,dx\\
&=\mathrm{KL}(p_{\mathrm{data}}\|m)
+\mathrm{KL}(p_g\|m)-\log 4\\
&=2\,\mathrm{JS}(p_{\mathrm{data}}\|p_g)-\log 4.
\end{aligned}
```

Since Jensen–Shannon divergence is nonnegative, the global minimum is
$-\log 4$ when $p_g=p_{\mathrm{data}}$. This result assumes an optimal
discriminator and enough capacity; actual neural-network training is not
guaranteed to reach it.

## 5. What objective does the generator minimize?

The minimax form makes $G$ minimize
$\mathbb E_z\log(1-D(G(z)))$. When $D$ is strong early in training, this can
produce a weak gradient for $G$. The paper therefore also discusses the
non-saturating alternative:

```math
\max_G\mathbb E_z\log D(G(z)).
```

It has the same desired endpoint but can provide a stronger learning signal.
This practical change does not alter the ideal target distribution.

## 6. A tiny numerical example

Consider a discrete data space with outcomes A and B. Let
$p_{\mathrm{data}}(A)=0.75$ and $p_g(A)=0.25$. The optimal discriminator
score for A is

```math
D^*(A)=\frac{0.75}{0.75+0.25}=0.75.
```

For B, let $p_{\mathrm{data}}(B)=0.25$ and $p_g(B)=0.75$:

```math
D^*(B)=\frac{0.25}{0.25+0.75}=0.25.
```

The discriminator scores each outcome according to its relative real and
generated mass. If the generator changes its distribution, these optimal
scores change too; this is why the two networks have moving objectives.

## 7. Training, results, and limitations

The paper alternates discriminator updates with generator updates. It
establishes the theoretical optimum for idealized functions and demonstrates
the approach with multilayer perceptrons on generated data and image
benchmarks.

The adversarial game avoids explicit density evaluation, but introduces
optimization challenges:

- The discriminator and generator can become unbalanced.
- Training can oscillate or fail to converge in practical settings.
- The generator may cover only some modes of the data distribution.
- A discriminator score is not a calibrated probability of sample quality.

GANs later became a broad family of image synthesis and translation models.
The original paper's theory describes the ideal game, not a guarantee of
stable training for every architecture or dataset.

## 8. Equation reference

```math
\begin{aligned}
V(D,G)
&=\mathbb E_{p_{\mathrm{data}}}\log D(x)
+\mathbb E_{p_z}\log(1-D(G(z))),\\
D^*(x)
&=\frac{p_{\mathrm{data}}(x)}
{p_{\mathrm{data}}(x)+p_g(x)},\\
C(G)
&=2\,\mathrm{JS}(p_{\mathrm{data}}\|p_g)-\log 4.
\end{aligned}
```

## Reading

- Goodfellow et al., [*Generative Adversarial Nets*](https://arxiv.org/abs/1406.2661) (2014).
- For conditional and image-to-image variants, see the repository's
  [GAN families notes](../../gan-families/).
