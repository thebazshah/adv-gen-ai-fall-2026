# The GAN objective and its training dynamics

## 1. Two players, two goals

A generator $G_\theta$ maps latent noise $z\sim p(z)$ to a synthetic sample
$G_\theta(z)$. A discriminator $D_\psi(x)$ estimates whether an input came
from the real data distribution $p_{\mathrm{data}}$ rather than the generator.
The original minimax game is

```math
\min_G\max_D
\left[
\mathbb E_{x\sim p_{\mathrm{data}}}\log D(x)
+\mathbb E_{z\sim p(z)}\log(1-D(G(z)))
\right].
```

The discriminator maximizes correct real/fake log-likelihood. The generator
tries to make generated samples appear real. The two objectives are coupled,
so optimizing one changes the target faced by the other.

## 2. Optimal discriminator for a fixed generator

At a particular sample $x$, the terms involving $D(x)$ are

```math
p_{\mathrm{data}}(x)\log D(x)
+p_g(x)\log(1-D(x)).
```

Differentiate with respect to $D(x)$ and set to zero:

```math
\begin{aligned}
\frac{p_{\mathrm{data}}(x)}{D(x)}
-\frac{p_g(x)}{1-D(x)} &= 0,\\
p_{\mathrm{data}}(x)(1-D(x)) &= p_g(x)D(x),\\
D^*(x) &= \frac{p_{\mathrm{data}}(x)}
{p_{\mathrm{data}}(x)+p_g(x)}.
\end{aligned}
```

If real and generated densities match, $D^*(x)=1/2$. This is an idealized
population result; finite networks and alternating optimization need not reach
it.

## 3. A tiny discriminator calculation

Suppose one outcome A has real probability $0.75$ and generated probability
$0.25$. Then

```math
D^*(A)=\frac{0.75}{0.75+0.25}=0.75.
```

For outcome B, let the probabilities be $0.25$ real and $0.75$ generated:

```math
D^*(B)=\frac{0.25}{0.25+0.75}=0.25.
```

The discriminator prefers A as real and B as fake. If the generator shifts
mass toward A, the discriminator's optimal score changes; the generator's
learning signal is therefore non-stationary.

## 4. The non-saturating generator loss

The original generator minimizes $\log(1-D(G(z)))$. If the discriminator is
confidently correct, this expression can provide a weak gradient early in
training. A common alternative maximizes $\log D(G(z))$, equivalently
minimizing

```math
\mathcal L_G = -\mathbb E_z \log D(G(z)).
```

This has the same desired endpoint—generated examples score as real—but
usually gives a stronger early learning signal. It is a practical objective,
not the literal generator half of the original minimax game.

## 5. Training cautions

GAN objectives do not directly provide a normalized likelihood for samples.
Training can oscillate, collapse to a narrow set of outputs, or fail to
balance the two networks. Architecture, data, update ratio, regularization,
and monitoring all matter. A low discriminator loss alone is not proof of
good generation.

## Reading list

- Goodfellow et al., [*Generative Adversarial Nets*](https://arxiv.org/abs/1406.2661) (2014).
- Arjovsky, Chintala & Bottou, [*Wasserstein GAN*](https://arxiv.org/abs/1701.07875) (2017).
