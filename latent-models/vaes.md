# Variational autoencoders

## 1. The inference problem

A latent-variable generator draws $z$ from a simple prior and then generates
$x$:

```math
p_\theta(x,z) = p(z)\,p_\theta(x\mid z).
```

To learn from an observed $x$, maximum likelihood needs
$p_\theta(x)=\int p(z)p_\theta(x\mid z)\,dz$. This integral is usually too
expensive. A VAE learns an approximate posterior $q_\phi(z\mid x)$ and
optimizes a lower bound instead.

## 2. Derive the evidence lower bound

Start with Bayes' rule:

```math
\log p_\theta(x)
= \log \frac{p_\theta(x,z)}{p_\theta(z\mid x)}.
```

Take an expectation over $q_\phi(z\mid x)$; the left side does not depend on
$z$:

```math
\log p_\theta(x)
= \mathbb E_q\!\left[
  \log \frac{p_\theta(x,z)}{p_\theta(z\mid x)}
\right].
```

Multiply and divide inside the logarithm by $q_\phi(z\mid x)$, then split the
logarithm:

```math
\begin{aligned}
\log p_\theta(x)
&= \mathbb E_q\!\left[
  \log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}
\right]
 + \mathbb E_q\!\left[
  \log\frac{q_\phi(z\mid x)}{p_\theta(z\mid x)}
\right]\\
&= \mathcal L_{\mathrm{ELBO}}
 + \mathrm{KL}\!\left(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\right).
\end{aligned}
```

KL divergence is nonnegative, so the first term cannot exceed
$\log p_\theta(x)$. Since $p_\theta(x,z)=p(z)p_\theta(x\mid z)$, rearranging
the ELBO gives its familiar form:

```math
\mathcal L_{\mathrm{ELBO}}
= \mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]
 - \mathrm{KL}\!\left(q_\phi(z\mid x)\,\|\,p(z)\right).
```

The first term rewards reconstructions likely under the decoder. The second
keeps encoded distributions near the prior, making prior sampling meaningful.
Training minimizes the negative ELBO.

## 3. Reparameterization trick

For a Gaussian approximate posterior, the encoder predicts mean $\mu$ and
standard deviation $\sigma$. Direct sampling obscures the gradient through the
random draw. Rewrite the same sample as

```math
z = \mu + \sigma\epsilon,
\qquad
\epsilon\sim\mathcal N(0,1).
```

Now the random noise is separate from the learnable parameters, so ordinary
backpropagation can differentiate the deterministic expression.

## 4. Worked one-dimensional ELBO terms

Let the approximate posterior be
$q(z\mid x)=\mathcal N(1,1)$, with prior $p(z)=\mathcal N(0,1)$.
The KL between equal-variance univariate Gaussians is

```math
\mathrm{KL}(q\|p)
= \frac{(\mu_q-\mu_p)^2}{2\sigma_p^2}
= \frac{(1-0)^2}{2(1)^2}=0.5.
```

For a simple decoder, suppose $p(x\mid z)=\mathcal N(z,1)$ and the observed
value is $x=2$. A reparameterized draw using $\epsilon=0.5$ is

```math
z = 1 + 1(0.5)=1.5.
```

The log-likelihood, omitting the common Gaussian constant, is

```math
\log p(x\mid z)
= -\tfrac12(x-z)^2
= -\tfrac12(2-1.5)^2=-0.125.
```

This one sample contributes $-0.125-0.5=-0.625$ to the sampled ELBO
(up to the omitted normalizing constant). In training, the reconstruction
expectation is estimated with one or more samples; a single draw is noisy.

## 5. What the objective does not guarantee

The prior penalty encourages, but does not guarantee, that every prior sample
decodes to a sharp, realistic output. Excessive regularization can cause
posterior collapse, where the decoder ignores $z$. The balance depends on the
data, model, likelihood, and training procedure.

## Reading list

- Kingma & Welling, [*Auto-Encoding Variational Bayes*](https://arxiv.org/abs/1312.6114) (2013).
- Rezende, Mohamed & Wierstra, [*Stochastic Backpropagation and Approximate Inference in Deep Generative Models*](https://arxiv.org/abs/1401.4082) (2014).
