# Probability and likelihood for generative models

## 1. The central question

A generative model describes how plausible data are. For an observation $x$,
it may assign a probability $p_\theta(x)$, or introduce a hidden cause $z$ and
describe $p_\theta(x,z)$. The parameters $\theta$ determine the distribution.

Probability asks, "Given a model, how likely is this outcome?" Likelihood asks,
"Given the observed outcome, which model parameters explain it best?" The
algebra is the same; the quantity treated as unknown changes.

## 2. A small probability toolbox

For mutually exclusive outcomes $A_i$ that cover every possibility,

```math
\sum_i p(A_i) = 1.
```

For a joint event, the product rule is

```math
p(a,b) = p(a\mid b)\,p(b).
```

Rearrange it to obtain Bayes' rule:

```math
p(z\mid x)
= \frac{p(x\mid z)\,p(z)}{p(x)}.
```

Here $p(z)$ is a prior belief about a hidden cause, $p(x\mid z)$ is the
likelihood of the observation under that cause, and $p(z\mid x)$ is the
posterior after observing $x$. The normalizer is

```math
p(x) = \sum_z p(x\mid z)\,p(z)
```

for discrete $z$; replace the sum by an integral for continuous variables.

### Worked Bayes example

Suppose a hidden class $z$ is either A or B, each with prior probability $0.5$.
An observed feature $x$ occurs with probabilities
$p(x\mid A)=0.8$ and $p(x\mid B)=0.2$.

First compute the evidence:

```math
\begin{aligned}
p(x)
&= p(x\mid A)p(A) + p(x\mid B)p(B)\\
&= (0.8)(0.5) + (0.2)(0.5)\\
&= 0.4 + 0.1 = 0.5.
\end{aligned}
```

Then update the probability of class A:

```math
p(A\mid x) = \frac{(0.8)(0.5)}{0.5} = 0.8.
```

The feature shifts belief toward A from 0.5 to 0.8. Real generative models
usually have enormous or continuous latent spaces, so this exact sum is often
intractable.

## 3. Maximum likelihood estimation

Assume the training examples $x_1,\ldots,x_N$ are independent samples from
$p_\theta(x)$. Their joint probability is the product

```math
p_\theta(x_1,\ldots,x_N)
= \prod_{i=1}^{N} p_\theta(x_i).
```

Maximum likelihood chooses the parameters that maximize this probability:

```math
\begin{aligned}
\theta_{\mathrm{ML}}
&= \arg\max_\theta \prod_i p_\theta(x_i)\\
&= \arg\max_\theta \sum_i \log p_\theta(x_i).
\end{aligned}
```

The second line follows because logarithm is strictly increasing, so it
preserves the maximizing parameters while turning products into sums. In
software, we normally minimize the negative log-likelihood (NLL):

```math
\mathcal L_{\mathrm{NLL}}
= -\frac{1}{N}\sum_i \log p_\theta(x_i).
```

### Worked categorical maximum-likelihood example

Suppose a model emits A or B with probabilities $p(A)=\theta$ and
$p(B)=1-\theta$. The observed data are A, A, B. The likelihood is

```math
L(\theta) = \theta\cdot\theta\cdot(1-\theta)
= \theta^2(1-\theta).
```

Take the log and differentiate:

```math
\begin{aligned}
\ell(\theta) &= 2\log\theta + \log(1-\theta),\\
\frac{d\ell}{d\theta} &= \frac{2}{\theta} - \frac{1}{1-\theta}.
\end{aligned}
```

Set the derivative to zero:

```math
\frac{2}{\theta} = \frac{1}{1-\theta}
\quad\Longrightarrow\quad
2(1-\theta)=\theta
\quad\Longrightarrow\quad
\theta=\frac23.
```

The maximum-likelihood estimate is the observed fraction of A. This is the
smallest example of a model learning parameters from data.

## 4. Latent-variable models and the evidence

When a model contains an unobserved variable $z$, its data probability is

```math
p_\theta(x) = \int p_\theta(x,z)\,dz
= \int p_\theta(x\mid z)p(z)\,dz.
```

This integral is called the marginal likelihood or evidence. The model may
make sampling easy—sample $z$, then sample $x$—while evaluating this integral
remains difficult. VAEs handle that difficulty with a learned approximate
posterior and a lower bound; see [the VAE notes](../latent-models/vaes.md).

## 5. What to remember

- A prior describes latent causes before observing data; a posterior updates it.
- Maximum likelihood rewards parameters that assign high probability to the
  observed training examples.
- Marginalizing latent variables means summing or integrating over every
  possible hidden cause.
- High training likelihood alone does not establish generalization, calibrated
  uncertainty, or useful samples.

## Reading list

- Goodfellow, Bengio & Courville, [*Deep Learning*](https://www.deeplearningbook.org/) (2016), chapters 3 and 5.
- Bishop, [*Pattern Recognition and Machine Learning*](https://link.springer.com/book/9780387310732) (2006), chapters 1–2.
