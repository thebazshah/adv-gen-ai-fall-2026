# Diffusion Models: the Forward and Reverse Process

*Notes on denoising diffusion probabilistic models (DDPM), with full derivations of the forward process, the reverse process and the training objective.*

Main references: Sohl-Dickstein et al., [*Deep Unsupervised Learning using Nonequilibrium Thermodynamics*](https://arxiv.org/abs/1503.03585) (2015), and Ho, Jain & Abbeel, [*Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239) (2020). Every formula below is applied to real numbers in the companion [pen-and-paper example](pen-and-paper.md).

---

## Contents

1. [The big idea](#1-the-big-idea)
2. [Gaussian toolbox](#2-gaussian-toolbox)
3. [The forward process](#3-the-forward-process)
4. [The reverse process](#4-the-reverse-process)
5. [The training objective](#5-the-training-objective)
6. [Sampling](#6-sampling)
7. [Practical notes](#7-practical-notes)
8. [Cheat sheet](#8-cheat-sheet)
9. [Check your understanding](#9-check-your-understanding)

---

## 1. The big idea

Think of a drop of ink in a glass of water. Over time it spreads out until the water is uniformly grey: a structured state turns into featureless noise. Running that film backwards — grey water gathering itself into a drop — looks impossible. Diffusion models learn to do exactly this for images.

* **Forward process (fixed, no learning):** take a training image and add a little Gaussian noise, again and again, for $`T`$ steps (typically $`T = 1000`$). At the end only noise is left.
* **Reverse process (learned):** train a neural network to undo **one** small noising step. To generate a new image, start from pure noise and apply the learned step $`T`$ times.

```mermaid
flowchart LR
    x0["x₀ (image)"] -- "q" --> x1["x₁"]
    x1 -- "q" --> dots["⋯"]
    dots -- "q" --> xT["x_T (noise)"]
    xT -. "p_θ" .-> dots2["⋯"]
    dots2 -. "p_θ" .-> x0b["x₀ (new image)"]
```

Why this works: each noising step is so small that undoing it is a simple, almost Gaussian problem ("which slightly cleaner image could this have come from?"). Learning one hard mapping from noise to images is replaced by learning many easy denoising steps.

| Notation | Meaning |
|:--|:--|
| $`x_0`$ | a clean data point (an image, flattened into a vector of $`d`$ numbers) |
| $`x_t`$ | the noisy version after $`t`$ steps, same shape as $`x_0`$ |
| $`q(\cdot)`$ | distributions of the fixed forward process (and the data distribution $`q(x_0)`$) |
| $`p_\theta(\cdot)`$ | distributions of the learned reverse process |
| $`\mathcal N(x;\ \mu, \sigma^2 I)`$ | Gaussian density in $`x`$ with mean $`\mu`$ and covariance $`\sigma^2 I`$ |
| $`\epsilon, z`$ | standard Gaussian noise, $`\mathcal N(0, I)`$ |

---

## 2. Gaussian toolbox

Everything in this topic follows from a handful of facts about Gaussians. All covariances here are of the form $`\sigma^2 I`$, so every coordinate behaves independently and it is enough to think in one dimension.

**(G1) Reparameterisation.** Sampling $`x \sim \mathcal N(\mu, \sigma^2)`$ is the same as computing

```math
x = \mu + \sigma\,\epsilon, \qquad \epsilon \sim \mathcal N(0, 1).
```

This turns "draw from a distribution" into a formula that we can differentiate and compute by hand.

**(G2) Adding independent Gaussians.** If $`\epsilon_1, \epsilon_2 \sim \mathcal N(0, 1)`$ are independent, then $`a\,\epsilon_1 + b\,\epsilon_2`$ is Gaussian with mean 0 and variance $`a^2 + b^2`$ (variances of independent variables add). So

```math
a\,\epsilon_1 + b\,\epsilon_2 \;\overset{d}{=}\; \sqrt{a^2 + b^2}\;\epsilon, \qquad \epsilon \sim \mathcal N(0, 1),
```

where $`\overset{d}{=}`$ means "has the same distribution as".

**(G3) Completing the square.** The Gaussian density is $`\mathcal N(x;\ \mu, \sigma^2) \propto \exp\!\big(-\tfrac{(x-\mu)^2}{2\sigma^2}\big)`$. Conversely, if a density has the form

```math
p(x) \propto \exp\!\Big(-\tfrac12\big(A x^2 - 2 B x\big)\Big), \qquad A > 0,
```

then $`p`$ is Gaussian with variance $`1/A`$ and mean $`B/A`$, because

```math
A x^2 - 2 B x = A\Big(x - \frac{B}{A}\Big)^2 - \frac{B^2}{A},
```

and the last term does not depend on $`x`$. *Recipe: collect the coefficient of $`x^2`$ (gives $`1/\text{variance}`$) and of $`x`$ (gives mean/variance).*

**(G4) KL divergence between two Gaussians.** For one dimension,

```math
\mathrm{KL}\big(\mathcal N(\mu_1, \sigma_1^2)\,\big\|\,\mathcal N(\mu_2, \sigma_2^2)\big)
= \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac12 .
```

For $`d`$ independent coordinates the KLs add. If the variances are fixed, only the term $`(\mu_1 - \mu_2)^2/(2\sigma_2^2)`$ depends on the means.

**(G5) Bayes' rule:** $`p(a \mid b) = p(b \mid a)\,p(a) / p(b)`$.

**(G6) Jensen's inequality:** for the concave $`\log`$, $`\log \mathbb E[Y] \ge \mathbb E[\log Y]`$.

---

## 3. The forward process

### 3.1 Definition

Choose a **variance schedule** $`\beta_1, \dots, \beta_T`$ with $`0 < \beta_t < 1`$, and define each forward step as

```math
q(x_t \mid x_{t-1}) = \mathcal N\big(x_t;\ \sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\big).
```

The steps form a **Markov chain** — each step depends only on the previous state:

```math
q(x_{1:T} \mid x_0) = \prod_{t=1}^{T} q(x_t \mid x_{t-1}).
```

Two abbreviations make every formula shorter:

```math
\alpha_t = 1 - \beta_t, \qquad \bar\alpha_t = \prod_{s=1}^{t} \alpha_s .
```

By (G1), one forward step is simply

```math
x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon_t, \qquad \epsilon_t \sim \mathcal N(0, I).
```

In words: **shrink** the previous image slightly (by $`\sqrt{\alpha_t}`$, a little below 1) and **add** a little fresh noise (standard deviation $`\sqrt{\beta_t}`$). The forward process has **no learnable parameters**.

### 3.2 Why shrink by $`\sqrt{1-\beta_t}`$?

Because it keeps the variance constant. Since $`x_{t-1}`$ and $`\epsilon_t`$ are independent,

```math
\operatorname{Var}(x_t) = \alpha_t \operatorname{Var}(x_{t-1}) + \beta_t \cdot 1 .
```

If the data are scaled to variance 1 (images are usually scaled to $`[-1, 1]`$), then $`\operatorname{Var}(x_t) = \alpha_t + \beta_t = 1`$ for every $`t`$. Without the shrinking, $`x_t = x_{t-1} + \sqrt{\beta_t}\,\epsilon_t`$ would have variance $`1 + \sum_s \beta_s`$, growing without bound. DDPM's choice is therefore called **variance preserving**: the process gradually *replaces* signal by noise instead of piling noise on top.

### 3.3 Jumping to any step: $`q(x_t \mid x_0)`$

Training would be slow if reaching $`x_t`$ required simulating $`t`$ steps. Fortunately the composition of Gaussian steps is again Gaussian, with a simple closed form.

**Two steps.** Substitute the step for $`x_{t-1}`$ into the step for $`x_t`$:

```math
\begin{aligned}
x_t &= \sqrt{\alpha_t}\,x_{t-1} + \sqrt{1-\alpha_t}\,\epsilon_t \\
&= \sqrt{\alpha_t}\big(\sqrt{\alpha_{t-1}}\,x_{t-2} + \sqrt{1-\alpha_{t-1}}\,\epsilon_{t-1}\big) + \sqrt{1-\alpha_t}\,\epsilon_t \\
&= \sqrt{\alpha_t\alpha_{t-1}}\,x_{t-2} + \underbrace{\sqrt{\alpha_t(1-\alpha_{t-1})}\,\epsilon_{t-1} + \sqrt{1-\alpha_t}\,\epsilon_t}_{\text{two independent noises}} .
\end{aligned}
```

By (G2) the two noise terms combine into one Gaussian with variance

```math
\alpha_t(1-\alpha_{t-1}) + (1 - \alpha_t) = 1 - \alpha_t\alpha_{t-1},
```

so $`x_t = \sqrt{\alpha_t\alpha_{t-1}}\,x_{t-2} + \sqrt{1-\alpha_t\alpha_{t-1}}\;\bar\epsilon`$ with a single $`\bar\epsilon \sim \mathcal N(0, I)`$.

**Any number of steps (induction).** Suppose that after $`t-1`$ steps

```math
x_{t-1} = \sqrt{\bar\alpha_{t-1}}\,x_0 + \sqrt{1-\bar\alpha_{t-1}}\;\bar\epsilon_{t-1}.
```

(This holds for $`t-1 = 1`$, since $`\bar\alpha_1 = \alpha_1`$.) One more step gives

```math
\begin{aligned}
x_t &= \sqrt{\alpha_t}\,x_{t-1} + \sqrt{1-\alpha_t}\,\epsilon_t \\
&= \sqrt{\alpha_t\bar\alpha_{t-1}}\,x_0 + \sqrt{\alpha_t(1-\bar\alpha_{t-1})}\;\bar\epsilon_{t-1} + \sqrt{1-\alpha_t}\,\epsilon_t .
\end{aligned}
```

The signal coefficient is $`\sqrt{\alpha_t\bar\alpha_{t-1}} = \sqrt{\bar\alpha_t}`$, and by (G2) the noise variance is $`\alpha_t - \alpha_t\bar\alpha_{t-1} + 1 - \alpha_t = 1 - \bar\alpha_t`$. Hence, for every $`t`$:

```math
\boxed{\;q(x_t \mid x_0) = \mathcal N\big(x_t;\ \sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)\,I\big)\;}
```

or, equivalently,

```math
\boxed{\;x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\;\epsilon, \qquad \epsilon \sim \mathcal N(0, I).\;}
```

This is the most used formula in diffusion models: **$`x_t`$ is a weighted mix of the clean image and one Gaussian noise vector, and the squared weights add up to 1.** Training can jump to any $`t`$ in one line.

### 3.4 Where the process ends

Since every $`\alpha_t < 1`$, the product $`\bar\alpha_t`$ shrinks towards 0. If $`\bar\alpha_T \approx 0`$, then

```math
q(x_T \mid x_0) \approx \mathcal N(0, I) \quad\text{for every } x_0 :
```

the final state has forgotten the image entirely. This is what makes generation possible: we can start the reverse process from a sample of $`\mathcal N(0, I)`$, without knowing anything about the data.

### 3.5 Noise schedules

| Schedule | Definition | Behaviour |
|:--|:--|:--|
| **Linear** (DDPM) | $`\beta_t`$ rises linearly from $`10^{-4}`$ to $`0.02`$, $`T = 1000`$ | $`\bar\alpha_T \approx 4 \times 10^{-5}`$; the image is almost destroyed well before $`t = T`$ |
| **Cosine** (Nichol & Dhariwal, 2021) | $`\bar\alpha_t = f(t)/f(0)`$ with $`f(t) = \cos^2\!\big(\tfrac{t/T + s}{1 + s}\cdot\tfrac{\pi}{2}\big)`$, $`s = 0.008`$ | $`\bar\alpha_t`$ falls slowly at both ends, so fewer steps are wasted on pure noise |

The schedule decides how quickly information is destroyed. It must be slow enough that each step is small (so the reverse step is nearly Gaussian, §4.2) and long enough that $`\bar\alpha_T \approx 0`$ (§3.4).

### 3.6 Signal-to-noise ratio

The closed form suggests a single number describing how noisy step $`t`$ is:

```math
\text{SNR}(t) = \frac{\text{signal power}}{\text{noise power}} = \frac{\bar\alpha_t}{1 - \bar\alpha_t}.
```

It decreases monotonically from very large ($`t`$ small, almost clean) to about 0 ($`t = T`$, pure noise). Many later papers describe schedules and loss weights in terms of the SNR.

---

## 4. The reverse process

### 4.1 What we want, and why it is hard

To generate data we would like to run the chain backwards: draw $`x_T \sim \mathcal N(0, I)`$, then $`x_{T-1} \sim q(x_{T-1} \mid x_T)`$, and so on down to $`x_0`$. By Bayes' rule (G5),

```math
q(x_{t-1} \mid x_t) = \frac{q(x_t \mid x_{t-1})\;q(x_{t-1})}{q(x_t)} ,
```

and the marginal $`q(x_{t-1}) = \int q(x_{t-1} \mid x_0)\,q(x_0)\,dx_0`$ involves the **entire data distribution** — exactly the unknown thing we want to learn. So the true reverse step is intractable, and we approximate it with a neural network.

### 4.2 Why a Gaussian reverse step is reasonable

As a function of $`x_{t-1}`$, the forward density $`q(x_t \mid x_{t-1}) \propto \exp\!\big(-\lVert x_t - \sqrt{\alpha_t}\,x_{t-1}\rVert^2 / 2\beta_t\big)`$ is a Gaussian bump centred at $`x_t/\sqrt{\alpha_t}`$ with tiny variance $`\beta_t/\alpha_t`$. Over such a small region, the other factor $`\log q(x_{t-1})`$ is almost a straight line (first-order Taylor expansion):

```math
\log q(x_{t-1}) \approx \text{const} + g^\top x_{t-1}, \qquad g = \nabla \log q(x)\big|_{x = x_t}.
```

A Gaussian multiplied by $`e^{g^\top x}`$ is still a Gaussian, only shifted (complete the square, G3). So for small $`\beta_t`$

```math
q(x_{t-1} \mid x_t) \approx \mathcal N\Big(x_{t-1};\ \frac{x_t}{\sqrt{\alpha_t}} + \frac{\beta_t}{\alpha_t}\,g,\ \frac{\beta_t}{\alpha_t} I\Big).
```

Two lessons: (1) the reverse step is **approximately Gaussian, but only when each step is small** — which is why diffusion models use many small steps (the pen-and-paper example shows what goes wrong with 5 large ones); (2) its mean is the scaled-up $`x_t`$ nudged along $`g`$, the gradient of the log-density (the **score**), i.e. towards more likely images. We return to this in §6.3.

Therefore the learned reverse process is a Markov chain of Gaussians:

```math
\begin{aligned}
p_\theta(x_{0:T}) &= p(x_T) \prod_{t=1}^{T} p_\theta(x_{t-1} \mid x_t), \qquad p(x_T) = \mathcal N(0, I), \\
p_\theta(x_{t-1} \mid x_t) &= \mathcal N\big(x_{t-1};\ \mu_\theta(x_t, t),\ \sigma_t^2 I\big).
\end{aligned}
```

DDPM fixes the variances $`\sigma_t^2`$ (§6.2) and learns only the mean $`\mu_\theta`$, using one network shared by all steps that receives $`t`$ as an input.

### 4.3 The tractable posterior $`q(x_{t-1} \mid x_t, x_0)`$

$`q(x_{t-1} \mid x_t)`$ is intractable, but if we **also condition on $`x_0`$**, everything is Gaussian and we can compute the reverse step exactly. This "teacher" distribution is what the network will be trained to imitate.

**Step 1: Bayes' rule.** Using the Markov property, $`q(x_t \mid x_{t-1}, x_0) = q(x_t \mid x_{t-1})`$, so

```math
q(x_{t-1} \mid x_t, x_0) = \frac{q(x_t \mid x_{t-1})\;q(x_{t-1} \mid x_0)}{q(x_t \mid x_0)} .
```

All three factors are known Gaussians (§3.1 and §3.3).

**Step 2: keep only what depends on $`x_{t-1}`$.** The denominator does not depend on $`x_{t-1}`$. Writing the two Gaussian exponents (per coordinate):

```math
\begin{aligned}
q(x_{t-1} \mid x_t, x_0) \propto \exp\!\Big(-\frac12\Big[\ &\frac{(x_t - \sqrt{\alpha_t}\,x_{t-1})^2}{\beta_t} \\
&+ \frac{(x_{t-1} - \sqrt{\bar\alpha_{t-1}}\,x_0)^2}{1 - \bar\alpha_{t-1}}\Big]\Big).
\end{aligned}
```

**Step 3: collect powers of $`x_{t-1}`$.** Expanding the squares and dropping terms without $`x_{t-1}`$:

```math
\begin{aligned}
\Big[\ \cdots\ \Big] = {} & \Big(\frac{\alpha_t}{\beta_t} + \frac{1}{1-\bar\alpha_{t-1}}\Big)\,x_{t-1}^2 \\
& - 2\Big(\frac{\sqrt{\alpha_t}}{\beta_t}\,x_t + \frac{\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_{t-1}}\,x_0\Big)\,x_{t-1} + \text{const}.
\end{aligned}
```

This is the form $`A x^2 - 2Bx`$ of (G3).

**Step 4: the variance** is $`1/A`$. Put $`A`$ over a common denominator and use $`\alpha_t + \beta_t = 1`$ and $`\alpha_t\bar\alpha_{t-1} = \bar\alpha_t`$:

```math
A = \frac{\alpha_t(1-\bar\alpha_{t-1}) + \beta_t}{\beta_t\,(1-\bar\alpha_{t-1})} = \frac{1 - \bar\alpha_t}{\beta_t\,(1-\bar\alpha_{t-1})},
```

```math
\boxed{\;\tilde\beta_t = \frac{1}{A} = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t\;}
```

**Step 5: the mean** is $`B/A = \tilde\beta_t B`$:

```math
\tilde\mu_t = \frac{(1-\bar\alpha_{t-1})\,\beta_t}{1-\bar\alpha_t}\Big(\frac{\sqrt{\alpha_t}}{\beta_t}\,x_t + \frac{\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_{t-1}}\,x_0\Big),
```

```math
\boxed{\;\tilde\mu_t(x_t, x_0) = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\,x_0 + \frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,x_t\;}
```

So $`q(x_{t-1} \mid x_t, x_0) = \mathcal N(x_{t-1};\ \tilde\mu_t, \tilde\beta_t I)`$.

**Reading the result.**

* The mean is a **weighted combination of the clean image and the current noisy image**. Early in the chain ($`t`$ small) it leans on $`x_t`$; late in the chain it leans more on $`x_0`$.
* $`\tilde\beta_t \le \beta_t`$, because $`1-\bar\alpha_{t-1} \le 1-\bar\alpha_t`$: knowing $`x_0`$ makes the reverse step *less* uncertain than the forward step. For $`t = 1`$, $`\bar\alpha_0 = 1`$ gives $`\tilde\beta_1 = 0`$: from $`x_1`$ and $`x_0`$, the previous state $`x_0`$ is known exactly.

### 4.4 The posterior mean in terms of the noise

The posterior mean needs $`x_0`$, which is unknown at generation time. Express it through the noise instead. From §3.3, $`x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon`$, so

```math
x_0 = \frac{1}{\sqrt{\bar\alpha_t}}\big(x_t - \sqrt{1-\bar\alpha_t}\,\epsilon\big).
```

Substitute into $`\tilde\mu_t`$ and use $`\sqrt{\bar\alpha_{t-1}}/\sqrt{\bar\alpha_t} = 1/\sqrt{\alpha_t}`$:

```math
\tilde\mu_t = \frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,x_t + \frac{\beta_t}{\sqrt{\alpha_t}\,(1-\bar\alpha_t)}\big(x_t - \sqrt{1-\bar\alpha_t}\,\epsilon\big).
```

Collect the coefficient of $`x_t`$, using $`\alpha_t(1-\bar\alpha_{t-1}) + \beta_t = 1 - \bar\alpha_t`$ again:

```math
\frac{\alpha_t(1-\bar\alpha_{t-1}) + \beta_t}{\sqrt{\alpha_t}\,(1-\bar\alpha_t)} = \frac{1}{\sqrt{\alpha_t}},
```

and the coefficient of $`\epsilon`$:

```math
-\frac{\beta_t\,\sqrt{1-\bar\alpha_t}}{\sqrt{\alpha_t}\,(1-\bar\alpha_t)} = -\frac{1}{\sqrt{\alpha_t}}\cdot\frac{\beta_t}{\sqrt{1-\bar\alpha_t}} .
```

Therefore

```math
\boxed{\;\tilde\mu_t = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon\Big)\;}
```

**This is the central insight of DDPM:** the reverse mean only needs $`x_t`$ (which we have) and the noise $`\epsilon`$ contained in it (which we can learn to predict). Reading it: remove the appropriate fraction of the noise from $`x_t`$, then undo the forward shrinking by dividing by $`\sqrt{\alpha_t}`$.

### 4.5 Parameterising the model

Mirror the boxed formula, with a network $`\epsilon_\theta(x_t, t)`$ that predicts the noise:

```math
\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t, t)\Big).
```

The network has the same input and output shape (an image in, a noise image out). Predicting the noise instead of the mean directly is a design choice of Ho et al.; it turned out to train much better, and it leads to a beautifully simple loss (§5.4).

---

## 5. The training objective

### 5.1 Maximum likelihood and the evidence lower bound

We want parameters that make the data likely, i.e. maximise $`\log p_\theta(x_0)`$. The model's probability of $`x_0`$ requires integrating over all paths:

```math
p_\theta(x_0) = \int p_\theta(x_{0:T})\;dx_{1:T},
```

which is intractable. The trick is the same as in variational auto-encoders: multiply and divide by the forward process, which plays the role of the encoder:

```math
\begin{aligned}
\log p_\theta(x_0) &= \log \int q(x_{1:T} \mid x_0)\,\frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)}\;dx_{1:T} \\
&= \log \mathbb E_{q}\Big[\frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)}\Big] \\
&\ge \mathbb E_{q}\Big[\log \frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)}\Big] \qquad\text{(Jensen, G6)}.
\end{aligned}
```

The right-hand side is the **evidence lower bound (ELBO)**; its negative $`L`$ is minimised during training. $`\mathbb E_q`$ means averaging over forward trajectories $`x_{1:T}`$ started at $`x_0`$.

### 5.2 Rewriting the bound as a sum of KL divergences

Write out both chains:

```math
\log \frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)} = \log p(x_T) + \sum_{t=1}^{T} \log \frac{p_\theta(x_{t-1} \mid x_t)}{q(x_t \mid x_{t-1})}.
```

The terms compare a reverse step with a forward step — mismatched directions. Fix this with Bayes' rule on the forward step (for $`t \ge 2`$, conditioning on $`x_0`$ changes nothing by the Markov property):

```math
q(x_t \mid x_{t-1}) = q(x_t \mid x_{t-1}, x_0) = \frac{q(x_{t-1} \mid x_t, x_0)\;q(x_t \mid x_0)}{q(x_{t-1} \mid x_0)} .
```

Substitute this for $`t = 2, \dots, T`$ (keep the $`t = 1`$ term as it is). The ratios $`q(x_t \mid x_0)/q(x_{t-1} \mid x_0)`$ **telescope** — every intermediate factor appears once on top and once below:

```math
\sum_{t=2}^{T} \log \frac{q(x_t \mid x_0)}{q(x_{t-1} \mid x_0)} = \log q(x_T \mid x_0) - \log q(x_1 \mid x_0) .
```

This sum enters with a minus sign, so it contributes $`+\log q(x_1 \mid x_0)`$, which cancels the $`-\log q(x_1 \mid x_0)`$ in the $`t = 1`$ term $`\log \frac{p_\theta(x_0 \mid x_1)}{q(x_1 \mid x_0)}`$. Collecting what remains:

```math
\begin{aligned}
\log \frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)}
= {} & \log \frac{p(x_T)}{q(x_T \mid x_0)} + \sum_{t=2}^{T} \log \frac{p_\theta(x_{t-1} \mid x_t)}{q(x_{t-1} \mid x_t, x_0)} \\
& + \log p_\theta(x_0 \mid x_1).
\end{aligned}
```

Taking $`-\mathbb E_q`$ turns each log-ratio into a KL divergence:

```math
\begin{aligned}
L = {} & \underbrace{\mathrm{KL}\big(q(x_T \mid x_0)\,\|\,p(x_T)\big)}_{L_T} \\
& + \sum_{t=2}^{T} \underbrace{\mathbb E_q\Big[\mathrm{KL}\big(q(x_{t-1} \mid x_t, x_0)\,\|\,p_\theta(x_{t-1} \mid x_t)\big)\Big]}_{L_{t-1}} \\
& \underbrace{-\ \mathbb E_q\big[\log p_\theta(x_0 \mid x_1)\big]}_{L_0} .
\end{aligned}
```

* $`L_T`$: is the end of the forward process close to the prior $`\mathcal N(0, I)`$? It contains no learnable parameters — a constant.
* $`L_{t-1}`$: does each learned reverse step match the **tractable posterior** of §4.3? This is where learning happens.
* $`L_0`$: how well the last step reconstructs the data (DDPM uses a simple discrete decoder for 8-bit pixels here).

The decomposition is the reason §4.3 matters: the hard, intractable reverse step has been replaced by comparisons with Gaussians we can write down.

### 5.3 Each term is a squared distance between means

Both distributions in $`L_{t-1}`$ are Gaussian with fixed variances ($`\tilde\beta_t`$ and $`\sigma_t^2`$). By (G4), summed over the $`d`$ coordinates,

```math
L_{t-1} = \mathbb E_q\Big[\frac{1}{2\sigma_t^2}\,\big\lVert \tilde\mu_t(x_t, x_0) - \mu_\theta(x_t, t)\big\rVert^2\Big] + C,
```

where $`C = d\big(\log\frac{\sigma_t}{\sqrt{\tilde\beta_t}} + \frac{\tilde\beta_t}{2\sigma_t^2} - \frac12\big)`$ does not depend on $`\theta`$. Training each reverse step is plain regression: **predict the posterior mean**.

### 5.4 From means to noise: the simplified loss

Insert the noise forms of both means (§4.4 and §4.5); $`x_t`$ cancels:

```math
\tilde\mu_t - \mu_\theta = \frac{1}{\sqrt{\alpha_t}}\cdot\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\big(\epsilon_\theta(x_t, t) - \epsilon\big).
```

Squaring and using $`x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon`$:

```math
L_{t-1} - C = \mathbb E_{x_0, \epsilon}\Big[\underbrace{\frac{\beta_t^2}{2\sigma_t^2\,\alpha_t\,(1-\bar\alpha_t)}}_{\lambda_t}\,\big\lVert \epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\ t\big)\big\rVert^2\Big].
```

So the exact bound is a **weighted noise-prediction error**, summed over $`t`$. Ho et al. found that simply **dropping the weights** $`\lambda_t`$ and sampling $`t`$ uniformly gives better samples:

```math
\boxed{\;L_{\text{simple}}(\theta) = \mathbb E_{t,\,x_0,\,\epsilon}\Big[\big\lVert \epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\ t\big)\big\rVert^2\Big]\;}
```

with $`t \sim \text{Uniform}\{1, \dots, T\}`$, $`x_0 \sim q(x_0)`$, $`\epsilon \sim \mathcal N(0, I)`$. Relative to the true bound, this down-weights the very easy steps with small $`t`$ (where $`\lambda_t`$ is large) and lets the network concentrate on harder denoising at larger $`t`$. With it, DDPM reached an FID of 3.17 on CIFAR-10, state of the art for unconditional generation at the time.

**Why does the best $`\epsilon_\theta`$ exist and what is it?** Squared error is minimised by the conditional mean, so the ideal network outputs $`\epsilon_\theta(x_t, t) = \mathbb E[\epsilon \mid x_t]`$ — the average noise among all ways $`x_t`$ could have been produced. The pen-and-paper example computes this ideal predictor exactly for a toy data distribution.

### 5.5 Training algorithm

```
repeat
    x0  ~ training data
    t   ~ Uniform({1, ..., T})
    eps ~ N(0, I)
    x_t = sqrt(abar_t) * x0 + sqrt(1 - abar_t) * eps
    take a gradient step on  || eps - eps_theta(x_t, t) ||^2
until converged
```

Every training example is a single random step of a single image — no simulation of the chain, no sampling during training.

---

## 6. Sampling

### 6.1 Sampling algorithm

Each reverse step draws from $`p_\theta(x_{t-1} \mid x_t) = \mathcal N(\mu_\theta(x_t, t), \sigma_t^2 I)`$ using (G1):

```math
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t, t)\Big) + \sigma_t z, \qquad z \sim \mathcal N(0, I).
```

```
x_T ~ N(0, I)
for t = T, T-1, ..., 1:
    z   = sample of N(0, I) if t > 1, else 0
    eps = eps_theta(x_t, t)
    mu  = (x_t - beta_t / sqrt(1 - abar_t) * eps)
          / sqrt(alpha_t)
    x_{t-1} = mu + sigma_t * z
return x_0
```

Generation needs $`T`$ network evaluations, one per step — the main cost of diffusion models (1000 steps in DDPM).

### 6.2 Choosing $`\sigma_t^2`$

DDPM tried two fixed choices and found similar results:

| Choice | Optimal when | Interpretation |
|:--|:--|:--|
| $`\sigma_t^2 = \beta_t`$ | $`x_0 \sim \mathcal N(0, I)`$ | upper extreme: as much noise as the forward step |
| $`\sigma_t^2 = \tilde\beta_t`$ | $`x_0`$ is one fixed point | lower extreme: the posterior variance, as if $`x_0`$ were known |

Real data lie between the two extremes. Later work (Nichol & Dhariwal, 2021) learns an interpolation between them, which improves the likelihood and allows sampling with fewer steps.

### 6.3 Two useful re-interpretations

**Predicting the clean image.** Solving $`x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon`$ for $`x_0`$ with the predicted noise gives the network's current guess of the final image,

```math
\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\;\epsilon_\theta(x_t, t)}{\sqrt{\bar\alpha_t}} .
```

One can check that $`\tilde\mu_t(x_t, \hat x_0)`$ equals $`\mu_\theta(x_t, t)`$: **each reverse step guesses the clean image and then moves to the posterior given that guess.** Displaying $`\hat x_0`$ during sampling shows coarse structure appearing first and details later.

**Predicting the noise = estimating the score.** The gradient of the log-density of the forward Gaussian is

```math
\nabla_{x_t} \log q(x_t \mid x_0) = -\frac{x_t - \sqrt{\bar\alpha_t}\,x_0}{1-\bar\alpha_t} = -\frac{\epsilon}{\sqrt{1-\bar\alpha_t}} .
```

Averaging over the $`x_0`$ that could have produced $`x_t`$ gives the score of the noisy data distribution, $`\nabla \log q(x_t) = -\mathbb E[\epsilon \mid x_t]/\sqrt{1-\bar\alpha_t}`$. A perfect noise predictor is therefore a scaled **score function**,

```math
s_\theta(x_t, t) = -\frac{\epsilon_\theta(x_t, t)}{\sqrt{1-\bar\alpha_t}}, \qquad
\mu_\theta = \frac{1}{\sqrt{\alpha_t}}\big(x_t + \beta_t\,s_\theta(x_t, t)\big).
```

Each reverse step is a small step **uphill on the log-density** plus a little noise — a form of Langevin dynamics, matching the Taylor argument of §4.2. This links DDPM to score-based generative models (Song & Ermon, 2019; Song et al., 2021), which describe the same idea in continuous time with stochastic differential equations.

---

## 7. Practical notes

* **Network.** $`\epsilon_\theta`$ is usually a **U-Net** (convolutional encoder–decoder with skip connections) with residual blocks and self-attention layers at low resolutions. The step $`t`$ is fed in through a **sinusoidal time embedding** — the same formula as the Transformer's positional encoding — added inside every block, so one network serves all steps.
* **Scale.** DDPM used $`T = 1000`$ and the linear schedule of §3.5; images scaled to $`[-1, 1]`$.
* **Faster sampling.** DDIM (Song, Meng & Ermon, 2021) reuses a trained DDPM network but samples deterministically with far fewer steps (e.g. 50).
* **Latent diffusion.** Stable Diffusion (Rombach et al., 2022) runs the same process in the compressed latent space of an auto-encoder, making high-resolution generation affordable.
* **Conditioning.** Text or class information is given to $`\epsilon_\theta`$ as an extra input (e.g. through cross-attention); *classifier-free guidance* strengthens the conditioning at sampling time.

---

## 8. Cheat sheet

| Quantity | Formula |
|:--|:--|
| Abbreviations | $`\alpha_t = 1 - \beta_t`$, $`\bar\alpha_t = \prod_{s \le t}\alpha_s`$ |
| Forward step | $`x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon_t`$ |
| Jump to step $`t`$ | $`x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon`$ |
| Signal-to-noise ratio | $`\bar\alpha_t / (1 - \bar\alpha_t)`$ |
| Posterior variance | $`\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t`$ |
| Posterior mean (with $`x_0`$) | $`\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0 + \frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t`$ |
| Posterior mean (with $`\epsilon`$) | $`\frac{1}{\sqrt{\alpha_t}}\big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\big)`$ |
| Model mean | same, with $`\epsilon_\theta(x_t, t)`$ in place of $`\epsilon`$ |
| Bound | $`L = L_T + \sum_{t \ge 2} L_{t-1} + L_0`$ |
| Simple loss | $`\lVert\epsilon - \epsilon_\theta(\sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\epsilon, t)\rVert^2`$ |
| Reverse step | $`x_{t-1} = \mu_\theta(x_t, t) + \sigma_t z`$, $`\sigma_t^2 \in \{\beta_t, \tilde\beta_t\}`$ |
| Clean-image guess | $`\hat x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\epsilon_\theta)/\sqrt{\bar\alpha_t}`$ |
| Score | $`\nabla \log q(x_t) \approx -\epsilon_\theta(x_t, t)/\sqrt{1-\bar\alpha_t}`$ |

---

## 9. Check your understanding

1. Show that without the factor $`\sqrt{1-\beta_t}`$ the variance of $`x_t`$ grows with $`t`$. What happens to $`q(x_T \mid x_0)`$ then?
2. Derive $`q(x_3 \mid x_0)`$ by unrolling three forward steps and using (G2).
3. Why can't we sample from $`q(x_{t-1} \mid x_t)`$ directly, while $`q(x_{t-1} \mid x_t, x_0)`$ is easy?
4. Show that $`\tilde\beta_t \le \beta_t`$ and that $`\tilde\beta_1 = 0`$. Interpret both facts.
5. Verify that substituting $`\hat x_0`$ (§6.3) into $`\tilde\mu_t(x_t, x_0)`$ gives exactly $`\mu_\theta(x_t, t)`$.
6. In the telescoping step of §5.2, why must the $`t = 1`$ term be treated separately?
7. Compute the weight $`\lambda_t`$ of §5.4 for $`\sigma_t^2 = \beta_t`$ and explain why it is large for small $`t`$.
8. A model is trained with $`T = 1000`$. Why does sampling with only 10 of the steps (using the same formulas) go badly? (Hint: §4.2.)
9. Explain in one sentence each why predicting $`\epsilon`$, predicting $`\hat x_0`$ and predicting the score are equivalent.
