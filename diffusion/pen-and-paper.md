# Diffusion, pen and paper — the forward and reverse process

*A complete numerical walk-through of a denoising diffusion probabilistic model (DDPM) on a 2×2 grey-scale image: adding noise step by step, jumping straight to any step, the posterior used for training, one training step, and generating a new image from pure noise.*

> Every number is produced by [`diffusion_pen_and_paper.py`](diffusion_pen_and_paper.py). Intermediate results are rounded to 4 decimals and the rounded value is used in the next step, so every entry can be checked with a calculator. The derivations behind every formula are in [notes.md](notes.md).

## Contents

0. [Setup](#0-setup) · A. [Forward process](#part-a--forward-process) · B. [The posterior](#part-b--the-posterior-qx_t-1--x_t-x_0) · C. [One training step](#part-c--one-training-step) · D. [Reverse process: generating an image](#part-d--reverse-process-generating-an-image) · [Summary](#summary) · [Exercises](#exercises)

## 0. Setup

### 0.1 The data

Our “images” have 2×2 pixels with values in $`[-1, 1]`$ (−1 = black, +1 = white). The dataset consists of **checkerboards**: every pixel is the checkerboard value plus a little Gaussian noise with standard deviation $`s = 0.1`$:

```math
x_0 \sim \mathcal N\big(m,\ s^2 I\big), \qquad m = (1,\ -1,\ -1,\ 1)
```

An image is flattened into a vector of 4 pixels, read left-to-right, top-to-bottom: $`x = (p_1, p_2, p_3, p_4)`$. The template $`m`$ and the training image $`x_0`$ used below:

Template $`m`$

|  | left | right |
|:--|--:|--:|
| **top** | 1.0 | -1.0 |
| **bottom** | -1.0 | 1.0 |

Training image $`x_0`$

|  | left | right |
|:--|--:|--:|
| **top** | 0.9 | -1.1 |
| **bottom** | -1.0 | 1.0 |

### 0.2 The noise schedule

Real DDPMs use $`T = 1000`$ tiny steps. To keep the arithmetic short we use **$`T = 5`$ large steps**, with a schedule chosen so that the $`\alpha_t`$ are round numbers:

```math
\alpha_t = 1 - \beta_t, \qquad \bar\alpha_t = \prod_{s=1}^{t}\alpha_s, \qquad \text{SNR}(t) = \frac{\bar\alpha_t}{1 - \bar\alpha_t}
```

|  | β_t | α_t | ᾱ_t | √ᾱ_t | √(1−ᾱ_t) | SNR |
|:--|--:|--:|--:|--:|--:|--:|
| **t = 1** | 0.1000 | 0.9000 | 0.9000 | 0.9487 | 0.3162 | 9.0000 |
| **t = 2** | 0.2000 | 0.8000 | 0.7200 | 0.8485 | 0.5292 | 2.5714 |
| **t = 3** | 0.4000 | 0.6000 | 0.4320 | 0.6573 | 0.7537 | 0.7606 |
| **t = 4** | 0.6000 | 0.4000 | 0.1728 | 0.4157 | 0.9095 | 0.2089 |
| **t = 5** | 0.8000 | 0.2000 | 0.0346 | 0.1860 | 0.9825 | 0.0358 |

Worked example: $`\bar\alpha_3 = 0.9\cdot 0.8\cdot 0.6 = 0.4320`$, $`\sqrt{\bar\alpha_3} = 0.6573`$, $`\sqrt{1-\bar\alpha_3} = \sqrt{0.5680} = 0.7537`$.

By $`t = 5`$ only $`\sqrt{\bar\alpha_5} = 0.1860`$ of the image remains: the signal-to-noise ratio has fallen from 9 to 0.0358.

Further coefficients used later (all derived in the notes):

|  | √α_t | √β_t | 1/√α_t | β_t/√(1−ᾱ_t) | β̃_t | σ_t = √β̃_t |
|:--|--:|--:|--:|--:|--:|--:|
| **t = 1** | 0.9487 | 0.3162 | 1.0541 | 0.3163 | 0.0000 | 0.0000 |
| **t = 2** | 0.8944 | 0.4472 | 1.1180 | 0.3779 | 0.0714 | 0.2672 |
| **t = 3** | 0.7746 | 0.6325 | 1.2910 | 0.5307 | 0.1972 | 0.4441 |
| **t = 4** | 0.6325 | 0.7746 | 1.5811 | 0.6597 | 0.4120 | 0.6419 |
| **t = 5** | 0.4472 | 0.8944 | 2.2361 | 0.8142 | 0.6855 | 0.8279 |

with the posterior variance $`\tilde\beta_t = \dfrac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t`$ (and $`\bar\alpha_0 = 1`$, so $`\tilde\beta_1 = 0`$).

### 0.3 The random numbers

Wherever the algorithms draw standard-normal noise we use these fixed values (rounded to 2 decimals):

|  | p1 | p2 | p3 | p4 |
|:--|--:|--:|--:|--:|
| **ε₁ (forward step 1)** | 0.03 | 1.36 | 1.22 | -0.51 |
| **ε₂ (forward step 2)** | -0.30 | -0.53 | 0.57 | -0.06 |
| **ε₃ (forward step 3)** | 0.75 | -1.85 | 1.57 | -0.10 |
| **ε₄ (forward step 4)** | 0.68 | -0.14 | -0.38 | 0.46 |
| **ε₅ (forward step 5)** | 0.82 | -0.20 | -0.15 | 0.69 |
| **ε̄ (direct jump, A.3)** | -0.87 | -1.51 | 0.39 | -0.67 |
| **ε (training, C.2)** | -1.92 | -0.81 | -0.47 | -1.19 |
| **x₅ (start of generation)** | -1.49 | 0.04 | 0.90 | -0.23 |
| **z₅ (reverse step 5)** | -0.74 | 0.38 | 0.72 | -0.30 |
| **z₄ (reverse step 4)** | 0.54 | 1.04 | -0.21 | -0.81 |
| **z₃ (reverse step 3)** | 0.35 | 0.25 | 1.10 | -1.28 |
| **z₂ (reverse step 2)** | -0.66 | -0.84 | -1.73 | 0.13 |

---

## Part A — Forward process

### A.1 Adding noise one step at a time

Each step shrinks the previous image a little and adds fresh Gaussian noise:

```math
\begin{aligned}
q(x_t \mid x_{t-1}) &= \mathcal N\big(\sqrt{\alpha_t}\,x_{t-1},\ \beta_t I\big) \\
\Longleftrightarrow\quad x_t &= \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon_t, \qquad \epsilon_t \sim \mathcal N(0, I)
\end{aligned}
```

Worked example, pixel $`p_1`$ through all five steps:

```math
\begin{aligned}
x_1[p_1] &= 0.9487\cdot 0.9000 + 0.3162\cdot 0.03 = 0.8633 \\
x_2[p_1] &= 0.8944\cdot 0.8633 + 0.4472\cdot (-0.30) = 0.6380 \\
x_3[p_1] &= 0.7746\cdot 0.6380 + 0.6325\cdot 0.75 = 0.9686 \\
x_4[p_1] &= 0.6325\cdot 0.9686 + 0.7746\cdot 0.68 = 1.1394 \\
x_5[p_1] &= 0.4472\cdot 1.1394 + 0.8944\cdot 0.82 = 1.2429
\end{aligned}
```

All pixels ($`x_0`$ is the training image):

|  | p1 | p2 | p3 | p4 |
|:--|--:|--:|--:|--:|
| **x₀** | 0.9000 | -1.1000 | -1.0000 | 1.0000 |
| **x₁** | 0.8633 | -0.6135 | -0.5629 | 0.7874 |
| **x₂** | 0.6380 | -0.7857 | -0.2486 | 0.6774 |
| **x₃** | 0.9686 | -1.7787 | 0.8005 | 0.4615 |
| **x₄** | 1.1394 | -1.2335 | 0.2120 | 0.6482 |
| **x₅** | 1.2429 | -0.7305 | -0.0394 | 0.9070 |

The image fades. In $`x_5`$ the image contributes only $`0.1860\,x_0`$, while the accumulated noise has standard deviation $`\sqrt{1-\bar\alpha_5} = 0.9825`$, so whatever pattern is left is mostly chance. (With only 5 steps the image is not destroyed completely; real DDPMs go much further, e.g. $`\bar\alpha_{1000} \approx 4\cdot10^{-5}`$ for the standard linear schedule.) As a 2×2 image:

|  | left | right |
|:--|--:|--:|
| **top** | 1.2429 | -0.7305 |
| **bottom** | -0.0394 | 0.9070 |

### A.2 Why $`\sqrt{\alpha_t}`$? Variance is preserved

If the pixels of $`x_{t-1}`$ have variance 1, then, because $`x_{t-1}`$ and $`\epsilon_t`$ are independent,

```math
\operatorname{Var}(x_t) = \alpha_t \operatorname{Var}(x_{t-1}) + \beta_t \operatorname{Var}(\epsilon_t) = \alpha_t + \beta_t = 1.
```

E.g. at $`t = 3`$: $`0.6\cdot 1 + 0.4\cdot 1 = 1`$. The process never blows up or shrinks to zero: it slowly swaps signal for noise. The mean, in contrast, decays: $`\mathbb E[x_t] = \sqrt{\bar\alpha_t}\,\mathbb E[x_0]`$.

### A.3 Jumping straight to step 3

The notes show that the composition of $`t`$ steps is again a single Gaussian:

```math
\begin{aligned}
q(x_t \mid x_0) &= \mathcal N\big(\sqrt{\bar\alpha_t}\,x_0,\ (1 - \bar\alpha_t) I\big) \\
\Longleftrightarrow\quad x_t &= \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\bar\epsilon
\end{aligned}
```

**Check the coefficients for $`t = 3`$.** Unrolling three steps gives
```math
\begin{aligned}
x_3&= \sqrt{\alpha_3\alpha_2\alpha_1}\,x_0 + \sqrt{\alpha_3\alpha_2}\sqrt{\beta_1}\,\epsilon_1 + \sqrt{\alpha_3}\sqrt{\beta_2}\,\epsilon_2 \\
&\quad + \sqrt{\beta_3}\,\epsilon_3 .
\end{aligned}
```

The three noise terms are independent Gaussians, so their variances add:

```math
\begin{aligned}
\text{signal coefficient} &= \sqrt{0.6\cdot 0.8\cdot 0.9} = \sqrt{0.432} = 0.6573 \\
\text{noise variance} &= 0.6\cdot 0.8\cdot 0.1 + 0.6\cdot 0.2 + 0.4 = 0.048 + 0.12 \\
&\quad + 0.4 = 0.568 \\
&= 1 - \bar\alpha_3 = 1 - 0.4320 \;\checkmark
\end{aligned}
```

So instead of three steps we can draw **one** noise vector $`\bar\epsilon`$ and jump. With $`\bar\epsilon`$ from the table in 0.3, pixel $`p_1`$:

```math
\begin{aligned}
x_3[p_1] &= 0.6573\cdot 0.90 + 0.7537\cdot (-0.87) = -0.0641
\end{aligned}
```

|  | p1 | p2 | p3 | p4 |
|:--|--:|--:|--:|--:|
| **x₃ (direct jump)** | -0.0641 | -1.8611 | -0.3634 | 0.1523 |
| **x₃ (three steps, A.1)** | 0.9686 | -1.7787 | 0.8005 | 0.4615 |

The two results differ because they used different random numbers, but both are samples from the **same** distribution $`\mathcal N(0.6573\,x_0,\ 0.568\,I)`$. This shortcut is what makes training cheap: any $`x_t`$ can be produced from $`x_0`$ in one line.

### A.4 The single noise equivalent to the three steps

Conversely, the result of the three-step path can be written in the one-jump form; the noise that would have produced it is

```math
\epsilon = \frac{x_3 - \sqrt{\bar\alpha_3}\,x_0}{\sqrt{1 - \bar\alpha_3}}
```

Pixel $`p_1`$: $`(0.9686 - 0.6573\cdot 0.90) / 0.7537 = 0.5002`$.

|  | p1 | p2 | p3 | p4 |
|:--|--:|--:|--:|--:|
| **ε (equivalent noise)** | 0.5002 | -1.4007 | 1.9342 | -0.2598 |

This is exactly the quantity the network will learn to predict (Part C).

---

## Part B — The posterior $`q(x_{t-1} \mid x_t, x_0)`$

Going *backwards* one step is hard in general, but if we also know $`x_0`$ the reverse step is a Gaussian with closed-form mean and variance (derived in the notes by completing the square):

```math
\begin{aligned}
q(x_{t-1} \mid x_t, x_0) &= \mathcal N\big(\tilde\mu_t,\ \tilde\beta_t I\big) \\
\tilde\mu_t &= \underbrace{\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}}_{c_0}\,x_0 \\
&\quad + \underbrace{\frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}}_{c_t}\,x_t
\end{aligned}
```

### B.1 Coefficients for $`t = 3`$

```math
\begin{aligned}
c_0 &= \frac{0.8485\cdot 0.4}{1 - 0.4320} = 0.5975 \\
c_3 &= \frac{0.7746\cdot (1 - 0.7200)}{1 - 0.4320} = 0.3818 \\
\tilde\beta_3 &= \frac{1 - 0.7200}{1 - 0.4320}\cdot 0.4 = 0.1972
\end{aligned}
```

All five steps:

|  | c₀ | c_t | β̃_t |
|:--|--:|--:|--:|
| **t = 1** | 1.0000 | 0.0000 | 0.0000 |
| **t = 2** | 0.6776 | 0.3194 | 0.0714 |
| **t = 3** | 0.5975 | 0.3818 | 0.1972 |
| **t = 4** | 0.4768 | 0.4343 | 0.4120 |
| **t = 5** | 0.3445 | 0.3832 | 0.6855 |

### B.2 The posterior mean for our image

Using $`x_0`$ and the $`x_3`$ from A.1, pixel $`p_1`$:

```math
\begin{aligned}
\tilde\mu_3[p_1] &= 0.5975\cdot 0.90 + 0.3818\cdot 0.9686 = 0.9076
\end{aligned}
```

|  | p1 | p2 | p3 | p4 |
|:--|--:|--:|--:|--:|
| **μ̃₃** | 0.9076 | -1.3364 | -0.2919 | 0.7737 |

So, knowing $`x_0`$, the previous image $`x_2`$ is distributed as $`\mathcal N(\tilde\mu_3,\ 0.1972\,I)`$. Compare with the actual $`x_2`$ from A.1: $`(0.6380, -0.7857, -0.2486, 0.6774)`$. Every pixel lies within 1.5 standard deviations ($`\sqrt{0.1972} = 0.4441`$) of the posterior mean — a perfectly ordinary draw from it.

### B.3 The same mean written with the noise

Substituting $`x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}`$ gives the form used for training and sampling:

```math
\tilde\mu_t = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon\right)
```

With the equivalent noise $`\epsilon`$ from A.4, pixel $`p_1`$:

```math
\begin{aligned}
x_3 - 0.5307\,\epsilon &= 0.9686 - 0.5307\cdot 0.5002 = 0.7031 \\
\tilde\mu_3[p_1] &= 1.2910\cdot 0.7031 = 0.9077
\end{aligned}
```

|  | p1 | p2 | p3 | p4 |
|:--|--:|--:|--:|--:|
| **μ̃₃ from (x₀, x₃)** | 0.9076 | -1.3364 | -0.2919 | 0.7737 |
| **μ̃₃ from (x₃, ε)** | 0.9077 | -1.3366 | -0.2918 | 0.7738 |

The two forms agree (largest difference 0.0002, from rounding). The second form shows the key idea of DDPM: **if a network can predict the noise $`\epsilon`$ in $`x_t`$, it can compute the mean of the reverse step.**

---

## Part C — One training step

Training picks an image $`x_0`$, a step $`t`$ and a noise $`\epsilon`$, builds $`x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon`$ in one jump and asks the network $`\epsilon_\theta(x_t, t)`$ to recover $`\epsilon`$:

```math
L_{\text{simple}} = \big\lVert \epsilon - \epsilon_\theta(x_t, t)\big\rVert^2 \quad(\text{here averaged over the 4 pixels})
```

### C.1 The best possible noise predictor

We cannot train a neural network by hand, but for our toy data the **perfectly trained** network can be written down. Squared error is minimised by the conditional mean, so the ideal output is $`\epsilon^*(x_t, t) = \mathbb E[\epsilon \mid x_t]`$. For one pixel, $`x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon`$ with $`x_0 \sim \mathcal N(m, s^2)`$ and $`\epsilon \sim \mathcal N(0, 1)`$ independent, so $`(\epsilon, x_t)`$ is jointly Gaussian with

```math
\begin{aligned}
\mathbb E[x_t] &= \sqrt{\bar\alpha_t}\,m \\
\operatorname{Var}(x_t) &= \bar\alpha_t s^2 + (1 - \bar\alpha_t) \\
\operatorname{Cov}(\epsilon, x_t) &= \sqrt{1-\bar\alpha_t}\,\operatorname{Var}(\epsilon) = \sqrt{1-\bar\alpha_t}
\end{aligned}
```

The conditional mean of one Gaussian given another is a straight line through the means with slope Cov/Var:

```math
\begin{aligned}
\epsilon^*(x_t, t)&= k_t\,\big(x_t - \sqrt{\bar\alpha_t}\,m\big), \qquad k_t \\
&= \frac{\sqrt{1-\bar\alpha_t}}{\bar\alpha_t s^2 + 1 - \bar\alpha_t}
\end{aligned}
```

|  | t = 1 | t = 2 | t = 3 | t = 4 | t = 5 |
|:--|--:|--:|--:|--:|--:|
| **k_t** | 2.9009 | 1.8426 | 1.3169 | 1.0972 | 1.0173 |

Worked example: $`k_4 = 0.9095 / (0.1728\cdot 0.01 + 1 - 0.1728) = 1.0972`$. A real network has to *learn* this function from data; everything below uses $`\epsilon^*`$ in its place.

### C.2 A training example at $`t = 4`$

Pixel $`p_1`$, with the training noise from the table in 0.3:

```math
\begin{aligned}
x_4[p_1] &= 0.4157\cdot 0.90 + 0.9095\cdot (-1.92) = -1.3721 \\
x_4[p_1] - \sqrt{\bar\alpha_4}\,m_1 &= (-1.3721) - 0.4157\cdot 1 = -1.7878 \\
\epsilon^*[p_1] &= 1.0972\cdot (-1.7878) = -1.9616 \\
(\epsilon - \epsilon^*)^2[p_1] &= ((-1.92) - (-1.9616))^2 = 0.0017
\end{aligned}
```

All pixels:

|  | p1 | p2 | p3 | p4 |
|:--|--:|--:|--:|--:|
| **ε (true noise)** | -1.9200 | -0.8100 | -0.4700 | -1.1900 |
| **x₄** | -1.3721 | -1.1940 | -0.8432 | -0.6666 |
| **ε* (ideal prediction)** | -1.9616 | -0.8540 | -0.4691 | -1.1875 |
| **(ε − ε*)²** | 0.0017 | 0.0019 | 0.0000 | 0.0000 |

Loss of the ideal model: $`\tfrac14(0.0017 + 0.0019 + 0.0000 + 0.0000) = 0.0009`$. For comparison, an untrained model that always outputs 0 has loss $`\tfrac14(3.6864 + 0.6561 + 0.2209 + 1.4161) = 1.4949`$.

Notice that even the *ideal* model does not reach zero loss: $`x_t`$ mixes image and noise, and the part of the noise that looks like plausible image variation cannot be told apart from it. Gradient descent on many such examples (random $`x_0`$, $`t`$, $`\epsilon`$) drives a network towards $`\epsilon^*`$.

---

## Part D — Reverse process: generating an image

Generation starts from pure noise $`x_5 \sim \mathcal N(0, I)`$ and applies the learned reverse step five times (DDPM sampling, with $`\sigma_t^2 = \tilde\beta_t`$):

```math
\begin{aligned}
\hat\epsilon &= \epsilon^*(x_t, t) = k_t\,(x_t - \sqrt{\bar\alpha_t}\,m) \\
\mu_\theta(x_t, t) &= \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\hat\epsilon\right) \\
x_{t-1} &= \mu_\theta(x_t, t) + \sigma_t z_t, \qquad z_t \sim \mathcal N(0, I)
\end{aligned}
```

No noise is added in the last step ($`\sigma_1 = 0`$). Along the way we also show the model's current guess of the clean image,
```math
\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}},
```

which is not needed for sampling but shows the picture emerging.

### D.1 Step $`t = 5 \to 4`$

Pixel $`p_1`$ (starting value $`x_5[p_1] = -1.4900`$):

```math
\begin{aligned}
x_5[p_1] - 0.1860\cdot 1 &= -1.6760 \\
\hat\epsilon[p_1] &= 1.0173\cdot (-1.6760) = -1.7050 \\
\hat x_0[p_1] &= \frac{(-1.4900) - 0.9825\cdot (-1.7050)}{0.1860} = 0.9955 \\
x_5 - 0.8142\,\hat\epsilon &= (-1.4900) - 0.8142\cdot (-1.7050) = -0.1018 \\
\mu[p_1] &= 2.2361\cdot (-0.1018) = -0.2276 \\
x_4[p_1] &= (-0.2276) + 0.8279\cdot (-0.74) = -0.8402
\end{aligned}
```

All pixels:

|  | p1 | p2 | p3 | p4 |
|:--|--:|--:|--:|--:|
| **x₅** | -1.4900 | 0.0400 | 0.9000 | -0.2300 |
| **ε̂** | -1.7050 | 0.2299 | 1.1048 | -0.4232 |
| **x̂₀ (current guess)** | 0.9955 | -0.9993 | -0.9971 | 0.9989 |
| **μ** | -0.2276 | -0.3292 | 0.0011 | 0.2563 |
| **z₅** | -0.7400 | 0.3800 | 0.7200 | -0.3000 |
| **σ₅ z₅** | -0.6126 | 0.3146 | 0.5961 | -0.2484 |
| **x₄** | -0.8402 | -0.0146 | 0.5972 | 0.0079 |

### D.2 Step $`t = 4 \to 3`$

Pixel $`p_1`$ (starting value $`x_4[p_1] = -0.8402`$):

```math
\begin{aligned}
x_4[p_1] - 0.4157\cdot 1 &= -1.2559 \\
\hat\epsilon[p_1] &= 1.0972\cdot (-1.2559) = -1.3780 \\
\hat x_0[p_1] &= \frac{(-0.8402) - 0.9095\cdot (-1.3780)}{0.4157} = 0.9937 \\
x_4 - 0.6597\,\hat\epsilon &= (-0.8402) - 0.6597\cdot (-1.3780) = 0.0689 \\
\mu[p_1] &= 1.5811\cdot 0.0689 = 0.1089 \\
x_3[p_1] &= 0.1089 + 0.6419\cdot 0.54 = 0.4555
\end{aligned}
```

All pixels:

|  | p1 | p2 | p3 | p4 |
|:--|--:|--:|--:|--:|
| **x₄** | -0.8402 | -0.0146 | 0.5972 | 0.0079 |
| **ε̂** | -1.3780 | 0.4401 | 1.1114 | -0.4474 |
| **x̂₀ (current guess)** | 0.9937 | -0.9980 | -0.9950 | 0.9979 |
| **μ** | 0.1089 | -0.4821 | -0.2150 | 0.4791 |
| **z₄** | 0.5400 | 1.0400 | -0.2100 | -0.8100 |
| **σ₄ z₄** | 0.3466 | 0.6676 | -0.1348 | -0.5199 |
| **x₃** | 0.4555 | 0.1855 | -0.3498 | -0.0408 |

### D.3 Step $`t = 3 \to 2`$

Pixel $`p_1`$ (starting value $`x_3[p_1] = 0.4555`$):

```math
\begin{aligned}
x_3[p_1] - 0.6573\cdot 1 &= -0.2018 \\
\hat\epsilon[p_1] &= 1.3169\cdot (-0.2018) = -0.2658 \\
\hat x_0[p_1] &= \frac{0.4555 - 0.7537\cdot (-0.2658)}{0.6573} = 0.9978 \\
x_3 - 0.5307\,\hat\epsilon &= 0.4555 - 0.5307\cdot (-0.2658) = 0.5966 \\
\mu[p_1] &= 1.2910\cdot 0.5966 = 0.7702 \\
x_2[p_1] &= 0.7702 + 0.4441\cdot 0.35 = 0.9256
\end{aligned}
```

All pixels:

|  | p1 | p2 | p3 | p4 |
|:--|--:|--:|--:|--:|
| **x₃** | 0.4555 | 0.1855 | -0.3498 | -0.0408 |
| **ε̂** | -0.2658 | 1.1099 | 0.4049 | -0.9193 |
| **x̂₀ (current guess)** | 0.9978 | -0.9905 | -0.9965 | 0.9921 |
| **μ** | 0.7702 | -0.5209 | -0.7290 | 0.5772 |
| **z₃** | 0.3500 | 0.2500 | 1.1000 | -1.2800 |
| **σ₃ z₃** | 0.1554 | 0.1110 | 0.4885 | -0.5684 |
| **x₂** | 0.9256 | -0.4099 | -0.2405 | 0.0088 |

### D.4 Step $`t = 2 \to 1`$

Pixel $`p_1`$ (starting value $`x_2[p_1] = 0.9256`$):

```math
\begin{aligned}
x_2[p_1] - 0.8485\cdot 1 &= 0.0771 \\
\hat\epsilon[p_1] &= 1.8426\cdot 0.0771 = 0.1421 \\
\hat x_0[p_1] &= \frac{0.9256 - 0.5292\cdot 0.1421}{0.8485} = 1.0022 \\
x_2 - 0.3779\,\hat\epsilon &= 0.9256 - 0.3779\cdot 0.1421 = 0.8719 \\
\mu[p_1] &= 1.1180\cdot 0.8719 = 0.9748 \\
x_1[p_1] &= 0.9748 + 0.2672\cdot (-0.66) = 0.7984
\end{aligned}
```

All pixels:

|  | p1 | p2 | p3 | p4 |
|:--|--:|--:|--:|--:|
| **x₂** | 0.9256 | -0.4099 | -0.2405 | 0.0088 |
| **ε̂** | 0.1421 | 0.8082 | 1.1203 | -1.5472 |
| **x̂₀ (current guess)** | 1.0022 | -0.9872 | -0.9822 | 0.9753 |
| **μ** | 0.9748 | -0.7997 | -0.7422 | 0.6635 |
| **z₂** | -0.6600 | -0.8400 | -1.7300 | 0.1300 |
| **σ₂ z₂** | -0.1764 | -0.2244 | -0.4623 | 0.0347 |
| **x₁** | 0.7984 | -1.0241 | -1.2045 | 0.6982 |

### D.5 Step $`t = 1 \to 0`$

Pixel $`p_1`$ (starting value $`x_1[p_1] = 0.7984`$):

```math
\begin{aligned}
x_1[p_1] - 0.9487\cdot 1 &= -0.1503 \\
\hat\epsilon[p_1] &= 2.9009\cdot (-0.1503) = -0.4360 \\
\hat x_0[p_1] &= \frac{0.7984 - 0.3162\cdot (-0.4360)}{0.9487} = 0.9869 \\
x_1 - 0.3163\,\hat\epsilon &= 0.7984 - 0.3163\cdot (-0.4360) = 0.9363 \\
\mu[p_1] &= 1.0541\cdot 0.9363 = 0.9870 \\
x_0[p_1] &= \mu[p_1] = 0.9870 \qquad (\sigma_1 = 0)
\end{aligned}
```

All pixels:

|  | p1 | p2 | p3 | p4 |
|:--|--:|--:|--:|--:|
| **x₁** | 0.7984 | -1.0241 | -1.2045 | 0.6982 |
| **ε̂** | -0.4360 | -0.2187 | -0.7421 | -0.7267 |
| **x̂₀ (current guess)** | 0.9869 | -1.0066 | -1.0223 | 0.9782 |
| **μ** | 0.9870 | -1.0066 | -1.0223 | 0.9783 |
| **x₀** | 0.9870 | -1.0066 | -1.0223 | 0.9783 |

### D.6 The generated image

Trajectory of the sample and of the model's guess $`\hat x_0`$:

|  | p1 | p2 | p3 | p4 |
|:--|--:|--:|--:|--:|
| **x₅** | -1.4900 | 0.0400 | 0.9000 | -0.2300 |
| **x₄** | -0.8402 | -0.0146 | 0.5972 | 0.0079 |
| **x₃** | 0.4555 | 0.1855 | -0.3498 | -0.0408 |
| **x₂** | 0.9256 | -0.4099 | -0.2405 | 0.0088 |
| **x₁** | 0.7984 | -1.0241 | -1.2045 | 0.6982 |
| **x₀** | 0.9870 | -1.0066 | -1.0223 | 0.9783 |

|  | p1 | p2 | p3 | p4 |
|:--|--:|--:|--:|--:|
| **x̂₀ at t = 5** | 0.9955 | -0.9993 | -0.9971 | 0.9989 |
| **x̂₀ at t = 4** | 0.9937 | -0.9980 | -0.9950 | 0.9979 |
| **x̂₀ at t = 3** | 0.9978 | -0.9905 | -0.9965 | 0.9921 |
| **x̂₀ at t = 2** | 1.0022 | -0.9872 | -0.9822 | 0.9753 |
| **x̂₀ at t = 1** | 0.9869 | -1.0066 | -1.0223 | 0.9782 |

The generated image $`x_0`$:

|  | left | right |
|:--|--:|--:|
| **top** | 0.9870 | -1.0066 |
| **bottom** | -1.0223 | 0.9783 |

Starting from noise with sign pattern $`(−, +, +, −)`$, the reverse process produced a new checkerboard, close to the template $`(1, -1, -1, 1)`$ but not identical to the training image — a **new sample** from the data distribution. The guess $`\hat x_0`$ already shows the checkerboard after the first reverse step; later steps refine it.

### D.7 How good is a 5-step sampler?

Running the same procedure (in full precision) for 20 000 different noise draws and measuring the generated pixels:

|  | mean of |pixel| | std of pixels |
|:--|--:|--:|
| **data distribution** | ±1 | 0.100 |
| **T = 5, σ² = β̃ (this document)** | 1.000 | 0.028 |
| **T = 5, σ² = β** | 1.000 | 0.044 |
| **T = 1000, linear β from 10⁻⁴ to 0.02** | 1.000 | 0.096 |

With the exact denoiser the 5-step sampler puts the pixels in the right place, but the samples **vary too little**: the large reverse steps cannot represent the true reverse distribution, which is only close to Gaussian when each step is small. With 1000 small steps the generated spread matches the data. This is why DDPMs use many steps — and why later work (e.g. DDIM) focused on sampling well with fewer.

---

## Summary

| Quantity | Formula | Where |
|:--|:--|:--|
| One forward step | $`x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon_t`$ | A.1 |
| Jump to step $`t`$ | $`x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon`$ | A.3 |
| Posterior mean | $`\tilde\mu_t = c_0 x_0 + c_t x_t`$ | B.2 |
| Posterior mean via noise | $`\frac{1}{\sqrt{\alpha_t}}(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon)`$ | B.3 |
| Training loss | $`\lVert\epsilon - \epsilon_\theta(x_t, t)\rVert^2`$ | C.2 |
| Reverse step | $`x_{t-1} = \mu_\theta(x_t, t) + \sigma_t z`$ | D |
| Guess of the clean image | $`\hat x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\hat\epsilon)/\sqrt{\bar\alpha_t}`$ | D |

## Exercises

1. Verify pixels $`p_2`$–$`p_4`$ of $`x_3`$ in A.1 by hand.
2. Show that $`\bar\alpha_5 = 0.0346`$ and compute $`\text{SNR}(5)`$. How many steps of $`\beta = 0.02`$ would be needed to reach the same $`\bar\alpha`$?
3. Repeat the coefficient check of A.3 for $`t = 2`$.
4. Compute $`\tilde\mu_2`$ for pixel $`p_1`$ from $`x_0`$ and $`x_2`$ of A.1, in both forms of Part B.
5. Why does $`k_t`$ (C.1) approach $`1/\sqrt{1-\bar\alpha_t}`$ as $`s \to 0`$? What does $`\epsilon^*`$ become, and what does that say about a dataset with a single image?
6. Redo step D.1 with $`\hat\epsilon = 0`$ (an untrained model). Where does the sample go?
7. Redo the last two reverse steps deterministically ($`z = 0`$). How does the result differ?

