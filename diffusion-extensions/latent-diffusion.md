# Latent diffusion and Stable Diffusion

## 1. Why diffuse in a latent space?

Pixel-space diffusion spends computation denoising every pixel at every step.
Latent diffusion first maps an image $x$ through a pretrained encoder $E$ to a
lower-resolution representation $z=E(x)$, diffuses that representation, and
decodes the result with $D$. The encoder-decoder is trained to retain
perceptually important information while reducing spatial size.

For a latent $z_0$, the forward noising distribution has the same DDPM form:

```math
q(z_t\mid z_0)
= \mathcal N\!\left(
  z_t;\sqrt{\bar\alpha_t}z_0,
  (1-\bar\alpha_t)I
\right).
```

The denoiser predicts noise from the noisy latent, time, and optional
condition $c$:

```math
\mathcal L
= \mathbb E_{z_0,\epsilon,t,c}
  \left[\|\epsilon-
  \epsilon_\theta(z_t,t,c)\|_2^2\right].
```

Text conditioning can be injected through cross-attention: latent features
form queries, while text-token representations provide keys and values.

## 2. Tiny latent noising calculation

Use one scalar latent $z_0=2$, $\bar\alpha_t=0.75$, and a chosen noise draw
$\epsilon=-1$. Reparameterization gives

```math
\begin{aligned}
z_t
&= \sqrt{\bar\alpha_t}z_0
 + \sqrt{1-\bar\alpha_t}\epsilon\\
&= \sqrt{0.75}(2)+\sqrt{0.25}(-1)\\
&\approx (0.8660)(2)+(0.5)(-1)\\
&= 1.2320.
\end{aligned}
```

The denoiser's training target for this draw is $-1$. This only checks the
latent-space noise arithmetic; it does not demonstrate a trained model or
image decoding.

## 3. Stable Diffusion in context

Stable Diffusion is commonly used to refer to open latent-diffusion model
families that combine a text encoder, latent denoiser, and image autoencoder.
A prompt influences denoising through conditioning at each step. A guidance
scale can trade diversity for prompt adherence; high guidance may create
artifacts or reduce variation.

The compression ratio, latent scaling, text encoder, denoiser, scheduler, and
training data are implementation-specific. The toy formula above is the
diffusion principle, not a full specification of any model release.

## Reading list

- Rombach et al., [*High-Resolution Image Synthesis with Latent Diffusion Models*](https://arxiv.org/abs/2112.10752) (2022).
- Ho, Jain & Abbeel, [*Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239) (2020).
