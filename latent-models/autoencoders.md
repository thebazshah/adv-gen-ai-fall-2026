# Autoencoders

## 1. Compress, then reconstruct

An autoencoder has two learned functions:

```math
z = f_\phi(x),
\qquad
\hat{x} = g_\theta(z).
```

The encoder $f_\phi$ maps the input to a representation $z$; the decoder
$g_\theta$ maps that representation back to a reconstruction $\hat{x}$.
Training minimizes a reconstruction loss such as

```math
\mathcal L_{\mathrm{rec}}(x,\hat{x})
= \frac12\sum_j (x_j-\hat{x}_j)^2.
```

The bottleneck forces the model to preserve information useful for
reconstruction. But a deterministic autoencoder is not automatically a good
sampler: it does not, by itself, specify a simple probability distribution
over latent codes.

## 2. Worked linear autoencoder

For a hand-sized example, use the scalar encoder $z=0.5x$ and decoder
$\hat{x}=2z$. Let $x=3$:

```math
\begin{aligned}
z &= 0.5(3)=1.5,\\
\hat{x} &= 2(1.5)=3,\\
\mathcal L_{\mathrm{rec}} &= \tfrac12(3-3)^2=0.
\end{aligned}
```

The exact reconstruction is due to the chosen weights, not a learned result.
For $x=4$, the same functions give $z=2$, $\hat{x}=4$, and zero loss as well.
This one-dimensional identity is deliberately trivial; useful autoencoders
compress high-dimensional data into a lower-dimensional space.

## 3. Variants and cautions

- A denoising autoencoder receives a corrupted input and reconstructs the
  clean target.
- A sparse autoencoder penalizes or constrains activation sparsity.
- A variational autoencoder instead learns a distribution over latent codes
  and regularizes it toward a prior. Its objective and sampling procedure are
  derived in [the VAE notes](vaes.md).

Reconstruction quality alone is not evidence that the latent space interpolates
well or that random latent samples resemble the training distribution.

## Reading list

- Hinton & Salakhutdinov, [*Reducing the Dimensionality of Data with Neural Networks*](https://doi.org/10.1126/science.1127647) (2006).
- Vincent et al., [*Extracting and Composing Robust Features with Denoising Autoencoders*](https://doi.org/10.1162/neco.2008.03-07-501) (2008).
