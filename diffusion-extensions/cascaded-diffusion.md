# Cascaded diffusion models

## 1. Generate coarse first, refine later

A cascade separates high-resolution generation into conditional stages. A
base model creates a low-resolution image; one or more super-resolution
diffusion models add detail conditioned on the preceding image. By the
probability chain rule, the overall model can be written

```math
p(x_{\mathrm{high}}\mid c)
= p(x_{\mathrm{low}}\mid c)
  p(x_{\mathrm{high}}\mid x_{\mathrm{low}},c).
```

For multiple stages, add one conditional factor per resolution. Each
diffusion stage learns to denoise at its own scale; conditioning tells the
refiner which coarse structure to preserve. To obtain the high-resolution
marginal, sum over possible intermediate low-resolution images:

```math
p(x_{\mathrm{high}}\mid c)
= \sum_{x_{\mathrm{low}}}
  p(x_{\mathrm{low}}\mid c)\,
  p(x_{\mathrm{high}}\mid x_{\mathrm{low}},c).
```

## 2. A tiny cascade example

Suppose a low-resolution stage selects a coarse class layout $L$ with
$p(L\mid c)=0.8$. Given that layout, a high-resolution detail configuration
$H$ has $p(H\mid L,c)=0.75$. The joint conditional probability is

```math
p(L,H\mid c)=(0.8)(0.75)=0.60.
```

If the detail stage instead assigned probability 0.25, the joint would be
0.20. The chain rule exposes where uncertainty enters, but real diffusion
stages sample continuous images and do not enumerate two layouts.

## 3. Trade-offs

Cascades can improve high-resolution quality by assigning different models
to different spatial scales. They also require multiple sampling stages,
consume more inference compute, and can propagate errors from the base image.
The quality of an upsampler should not be judged solely by whether its output
looks sharp: it must preserve the intended content as well.

## Reading list

- Ho et al., [*Cascaded Diffusion Models for High Fidelity Image Generation*](https://arxiv.org/abs/2106.15282) (2021).
- Saharia et al., [*Image Super-Resolution via Iterative Refinement*](https://arxiv.org/abs/2104.07636) (2021).
