# Important GAN families

GAN variants keep the adversarial generator/discriminator idea but change the
conditioning, architecture, objective, or data assumptions.

## 1. DCGAN: convolutional image models

Deep Convolutional GANs use convolutional layers in the discriminator and
upsampling/convolutional layers in the generator. The key contribution is a
set of architectural practices that made convolutional GAN training more
stable and learned useful image representations. Convolution is a strong
image-specific inductive bias; it is not itself a guarantee of stable
optimization.

## 2. Conditional GANs and paired translation

To condition on class or input $c$, provide it to both networks:

```math
G(z,c),\qquad D(x,c).
```

For image translation, $c$ may be a source image. Pix2Pix learns from paired
examples $(x,y)$, such as a label map paired with its photograph. A typical
objective combines an adversarial term with an $L_1$ reconstruction penalty:

```math
\mathcal L
= \mathcal L_{\mathrm{adv}}
+ \lambda\,\mathbb E_{x,y}\|y-G(x)\|_1.
```

The adversarial term favors realistic outputs; the paired term encourages
alignment with the known target.

### Tiny paired-loss example

Let a two-pixel target be $y=[1,3]$ and generator output be $\hat y=[2,2]$.
Then

```math
\|y-\hat y\|_1 = |1-2|+|3-2|=2.
```

If $\lambda=10$, the reconstruction contribution is $20$, before adding the
adversarial term. This illustrates the arithmetic only; it does not reproduce
Pix2Pix training.

## 3. Unpaired translation: CycleGAN

When paired examples are unavailable, CycleGAN learns mappings $G:X\to Y$ and
$F:Y\to X$. Adversarial losses ask translated images to look like the target
domain. Cycle consistency asks the round trip to recover the input:

```math
\mathcal L_{\mathrm{cyc}}
= \mathbb E_{x\sim X}\|F(G(x))-x\|_1
+ \mathbb E_{y\sim Y}\|G(F(y))-y\|_1.
```

For scalar toy values, if $x=2$, $G(x)=5$, and $F(5)=1.5$, the forward cycle
error is $|1.5-2|=0.5$. Cycle consistency discourages arbitrary mappings, but
does not ensure semantic correctness or a unique correspondence.

## 4. BigGAN and StyleGAN2

- **BigGAN** scales class-conditional GAN training with large batches,
  class conditioning, and architectural/optimization choices. It illustrates
  how compute and scale can improve fidelity while making training expensive.
- **StyleGAN2** maps a latent code into intermediate style vectors that
  modulate synthesis layers. It revises normalization and regularization
  choices to reduce visible artifacts. The style pathway offers more
  controllable variation, not a guarantee of disentangled controls.

## 5. Comparison checklist

When comparing GANs, ask what is conditioned on, whether pairs are available,
what loss constrains content, how the discriminator is regularized, and how
fidelity and diversity are measured. Pix2Pix, CycleGAN, BigGAN, and StyleGAN2
solve related but not identical tasks.

## Reading list

- Radford, Metz & Chintala, [*Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks*](https://arxiv.org/abs/1511.06434) (2015).
- Mirza & Osindero, [*Conditional Generative Adversarial Nets*](https://arxiv.org/abs/1411.1784) (2014).
- Brock, Donahue & Simonyan, [*Large Scale GAN Training for High Fidelity Natural Image Synthesis*](https://arxiv.org/abs/1809.11096) (2018).
- Isola et al., [*Image-to-Image Translation with Conditional Adversarial Networks*](https://arxiv.org/abs/1611.07004) (2017).
- Zhu et al., [*Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks*](https://arxiv.org/abs/1703.10593) (2017).
- Karras et al., [*Analyzing and Improving the Image Quality of StyleGAN*](https://arxiv.org/abs/1912.04958) (2020).
