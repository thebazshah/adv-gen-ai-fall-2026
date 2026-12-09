# Normalizing flows

## 1. Transform a simple density

A normalizing flow maps a simple random variable $z$ to data $x$ with an
invertible function $x=f_\theta(z)$. Invertibility lets us compute the
probability of $x$ by change of variables:

```math
p_X(x)
= p_Z(f_\theta^{-1}(x))
\left|\det\frac{\partial f_\theta^{-1}(x)}{\partial x}\right|.
```

Equivalently, writing $z=f_\theta^{-1}(x)$,

```math
\log p_X(x)
= \log p_Z(z)
- \log\left|\det\frac{\partial f_\theta(z)}{\partial z}\right|.
```

The determinant accounts for volume expansion or compression: stretching a
region spreads probability mass over a larger volume.

## 2. Derivation in one dimension

For an invertible scalar map $x=f(z)$, a small interval changes width by
$|dx/dz|$. The same probability mass must fit either coordinate system:

```math
p_X(x)\,|dx| = p_Z(z)\,|dz|.
```

Since $|dz|=|dx|/|dx/dz|$,

```math
p_X(x)=p_Z(z)\left|\frac{dz}{dx}\right|
=\frac{p_Z(z)}{|df/dz|}.
```

Taking logs yields $\log p_X(x)=\log p_Z(z)-\log|df/dz|$.

## 3. Worked affine flow

Let $z\sim\mathcal N(0,1)$ and transform it using $x=2z+1$. For observed
$x=3$, invert the map:

```math
z = \frac{x-1}{2} = 1.
```

The forward Jacobian is $dx/dz=2$, so

```math
\begin{aligned}
\log p_X(3)
&= \log p_Z(1)-\log 2\\
&= -\tfrac12\log(2\pi)-\tfrac12-\log 2\\
&\approx -2.1121.
\end{aligned}
```

The same calculation says $p_X(3)=p_Z(1)/2\approx0.12099$. The factor $1/2$
is required because the transformation doubles distances and halves density.

## 4. Why flow architecture matters

The change-of-variables formula is only useful if both inversion and the
Jacobian determinant are tractable. Real flows compose specially designed
invertible layers; coupling layers make the determinant triangular, while
autoregressive flows trade inversion speed against density-evaluation speed.
Exact density still does not guarantee perceptual sample quality.

## Reading list

- Dinh, Sohl-Dickstein & Bengio, [*Density Estimation using Real NVP*](https://arxiv.org/abs/1605.08803) (2016).
- Kingma & Dhariwal, [*Glow: Generative Flow with Invertible 1x1 Convolutions*](https://arxiv.org/abs/1807.03039) (2018).
- Papamakarios et al., [*Normalizing Flows for Probabilistic Modeling and Inference*](https://arxiv.org/abs/1912.02762) (2019).
