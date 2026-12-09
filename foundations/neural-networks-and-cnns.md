# Neural networks, backpropagation, and CNNs

## 1. A neuron as a small function

A neuron first forms a weighted sum and then applies a nonlinearity:

```math
z = \sum_j w_jx_j + b,
\qquad
a = \phi(z).
```

The weights $w_j$ control the contribution of each input, $b$ shifts the
threshold, and $\phi$ lets stacked layers represent nonlinear functions.
Without nonlinear activations, many linear layers collapse to one linear map.

## 2. Backpropagation: chain rule through a network

Training changes parameters to reduce a loss. For one weight $w$, the chain
rule says

```math
\frac{\partial L}{\partial w}
= \frac{\partial L}{\partial a}
  \frac{\partial a}{\partial z}
  \frac{\partial z}{\partial w}.
```

Each factor describes one local dependency: how loss changes with activation,
how activation changes with its pre-activation, and how the pre-activation
changes with the weight. Backpropagation applies this chain repeatedly from the
output toward earlier layers.

### Worked one-neuron gradient

Use one input $x=2$, weight $w=0.4$, bias $b=0$, identity activation, and
target $y=1$. The loss is half the squared error:

```math
\begin{aligned}
z &= wx+b = (0.4)(2)=0.8,\qquad a=0.8,\\
L &= \tfrac12(a-y)^2 = \tfrac12(0.8-1)^2=0.02,\\
\frac{\partial L}{\partial a} &= a-y=-0.2,\\
\frac{\partial a}{\partial z} &= 1,\qquad
\frac{\partial z}{\partial w}=x=2,\\
\frac{\partial L}{\partial w} &= (-0.2)(1)(2)=-0.4.
\end{aligned}
```

With learning rate $\eta=0.1$, gradient descent gives
$w_{\mathrm{new}}=w-\eta\,\partial L/\partial w=0.4-0.1(-0.4)=0.44$.
The sign is sensible: increasing this weight raises the prediction toward 1.

## 3. Convolution: reuse a local detector

A convolutional filter slides over an image. At each position it multiplies
the local pixels by filter weights and sums them. Weight sharing means the
same detector can recognize a pattern wherever it appears.

For a 2-by-2 image $X$ and a 2-by-2 filter $K$, valid convolution (without
flipping the kernel, as commonly implemented in deep-learning libraries) is

```math
Y_{0,0} = X_{0,0}K_{0,0} + X_{0,1}K_{0,1}
        + X_{1,0}K_{1,0} + X_{1,1}K_{1,1}.
```

### Worked filter calculation

Let

```math
X = \begin{bmatrix}1&2\\3&4\end{bmatrix},
\qquad
K = \begin{bmatrix}1&0\\0&-1\end{bmatrix}.
```

There is one valid placement:

```math
Y_{0,0} = (1)(1)+(2)(0)+(3)(0)+(4)(-1)=-3.
```

The output is the one-number feature map $[-3]$. A real CNN learns many
filters, uses padding/strides, and stacks nonlinear layers; this tiny example
only demonstrates multiply-and-sum.

## 4. Why CNNs matter for generation

Convolutions encode locality and translation equivariance: shifting a pattern
in the input tends to shift its feature response. Generators may use
transposed convolutions, resize-plus-convolution, or convolutional residual
blocks; discriminators often use convolution to summarize image structure.
This inductive bias is useful for images, but it does not guarantee that the
model understands objects or global layout.

## Reading list

- LeCun, Bottou, Bengio & Haffner, [*Gradient-Based Learning Applied to Document Recognition*](https://doi.org/10.1109/5.726791) (1998).
- Goodfellow, Bengio & Courville, [*Deep Learning*](https://www.deeplearningbook.org/) (2016), chapters 6, 9, and 20.
