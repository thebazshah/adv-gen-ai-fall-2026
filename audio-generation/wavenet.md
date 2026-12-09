# WaveNet

## 1. Predict one audio sample at a time

WaveNet models quantized audio samples autoregressively:

```math
p(x_1,\ldots,x_T)
= \prod_{t=1}^{T}p(x_t\mid x_1,\ldots,x_{t-1}).
```

Past samples condition the next sample; future samples are hidden by causal
convolutions. Dilations let a stack of filters cover long histories without
requiring one layer per time step. A gated activation combines filter outputs,
often written as

```math
h = \tanh(W_f * x)\odot \sigma(W_g * x).
```

Here $*$ is a causal convolution and $\odot$ is elementwise multiplication.
The gate controls how much of each filtered feature passes forward.

## 2. Receptive-field calculation

For kernel width $k$ and dilation rates $d_1,\ldots,d_L$, a simple stack has
receptive-field width

```math
R = 1 + (k-1)\sum_{\ell=1}^{L}d_\ell.
```

With width $k=2$ and dilations 1, 2, and 4:

```math
R = 1+(2-1)(1+2+4)=8.
```

So the top layer can depend on the current position and seven earlier
positions. Repeated dilation schedules extend the field; this formula assumes
the basic no-stride stack.

## 3. Tiny autoregressive audio example

Assume a toy quantizer has symbols {0, 1}. The model predicts
$p(x_1=1)=0.6$ and, after observing $x_1=1$, predicts
$p(x_2=0\mid x_1=1)=0.75$. The sequence (1, 0) has probability

```math
p(1,0)=(0.6)(0.75)=0.45.
```

At synthesis, the first symbol is sampled, then fed back to predict the
second. Real audio uses far more quantization levels and many thousands of
samples per second, making sequential generation computationally demanding.

## 4. Practical limits

WaveNet demonstrated high-quality raw-audio modeling and conditional speech
generation. The sample-level factorization is expressive but costly to sample.
Audio quality, speaker identity, intelligibility, and diversity are distinct
evaluation questions.

## Reading list

- van den Oord et al., [*WaveNet: A Generative Model for Raw Audio*](https://arxiv.org/abs/1609.03499) (2016).
