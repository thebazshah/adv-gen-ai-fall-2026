# SampleRNN

## 1. A hierarchy across time scales

SampleRNN is an autoregressive recurrent model organized into tiers. Higher
tiers process coarser frames and summarize longer context; lower tiers
condition predictions closer to individual audio samples. The final output
distribution predicts the next quantized sample from the tier states and
previous samples.

For quantized audio symbols $x_t$, the shared autoregressive factorization is

```math
p(x_{1:T}) = \prod_{t=1}^{T}p(x_t\mid x_{<t}).
```

The hierarchy changes how the context is computed, not the chain rule.

## 2. Small two-step illustration

Consider a binary audio alphabet and a toy top-tier state $h=1$. Suppose the
sample head gives $p(x_t=1\mid h)=0.7$ and therefore
$p(x_t=0\mid h)=0.3$. For observed symbols (1, 0), if the second-step state
changes to $h'=0$ and then $p(x_2=0\mid h')=0.8$, the sequence probability is

```math
p(1,0)=(0.7)(0.8)=0.56.
```

The state values and probabilities are illustrative, not parameters or a
numerical result reported in the paper. A real model computes each tier state
from learned recurrent networks and frame histories.

## 3. Why multiple tiers?

Slow-changing structure—such as broad spectral or rhythmic context—can be
carried by a slower tier. A faster tier then models local waveform detail.
This division can be more efficient than asking one recurrent state to
represent all time scales, though autoregressive sampling remains sequential.

## Reading list

- Mehri et al., [*SampleRNN: An Unconditional End-to-End Neural Audio Generation Model*](https://arxiv.org/abs/1612.07837) (2016).
- van den Oord et al., [*WaveNet: A Generative Model for Raw Audio*](https://arxiv.org/abs/1609.03499) (2016).
