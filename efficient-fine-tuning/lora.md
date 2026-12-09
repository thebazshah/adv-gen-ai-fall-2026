# Low-Rank Adaptation (LoRA)

## 1. Freeze the large matrix; learn a small update

Full fine-tuning changes every entry of a weight matrix $W_0$. LoRA freezes
$W_0$ and represents the learned update as a low-rank product:

```math
W = W_0 + \Delta W,
\qquad
\Delta W = \frac{\alpha}{r}BA.
```

For $W_0\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$,
$A\in\mathbb R^{r\times d_{\mathrm{in}}}$ and
$B\in\mathbb R^{d_{\mathrm{out}}\times r}$. If rank $r$ is small, trainable
parameters fall from $d_{\mathrm{out}}d_{\mathrm{in}}$ to approximately
$r(d_{\mathrm{in}}+d_{\mathrm{out}})$ for that matrix.

## 2. Worked rank-one update

Choose a 2-by-2 frozen matrix, rank $r=1$, and scale $\alpha=2$:

```math
W_0=\begin{bmatrix}1&0\\0&1\end{bmatrix},
\quad
A=\begin{bmatrix}1&0\end{bmatrix},
\quad
B=\begin{bmatrix}0\\1\end{bmatrix}.
```

Multiply the factors:

```math
BA =
\begin{bmatrix}0\\1\end{bmatrix}
\begin{bmatrix}1&0\end{bmatrix}
=
\begin{bmatrix}0&0\\1&0\end{bmatrix}.
```

Since $\alpha/r=2$,

```math
\Delta W=
\begin{bmatrix}0&0\\2&0\end{bmatrix},
\qquad
W=
\begin{bmatrix}1&0\\2&1\end{bmatrix}.
```

For input $x=[3,4]^\top$, the frozen output is
$W_0x=[3,4]^\top$ and the update is
$\Delta Wx=[0,6]^\top$. The adapted output is $Wx=[3,10]^\top$.
This hand-picked rank-one update illustrates the shapes and arithmetic; it is
not a trained adapter.

## 3. Training and deployment

Backpropagation updates $A$ and $B$ while the base weight remains frozen.
Adapters can be saved separately and combined with the base model at
inference; exact merging and quantization behavior depends on the
implementation. Low rank is an efficiency constraint, so it may not represent
every useful task update.

## Reading list

- Hu et al., [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685) (2021).
- Dettmers et al., [*QLoRA: Efficient Finetuning of Quantized LLMs*](https://arxiv.org/abs/2305.14314) (2023).
