# Teacher-student knowledge distillation

## 1. Learn from softened outputs

A teacher predicts a distribution over classes or tokens. A smaller student is
trained to imitate that distribution as well as (optionally) the ground-truth
labels. For logits $s_i$, temperature $T$ defines

```math
p_i^{(T)}
= \frac{\exp(s_i/T)}{\sum_j\exp(s_j/T)}.
```

Higher temperature makes the distribution softer and reveals relative
probabilities for non-top classes. A common objective is

```math
\mathcal L
= (1-\lambda)\mathcal L_{\mathrm{label}}
+ \lambda T^2
  \mathrm{KL}\!\left(p_{\mathrm{teacher}}^{(T)}
  \,\|\,p_{\mathrm{student}}^{(T)}\right).
```

The label term anchors the student to observed targets; the teacher term
transfers the teacher's output structure. Distillation recipes vary: some
also match hidden states, attention maps, or intermediate features.

## 2. Derive the softmax probabilities

With logits $s=[2,0]$ and temperature $T=1$, the teacher probabilities are

```math
\begin{aligned}
p_1 &= \frac{e^2}{e^2+e^0}
     = \frac{7.3891}{8.3891}\approx0.8808,\\
p_2 &= \frac{e^0}{e^2+e^0}
     = \frac{1}{8.3891}\approx0.1192.
\end{aligned}
```

For student logits $[1,0]$:

```math
q_1=\frac{e}{e+1}\approx0.7311,
\qquad
q_2=\frac{1}{e+1}\approx0.2689.
```

The student favors the correct top class but is less confident. Its
teacher-to-student KL is

```math
\begin{aligned}
\mathrm{KL}(p\|q)
&=0.8808\log\frac{0.8808}{0.7311}
 +0.1192\log\frac{0.1192}{0.2689}\\
&\approx0.0669.
\end{aligned}
```

The calculation quantifies distribution mismatch. It does not show that the
student will match the teacher on unseen inputs.

## 3. Why temperature and labels both matter

At very low temperature, the teacher distribution approaches a one-hot
prediction and conveys little information about alternative classes. At
higher temperature, smaller probabilities become visible, but overly soft
targets may be uninformative. Ground-truth labels can correct teacher errors;
the mixture weight $\lambda$ sets the balance.

## 4. Distillation is not automatically compression in every sense

A smaller student may reduce memory or inference cost, but its actual latency
depends on hardware and kernel support. Evaluate the student independently
for quality, robustness, calibration, and deployment cost. A student can
inherit teacher biases or lose capabilities not represented in the transfer
data.

## Reading list

- Hinton, Vinyals & Dean, [*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531) (2015).
- Sanh et al., [*DistilBERT, a Distilled Version of BERT*](https://arxiv.org/abs/1910.01108) (2019).
- Jiao et al., [*TinyBERT: Distilling BERT for Natural Language Understanding*](https://arxiv.org/abs/1909.10351) (2019).
