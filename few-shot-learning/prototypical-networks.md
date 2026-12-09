# Episodic learning and prototypical networks

## 1. Learn from a few labeled examples

In an episode, a learner receives a small labeled support set and must predict
labels for separate query examples. A prototypical network embeds each example
with $f_\phi(x)$ and represents each class by the mean of its support
embeddings:

```math
c_k = \frac{1}{|S_k|}\sum_{(x_i,y_i)\in S_k} f_\phi(x_i).
```

It scores a query by distance to each prototype, then converts negative
distances to probabilities:

```math
p(y=k\mid x)
= \frac{\exp(-d(f_\phi(x),c_k))}
       {\sum_j\exp(-d(f_\phi(x),c_j))}.
```

Training on many episodes teaches the embedding to make within-class examples
cluster and different classes separate.

## 2. Worked two-dimensional episode

Let the embedding be the identity. Class A support points are $(0,0)$ and
$(2,0)$; class B points are $(0,3)$ and $(2,3)$. Their prototypes are

```math
c_A = \left(\frac{0+2}{2},\frac{0+0}{2}\right)=(1,0),
\qquad
c_B = (1,3).
```

For query $q=(1,2)$, squared Euclidean distances are

```math
d_A=(1-1)^2+(2-0)^2=4,
\qquad
d_B=(1-1)^2+(2-3)^2=1.
```

Using negative squared distance as the logit:

```math
\begin{aligned}
p(A\mid q)
&= \frac{e^{-4}}{e^{-4}+e^{-1}}
\approx 0.0474,\\
p(B\mid q)
&= \frac{e^{-1}}{e^{-4}+e^{-1}}
\approx 0.9526.
\end{aligned}
```

The query is closer to B's prototype and receives higher probability. A
different distance scale or learned embedding changes these values.

## 3. Relation to language-model few-shot prompting

GPT-style in-context learning also uses a few demonstrations, but it does not
compute class prototypes explicitly. The prompt conditions next-token
generation; the model's parameters remain fixed. The shared idea is learning
to adapt from limited examples, not an identical algorithm.

## 4. Limitations

Few-shot success depends on whether support examples represent the query task,
whether the embedding geometry is appropriate, and how episodes are sampled.
Performance on a small benchmark does not establish robust adaptation to
distribution shift.

## Reading list

- Snell, Swersky & Zemel, [*Prototypical Networks for Few-shot Learning*](https://arxiv.org/abs/1703.05175) (2017).
- Vinyals et al., [*Matching Networks for One Shot Learning*](https://arxiv.org/abs/1606.04080) (2016).
