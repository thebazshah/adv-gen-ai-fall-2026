# DALL-E and text-to-image generation

## 1. Represent both modalities as sequences

The first DALL-E system paired a text representation with a discrete image
representation produced by a learned image tokenizer. A Transformer modeled
the joint sequence of text and image tokens. At a high level, it learns

```math
p(\text{image tokens}\mid\text{text tokens}).
```

Generation samples image tokens conditioned on text and decodes those tokens
back to pixels. Discretization makes an image compatible with token modeling,
but compression may discard detail and long token sequences are expensive.

### Tiny conditional sequence example

Suppose a prompt maps to a two-token image code, and the model predicts
$p(c_1=A\mid\text{text})=0.8$ and
$p(c_2=B\mid\text{text},c_1=A)=0.6$. The probability of code A,B is

```math
p(A,B\mid\text{text})=(0.8)(0.6)=0.48.
```

Its negative log-probability is $-\log(0.48)\approx0.7340$. Real image
tokenizers have many codes and models generate long sequences; this tiny
example only shows conditional factorization.

## 2. Later text-to-image systems

The DALL-E 2 paper explores a different pipeline: CLIP maps text and images
into aligned representations; a prior predicts an image embedding from text,
and a diffusion decoder turns that representation into an image. This
separates semantic alignment from pixel synthesis.

Modern text-to-image systems use different combinations of tokenizers,
diffusion, text encoders, and conditioning. Do not treat “DALL-E” as one
unchanged architecture across papers or product generations.

## 3. Evaluation and limitations

Text-image similarity does not fully measure visual quality, compositional
correctness, diversity, or safety. A model may render salient nouns while
misplacing attributes or relations. Training data may also contain biases and
copyrighted material; generated outputs need evaluation appropriate to their
use.

## Reading list

- Ramesh et al., [*Zero-Shot Text-to-Image Generation*](https://arxiv.org/abs/2102.12092) (2021).
- Ramesh et al., [*Hierarchical Text-Conditional Image Generation with CLIP Latents*](https://arxiv.org/abs/2204.06125) (2022).
- Radford et al., [*Learning Transferable Visual Models From Natural Language Supervision*](https://arxiv.org/abs/2103.00020) (2021).
