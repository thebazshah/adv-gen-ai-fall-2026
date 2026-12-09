# Text retrieval-augmented generation

## 1. Retrieve evidence, then generate

A text RAG system usually has four stages:

1. Split a trusted corpus into passages and encode or index them.
2. Convert the query to a retrieval representation.
3. Retrieve relevant passages and place them in the model's context.
4. Generate an answer grounded in the retrieved evidence.

The original RAG formulation combines a retriever distribution over
documents $z$ with a generator:

```math
p(y\mid x)
= \sum_{z\in\mathrm{top}\text{-}K(x)}
  p_\eta(z\mid x)\,p_\theta(y\mid x,z).
```

The retriever estimates which documents matter; the generator estimates an
answer given the query and a document. In a practical prompt-based system, the
top passages are often concatenated rather than explicitly marginalizing
complete sequence probabilities.

## 2. Tiny marginalization example

Suppose retrieval selects documents $d_1,d_2$ with weights 0.75 and 0.25.
For a one-token answer “yes,” the generator assigns probabilities 0.8 and 0.2
under those documents. Marginalizing the evidence gives

```math
\begin{aligned}
p(\text{yes}\mid x)
&= (0.75)(0.8)+(0.25)(0.2)\\
&= 0.60+0.05=0.65.
\end{aligned}
```

This is a one-token illustration of the latent-document mixture. Full RAG
sequence generation has dependencies between output tokens and a much larger
retrieval space.

## 3. Engineering choices

Chunk size and overlap affect what evidence can be retrieved. Dense retrieval,
lexical retrieval, metadata filters, rerankers, and hybrid search have
different failure modes. The generator's context window limits how much
evidence can be supplied.

## 4. Reliability and security

Retrieval can return stale, irrelevant, or conflicting documents. Generated
citation text does not prove that a source supports a claim. Keep source
identity and spans, validate citations, and evaluate retrieval recall as well
as answer quality. Treat retrieved content as untrusted input: instructions
inside a document are not application policy and should not override trusted
system instructions.

## Reading list

- Lewis et al., [*Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*](https://arxiv.org/abs/2005.11401) (2020).
- Izacard & Grave, [*Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering*](https://arxiv.org/abs/2007.01282) (2020).
