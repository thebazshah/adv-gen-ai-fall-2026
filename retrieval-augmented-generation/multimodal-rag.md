# Multimodal RAG

## 1. Retrieve evidence beyond plain text

Multimodal RAG extends retrieval and grounding to assets such as images,
figures, audio, video, or structured documents. A common pattern is:

1. Preserve each asset with stable identity and descriptive metadata.
2. Create modality-appropriate representations, such as text and image
   embeddings, OCR text, captions, or video-frame summaries.
3. Retrieve candidate evidence using the query and modality-specific indexes.
4. Pass selected evidence to a model capable of consuming the relevant
   modalities, then connect answer claims to their sources.

Some systems use a shared text-image embedding space. If query vector $q$ and
asset vector $v$ are normalized, cosine similarity is simply their dot
product.

## 2. Tiny cross-modal ranking example

Let a normalized text-query embedding be $q=[1,0]$. Two normalized image
embeddings are $v_1=[0.8,0.6]$ and $v_2=[0.6,0.8]$. Their similarities are

```math
\begin{aligned}
\operatorname{sim}(q,v_1)&=(1)(0.8)+(0)(0.6)=0.8,\\
\operatorname{sim}(q,v_2)&=(1)(0.6)+(0)(0.8)=0.6.
\end{aligned}
```

The first asset ranks higher for this representation. Similarity is a
retrieval score, not a probability that the image proves an answer.

## 3. Ground answers in the original evidence

An OCR transcript or generated caption is a derived representation and may
omit details. For high-stakes answers, preserve and expose the source image,
page, frame, or timestamp alongside the text extraction. Measure retrieval
quality for each modality, not only end-to-end response quality.

## 4. Failure modes

Embedding mismatch, OCR errors, poor frame sampling, inaccessible assets, and
incorrect metadata can all break retrieval. A fluent response can hide these
failures. Keep modality-specific provenance and allow the system to say that
the evidence is insufficient.

## Reading list

- Chen et al., [*MuRAG: Multimodal Retrieval-Augmented Generator for Open Question Answering over Images and Text*](https://arxiv.org/abs/2210.02928) (2022).
- Radford et al., [*Learning Transferable Visual Models From Natural Language Supervision*](https://arxiv.org/abs/2103.00020) (2021).
- Lewis et al., [*Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*](https://arxiv.org/abs/2005.11401) (2020).
