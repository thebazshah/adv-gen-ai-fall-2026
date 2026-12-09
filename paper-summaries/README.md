# Paper summaries

Detailed, intuition-first summaries of foundational papers. Each summary
explains the paper's main idea and mathematics, with small examples and an
equation reference. The Transformer, BERT, and ViT summaries also include
expanded exam questions; new summaries are listed without exam documents.

## Papers

- **1. [Attention Is All You Need](01-attention-is-all-you-need/) (2017)** —
  replace recurrence with an encoder-decoder Transformer.
  [64 exam questions](01-attention-is-all-you-need/exam-questions.md)
- **2. [BERT](02-bert/) (2018)** — pre-train a bidirectional Transformer
  encoder with masked language modelling and next sentence prediction.
  [64 exam questions](02-bert/exam-questions.md)
- **3. [Vision Transformer (ViT)](03-vit/) (2020)** — tokenize image patches
  and process them with a standard Transformer encoder.
  [58 exam questions](03-vit/exam-questions.md)
- **4. [GPT (GPT-1)](04-gpt/) (2018)** — generative pre-training followed by
  task-specific supervised fine-tuning.
- **5. [Generative Adversarial Nets (GANs)](05-gan/) (2014)** — learn a
  generator through competition with a discriminator.
- **6. [InstructGPT](06-instructgpt/) (2022)** — fine-tune language models
  using demonstrations, human preference rankings, and reinforcement learning.

## How the papers connect

```mermaid
flowchart TB
    GAN["GAN (2014)<br/>adversarial generator"]
    T["Transformer (2017)<br/>encoder-decoder"]
    GPT["GPT (2018)<br/>causal decoder"]
    B["BERT (2018)<br/>bidirectional encoder"]
    V["ViT (2020)<br/>image patches + encoder"]
    I["InstructGPT (2022)<br/>GPT + human feedback"]
    T --> GPT
    T --> B --> V
    GPT --> I
```

Suggested language-model reading path: Transformer → GPT and BERT → ViT →
InstructGPT. GANs are a separate generative-model family. To see computations
with real numbers, pair these summaries with:

* [`../transformer-pen-and-paper/`](../transformer-pen-and-paper/): every step of an encoder–decoder Transformer;
* [`../bert-pen-and-paper/`](../bert-pen-and-paper/): BERT's MLM and NSP tasks.
