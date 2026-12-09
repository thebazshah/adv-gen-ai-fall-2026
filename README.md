# adv-gen-ai-fall-2026

> [!IMPORTANT]
> **Disclaimer**
>
> This repository was created in good faith to provide preparation material for the course. Despite care in preparing it, the worked examples, calculations, summaries and answers may contain mistakes or simplifications. **Please verify the calculations yourself** rather than treating them as authoritative.
>
> The summaries and question-and-answer documents are study aids, not substitutes for the original research papers. They cannot provide the depth of understanding that comes from reading the papers themselves, so please read the originals:
>
> - Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017)
> - Devlin et al., [*BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*](https://arxiv.org/abs/1810.04805) (2018)
> - Dosovitskiy et al., [*An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*](https://arxiv.org/abs/2010.11929) (2020)
> - Ho, Jain & Abbeel, [*Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239) (2020)
> - Kingma & Welling, [*Auto-Encoding Variational Bayes*](https://arxiv.org/abs/1312.6114) (2013)
> - Goodfellow et al., [*Generative Adversarial Nets*](https://arxiv.org/abs/1406.2661) (2014)
> - van den Oord et al., [*Conditional Image Generation with PixelCNN Decoders*](https://arxiv.org/abs/1606.05328) (2016)
> - Dinh, Sohl-Dickstein & Bengio, [*Density Estimation using Real NVP*](https://arxiv.org/abs/1605.08803) (2016)
> - Rombach et al., [*High-Resolution Image Synthesis with Latent Diffusion Models*](https://arxiv.org/abs/2112.10752) (2022)
> - Saharia et al., [*Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding*](https://arxiv.org/abs/2205.11487) (2022)
> - van den Oord et al., [*WaveNet: A Generative Model for Raw Audio*](https://arxiv.org/abs/1609.03499) (2016)
> - Brown et al., [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165) (2020)
> - Sanh et al., [*DistilBERT, a Distilled Version of BERT*](https://arxiv.org/abs/1910.01108) (2019)
> - Lewis et al., [*BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension*](https://arxiv.org/abs/1910.13461) (2019)
> - Ramesh et al., [*Zero-Shot Text-to-Image Generation*](https://arxiv.org/abs/2102.12092) (2021)
> - Kynkäänniemi et al., [*Improved Precision and Recall Metric for Assessing Generative Models*](https://arxiv.org/abs/1904.06991) (2019)
> - Lewis et al., [*Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*](https://arxiv.org/abs/2005.11401) (2020)
> - Hu et al., [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685) (2021)
> - Hinton, Vinyals & Dean, [*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531) (2015)

## Contents

- [`transformer-pen-and-paper/`](transformer-pen-and-paper/) — a fully worked, step-by-step numerical example of the encoder–decoder Transformer (embeddings, positional encoding, multi-head self-attention, Add & Norm, feed-forward, masked self-attention, cross-attention, output softmax, loss and inference) with a 5-token vocabulary and the sentence “Socrates was most prominent philosopher”.
- [`bert-pen-and-paper/`](bert-pen-and-paper/): step-by-step numerical examples of BERT's two pre-training tasks, [masked language modelling](bert-pen-and-paper/MLM.md) and [next sentence prediction](bert-pen-and-paper/NSP.md). Each goes from the input tokens through the embeddings, the encoder layer and the task head to the loss.
- [`paper-summaries/`](paper-summaries/): detailed, intuition-first summaries of [Attention Is All You Need](paper-summaries/01-attention-is-all-you-need/), [BERT](paper-summaries/02-bert/) and [ViT](paper-summaries/03-vit/), explaining the maths of each paper step by step, each with an exam-style question-and-answer document.
- [`diffusion/`](diffusion/): notes on the [forward and reverse process of diffusion models](diffusion/notes.md) with full derivations, and a [pen-and-paper example](diffusion/pen-and-paper.md) that noises a 2×2 image and generates a new one from pure noise.
- [`foundations/`](foundations/): probability, Bayesian reasoning, maximum likelihood, neural networks, backpropagation, and CNNs.
- [`latent-models/`](latent-models/): autoencoders and variational autoencoders, with worked examples.
- [`gan-families/`](gan-families/): GAN objectives and conditional, convolutional, translation, and style-based GANs.
- [`autoregressive-and-flow-models/`](autoregressive-and-flow-models/): likelihood-based image generation and normalizing flows.
- [`language-and-multimodal-models/`](language-and-multimodal-models/): DistilBERT, GPT-3, BART, and DALL-E.
- [`diffusion-extensions/`](diffusion-extensions/): latent diffusion, Stable Diffusion, and cascaded diffusion.
- [`audio-generation/`](audio-generation/): autoregressive audio generation with WaveNet and SampleRNN.
- [`few-shot-learning/`](few-shot-learning/): few-shot learning objectives and a worked prototypical-network example.
- [`model-evaluation/`](model-evaluation/): FID, BLEU, perplexity, CLIPScore, and evaluation cautions.
- [`prompt-engineering/`](prompt-engineering/): prompt design, in-context learning, and reasoning prompts.
- [`retrieval-augmented-generation/`](retrieval-augmented-generation/): text RAG and multimodal RAG.
- [`agentic-ai/`](agentic-ai/): tool use, planning, multi-agent patterns, and safety checks.
- [`efficient-fine-tuning/`](efficient-fine-tuning/): LoRA and parameter-efficient fine-tuning.
- [`knowledge-distillation/`](knowledge-distillation/): teacher-student training and distillation examples.
