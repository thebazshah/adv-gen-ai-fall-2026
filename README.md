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
> - Radford et al., [*Improving Language Understanding by Generative Pre-Training*](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) (2018)
> - Goodfellow et al., [*Generative Adversarial Nets*](https://arxiv.org/abs/1406.2661) (2014)
> - Ouyang et al., [*Training Language Models to Follow Instructions with Human Feedback*](https://arxiv.org/abs/2203.02155) (2022)

## Contents in course-outline order

### Week 1 — Probability, machine learning, and neural-network foundations

- [Probability, Bayesian learning, and maximum likelihood](foundations/probability-and-likelihood.md)
- [Artificial neural networks and backpropagation](foundations/neural-networks-and-cnns.md)

### Week 2 — Neural networks and CNNs

- [Neural networks and CNNs](foundations/neural-networks-and-cnns.md)

### Week 3 — Latent-variable models, autoencoders, and VAEs

- [Autoencoders and variational autoencoders](latent-models/)
- [Autoencoder pen-and-paper example](latent-models/autoencoders-pen-and-paper.md)
- [VAE pen-and-paper example](latent-models/vae-pen-and-paper.md)

### Week 4 — GANs and DCGAN

- [GAN objective and convolutional GAN families](gan-families/)

### Week 5 — Conditional GANs, CycleGAN, and StyleGAN

- [Conditional and image-translation GANs, BigGAN, and StyleGAN2](gan-families/gan-families.md)

### Week 6 — Sessional I

### Week 7 — Transformer and language models; positional encoding and attention

- [Worked encoder–decoder Transformer](transformer-pen-and-paper/)
- [Attention Is All You Need summary](paper-summaries/01-attention-is-all-you-need/)

### Week 8 — Self-attention, Transformers, and Vision Transformers

- [Transformer worked example](transformer-pen-and-paper/)
- [Vision Transformer summary and exam questions](paper-summaries/03-vit/)

### Week 9 — Diffusion, latent diffusion, and cascaded diffusion

- [DDPM notes and pen-and-paper example](diffusion/)
- [Latent diffusion, Stable Diffusion, and cascaded diffusion](diffusion-extensions/)

### Week 10 — Language modelling, BERT training, and DistilBERT

- [BERT MLM and NSP worked examples](bert-pen-and-paper/)
- [BERT paper summary and exam questions](paper-summaries/02-bert/)
- [DistilBERT notes](language-and-multimodal-models/language-models.md)

### Week 11 — GPT-3, BERT, BART, and DALL-E

- [GPT-3, BERT, and BART](language-and-multimodal-models/language-models.md)
- [GPT (GPT-1) paper summary](paper-summaries/04-gpt/)
- [DALL-E and text-to-image generation](language-and-multimodal-models/dalle.md)
- [BERT worked examples and paper summary](bert-pen-and-paper/)

### Week 12 — Sessional II

### Week 13 — Prompt engineering and retrieval-augmented generation

- [Prompt engineering](prompt-engineering/)
- [Text RAG](retrieval-augmented-generation/text-rag.md)

### Week 14 — Multimodal RAG and agentic AI

- [Multimodal RAG](retrieval-augmented-generation/multimodal-rag.md)
- [Agentic AI and tool-using systems](agentic-ai/)

### Week 15 — LLM fine-tuning, LoRA, PEFT, and knowledge distillation

- [LoRA and parameter-efficient fine-tuning](efficient-fine-tuning/)
- [Knowledge distillation](knowledge-distillation/)

### Week 16 — Project presentations and evaluation

- [Generative-model evaluation: FID, BLEU, perplexity, and CLIPScore](model-evaluation/)

## Additional topics in the course description and learning outcomes

These are included in the syllabus description or CLOs but are not assigned a
separate week in the weekly schedule above.

- [Autoregressive image generation and normalizing flows](autoregressive-and-flow-models/)
- [Audio generation with WaveNet and SampleRNN](audio-generation/)
- [Few-shot learning](few-shot-learning/)
