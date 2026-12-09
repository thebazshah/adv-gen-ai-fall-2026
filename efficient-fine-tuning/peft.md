# Parameter-efficient fine-tuning

## 1. The shared idea

Parameter-efficient fine-tuning (PEFT) adapts a pretrained model while
training only a small subset of parameters or adding a small trainable
component. It can reduce optimizer memory and make it practical to maintain
task-specific adapters, but it does not eliminate the cost of running the
base model.

## 2. Common method families

- **Adapters:** insert small trainable bottleneck modules into Transformer
  layers while freezing most pretrained weights.
- **Prompt tuning:** learn continuous input embeddings prepended to the input.
- **Prefix tuning:** learn trainable vectors that condition attention layers.
- **LoRA:** learn low-rank updates to selected weight matrices; see
  [the LoRA derivation](lora.md).
- **IA3:** learn elementwise scaling vectors for selected activations.
- **Quantized adaptation:** reduce storage precision of the frozen base model
  and train adapters, as in QLoRA.

These approaches modify different parts of the computation graph. Results
depend on model, task, data, rank or prompt length, target modules, and
implementation.

## 3. Selection checklist

Decide which base model and layers are adaptable, whether adapters must be
switchable, available GPU memory, inference latency budget, and evaluation
data. Compare with full fine-tuning or a strong prompting baseline when
feasible. Track trainable parameter count, memory, throughput, and task
quality—not just the number of learned weights.

## Reading list

- Houlsby et al., [*Parameter-Efficient Transfer Learning for NLP*](https://arxiv.org/abs/1902.00751) (2019).
- Lester, Al-Rfou & Constant, [*The Power of Scale for Parameter-Efficient Prompt Tuning*](https://arxiv.org/abs/2104.08691) (2021).
- Li & Liang, [*Prefix-Tuning: Optimizing Continuous Prompts for Generation*](https://arxiv.org/abs/2101.00190) (2021).
- Liu et al., [*Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning*](https://arxiv.org/abs/2205.05638) (2022).
- Hu et al., [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685) (2021).
