# Tiny Qwen3

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C) ![Transformers](https://img.shields.io/badge/Transformers-4.57.3-FFD21E) ![Status](https://img.shields.io/badge/Status-Experimental-lightgrey)

Resource-conscious language model pretraining and reasoning post-training experiments using Qwen3 architectures on a single NVIDIA Tesla T4 GPU per run (even when two GPUs are visible).

This repository contains two independent notebook-based experiments: training a compact Qwen3 model from random initialization, and adapting the pretrained Qwen3-0.6B-Base model to mathematical reasoning through supervised fine-tuning (SFT) and group relative policy optimization (GRPO).

## Experiments

| Notebook | Model | Dataset | Training method |
| --- | --- | --- | --- |
| [Tiny Qwen3 pretraining](notebooks/pretrain_tiny_qwen3.ipynb) | 113.1M parameters | FineWeb-Edu | Causal LM pretraining from scratch |
| [Qwen3 reasoning post-training](notebooks/qwen3_sft_grpo_gsm8k.ipynb) | Qwen3-0.6B-Base | GSM8K | LoRA SFT followed by GRPO |

**Note:** The post-training experiment starts from the official pretrained Qwen3-0.6B-Base checkpoint, not from the 113M model trained in the first notebook.

## 1. Pretraining a 113M Qwen3 model

A compact model initialized using `Qwen3Config`, with the Qwen3-0.6B tokenizer and tied input/output embeddings. The training loop implements mixed-precision causal language modeling, gradient accumulation, cosine learning-rate decay, validation loss monitoring, text sampling and checkpoint/resume support.

| Configuration | Value |
| --- | --- |
| Total parameters | 113.1M |
| Non-embedding parameters | 35.4M |
| Hidden size | 512 |
| Transformer layers | 12 |
| Attention heads / KV heads | 8 / 4 |
| FFN intermediate size | 1,408 |
| Context length | 1,024 |
| Prepared training / validation tokens | 500M / 2M |
| Planned training token budget | 500M |
| Effective tokens per optimizer step | 65,536 |
| Peak learning rate | 6e-4 |
| Optimizer | AdamW |
| Precision | FP16 mixed precision |

Dataset: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), `sample-10BT` subset, streamed and tokenized into memory-mapped binary files. Training batches sample random contiguous token windows.

## 2. Mathematical reasoning with SFT and GRPO

The second experiment uses [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) and [GSM8K](https://huggingface.co/datasets/openai/gsm8k).



- **SFT:** answer-only cross-entropy, LoRA rank 32, three epochs, effective batch size 16.
- **GRPO:** a manually implemented rollout and policy update loop (without TRL), group-normalized binary rewards, asymmetric PPO-style clipping and KL regularization against the merged SFT reference model.
- **Memory efficiency:** LoRA rank 16 for GRPO, FP16 autocast, gradient checkpointing during GRPO and micro-batched log-probability computation.
- **Evaluation:** greedy generation with numeric answer extraction; periodic evaluation on the first 300 GSM8K test examples and planned final evaluation on all 1,319 test examples.

| GRPO configuration | Value |
| --- | --- |
| Questions per rollout | 8 |
| Completions per question | 8 |
| Maximum generated tokens | 300 |
| Learning rate | 1e-5 |
| KL coefficient | 0.04 |
| Lower / upper clipping thresholds | 0.20 / 0.28 |
| Maximum rollout steps | 150 |

The reward requires a correct numeric answer. Evaluation additionally accepts a fallback numeric extraction, so reward and evaluation accuracy are not identical metrics.


## Quick start

1. Download or clone this repository after publishing it to GitHub.
2. Open [Kaggle Notebooks](https://www.kaggle.com/code), create a GPU notebook, and import the desired `.ipynb` file from `notebooks/`. Enable Internet and a CUDA GPU accelerator. No published Kaggle notebook links are available yet.
3. Run the setup cell and restart the kernel if the environment reports stale imports. Run the environment-check cell and remaining cells in order. The notebooks use `/kaggle/working` for generated files and `/kaggle/input` for optional pretraining data/checkpoints.
4. Persist the output directory between sessions. Pretraining supports checkpoint/resume; GRPO adapter snapshots do not restore optimizer state. Only use trusted checkpoints because pretraining deserializes a pickle-based checkpoint.

The pretraining binaries alone occupy approximately 2 GB (uint32); allow additional storage for checkpoints and models. Full training may span multiple GPU sessions. The GRPO time limit excludes SFT, and available VRAM may require smaller batches. No model weights or datasets are included in this repository.

### Dependencies

Use Python 3.10+ and a CUDA-enabled PyTorch 2.5+ build appropriate for your GPU runtime. Keep the existing CUDA PyTorch installation on Kaggle. In a separate environment, install the matching PyTorch build first, then:

```bash
python -m pip install -r requirements.txt
```

The pinned package versions are a proposed reproducibility environment, not the recovered versions of the historical run. The revised notebooks have been statically checked but this dependency combination and GPU training have not been executed end to end. Runtime package versions are printed in both notebooks. Dataset/model revisions are not pinned, and CUDA kernels and resumed random sampling may be nondeterministic.


## Repository structure

```text
.
├── README.md
├── requirements.txt
├── notebooks/
│   ├── pretrain_tiny_qwen3.ipynb
│   └── qwen3_sft_grpo_gsm8k.ipynb
```

## Static validation

```bash
python scripts/validate_notebooks.py
```

This checks Python syntax (excluding notebook shell and magic commands), notebook structure, and that no stale execution outputs are embedded. It is not a GPU execution test. A GitHub Actions workflow runs this check on pushes and pull requests.

## References and attribution

- [Qwen3 technical report](https://arxiv.org/abs/2505.09388)
- [Official Qwen3-0.6B-Base model card](https://huggingface.co/Qwen/Qwen3-0.6B-Base) (Apache-2.0 model license)
- [FineWeb-Edu dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- [GSM8K dataset](https://huggingface.co/datasets/openai/gsm8k)
- [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300)
- [LoRA](https://arxiv.org/abs/2106.09685)
- [DAPO](https://arxiv.org/abs/2503.14476) (asymmetric clipping inspiration)
