# Mitigating Multimodal LLMs Hallucinations via Relevance Propagation at Inference Time [ICLR 2027]

<h1 align="center">
  <img src="assets/fig1.jpg" height="370">
  <img src="assets/fig2.jpg" height="370">
</h1>
  <p align="center">
    <a href="https://www.linkedin.com/in/itai-allouche/">Itai Allouche</a> •
    <a href="https://keshet.technion.ac.il">Yossi Keshet</a> •
  </p>
  
  <h2 align="center">
  <div align="center" style="display: flex; justify-content: center; margin-top: 10px;">
  <a href="https://arxiv.org/abs/2605.01766"><img src="https://img.shields.io/badge/arXiv-2508.07229-b31b1b?style=flat&logo=arXiv&logoColor=white&labelColor=555555" style="margin-right: 5px;"></a>
</div>
  </h2>

<p align="center">

> <strong>Abstract.</strong> *Multimodal large language models (MLLMs) achieve strong performance on vision- and audio-language tasks, yet can generate responses that conflict with the given visual or auditory inputs, a problem known as multimodal hallucinations. Prior work suggests that this occurs when models rely more on textual cues and learned language patterns than on evidence from the perceptual input. To obtain a more direct account of this imbalance, we apply Layer-wise Relevance Propagation (LRP), which attributes predictions to individual input tokens, and use the resulting relevance scores to analyze and mitigate hallucinations. First, we examine whether this imbalance leads to multimodal hallucinations. We find that hallucinations often arise when the model relies less on perceptual inputs, and that changing this reliance affects its predictions. We further leverage LRP and propose a training-free framework that shifts relevance toward perceptual tokens by optimizing key-value representations during decoding, without modifying model parameters or requiring training data. We call this method Learning Inference-time Modality Enhancement (LIME). Despite using no spatial or temporal supervision, LIME concentrates relevance on query-relevant regions. We evaluate LIME across multiple multimodal benchmarks in both vision and audio domains, demonstrating consistent reductions in hallucinations and enhanced grounding while preserving generation quality.*
</p>

## Setup

### Prerequisites
- Python 3.11+
- PyTorch 2.1.2
- CUDA 12.0 (optional, CPU support available)

### Installation

Install uv on your machine, see intrucitons [here](https://docs.astral.sh/uv/getting-started/installation/).

Clone and setup the repository:

```bash
# clone cmd
cd lime
uv sync
```

## Inference

We provide both CLI and Python interfaces for running inference with LIME.

### CLI Usage (example for LLaVA)

```bash
cd playgrounds
uv run vlm.py \
    --model llava \
    --prompt "What is in this image?" \
    --image_path path/to/image \
    --device_num 0 \
    --max_new_tokens 50
```

### Python Usage (example for Qwen2Audio)
```python
import torch
from models.qwen2_audio import Qwen2AudioLIME

# initialize model
device = "cuda:0" if torch.cuda.is_available() else "cpu"
model = Qwen2AudioLIME(verbose=True).to(device, dtype=torch.bfloat16)

# prepare inputs
inputs = model.get_inputs_for_forward(
    instruction="What do you hear in this audio?",
    wav_path="path/to/audio/file",
    device_num=0
)

# generate with LIME
output = model.generate(
    inputs=inputs,
    max_new_tokens=50,
    verbose=False
)

print(f"Response: {output['response']}")
```
## License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

## Citation

If you found our work useful for your research, please cite our paper:
  
    @article{allouche2026mitigating,
      title={Mitigating Multimodal LLMs Hallucinations via Relevance Propagation at Inference Time},
      author={Allouche, Itai and Keshet, Joseph},
      journal={arXiv preprint arXiv:2605.01766},
      year={2026}
    }
