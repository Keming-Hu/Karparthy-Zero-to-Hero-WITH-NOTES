# Karpathy's Neural Networks: Zero to Hero — Notes and Implementations

This repository documents my journey through Andrej Karpathy's **Neural Networks: Zero to Hero** series. It contains my notebooks, exercises, annotations, and Python implementations—from building automatic differentiation from scratch to training character-level language models and tokenizers.

The goal of this repository is not simply to reproduce the code shown in the lectures. I use the notebooks to work through the mathematics, inspect intermediate results, experiment with implementations, and develop a practical understanding of how modern language models are built.

## Why the repository is organized this way

The lecture notebooks are intentionally kept at the repository root instead of being collected into broad topic folders. Each root-level notebook represents a distinct stage in the lecture series, so the repository's main page also serves as a visible learning timeline—from Micrograd, through the successive Makemore lectures, to GPT and tokenization.

Files such as `Makemore.ipynb`, `Makemore_2.ipynb`, and the later Makemore notebooks may therefore look scattered at first glance, but this layout is deliberate: readers can see and open each lecture's work directly without navigating through an additional directory hierarchy.

## Topics covered

- **Micrograd** — scalar-valued automatic differentiation, computation graphs, backpropagation, and multilayer perceptrons
- **Makemore** — character-level language modeling, bigrams, MLPs, embeddings, normalization, initialization, and training dynamics
- **Backpropagation** — manually deriving gradients through a neural network
- **Tokenization** — byte-pair encoding (BPE) and tokenizer implementations
- **GPT-1-style model** — causal self-attention, Transformer blocks, and autoregressive text generation
- **Supporting exercises and notes** — additional experiments, datasets, diagrams, and paper references

## Repository guide

| Resource | Description |
| --- | --- |
| `Micrograd.ipynb` | Automatic differentiation and neural networks from first principles |
| `Makemore*.ipynb` | Progressive character-level language-model implementations and exercises |
| `Tokenization/` | BPE tokenizer notebooks, implementations, and tokenizer artifacts |
| `GPT_1/` | GPT implementation in both notebook and Python-script form |
| `nanoGPT_cp.py` | Additional GPT/nanoGPT implementation work |
| `2105.07576v1.pdf` | Reference paper used during the learning process |

Many notebooks preserve intermediate experiments and outputs so readers can follow the reasoning and development process rather than seeing only a finalized implementation.

## Original learning resources

- [Andrej Karpathy's Neural Networks: Zero to Hero course and lecture materials](https://github.com/karpathy/nn-zero-to-hero)
- [Andrej Karpathy's nanoGPT repository](https://github.com/karpathy/nanoGPT)
- [Build nanoGPT from scratch—the GPT-2 reproduction lecture and code](https://github.com/karpathy/build-nanogpt)

## GPT-2 reproduction

My GPT-2 reproduction and pretraining work is maintained in a separate repository:

### [GPT-2 Experiment — full reproduction repository](https://github.com/Keming-Hu/GPT_2_Experiment)

That project extends the material here into a more complete GPT-2 training pipeline, including distributed data-parallel training, gradient accumulation, mixed precision, optimizer configuration, validation, HellaSwag evaluation, checkpointing, and large-scale pretraining experiments.

## Getting started

Clone this repository:

```bash
git clone https://github.com/Keming-Hu/Karparthy-Zero-to-Hero-WITH-NOTES.git
cd Karparthy-Zero-to-Hero-WITH-NOTES
```

Open the notebooks using JupyterLab or VS Code. A typical Python environment will need packages such as PyTorch, NumPy, Matplotlib, Jupyter, and `tiktoken`; individual notebooks may require additional dependencies.

The notebooks roughly follow the progression of the original course, so starting with `Micrograd.ipynb` and then moving through the numbered Makemore notebooks is recommended.

## Acknowledgements

This work follows Andrej Karpathy's excellent [**Neural Networks: Zero to Hero**](https://github.com/karpathy/nn-zero-to-hero) lectures and related GPT material. The repository contains my personal learning notes and implementations and is intended for educational sharing. All credit for the original course structure and teaching material belongs to Andrej Karpathy.

## Connect

If you are also learning how neural networks and language models work from first principles, feel free to explore the notebooks, compare implementations, and share your thoughts. I welcome questions, suggestions, and technical discussion through GitHub or by email at [kemingh2@illinois.edu](mailto:kemingh2@illinois.edu).
