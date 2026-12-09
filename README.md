# Multi-Modal-TF-Bot 🤖👁️🗣️

An experimental TensorFlow 2.x training pipeline for visual question answering.
It combines a Vision Transformer and a text encoder through cross-attention.

## Features
- **Custom Vision Transformer (ViT)**: Implements custom patch extraction and positional embeddings.
- **Text Encoder**: Multi-layer Transformer block for capturing sequence context.
- **Cross-Modal Fusion**: Fuses vision and text pathways logically before global pooling.
- **Custom Training Loop**: Highly configurable training via `tf.GradientTape`.

## Installation

```bash
git clone https://github.com/mdhairya/Multi-Modal-TF-Bot.git
cd Multi-Modal-TF-Bot
python -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python train.py dataset.npz --epochs 1
```

Use a Python version supported by TensorFlow 2.15 (for example, Python 3.11).
On Windows, activate the environment using `venv\Scripts\Activate.ps1`.

The NPZ archive must contain three aligned arrays:

- `images`: unsigned 8-bit RGB pixels with shape `(N, image_size, image_size, 3)`.
- `questions`: pre-tokenized integer IDs with shape `(N, max_seq_length)`.
- `answers`: integer answer-class IDs with shape `(N,)`.

Use `config.ini` for the dimensions and vocabulary bounds or pass `--config`.
Training reports loss and accuracy for the supplied training examples.
Dataset acquisition, tokenization, held-out evaluation, and inference are
outside this entry point.
