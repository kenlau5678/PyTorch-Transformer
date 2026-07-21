# PyTorch Decoder-only Transformer

A small, readable character-level GPT implementation built from first principles
with PyTorch. The project is the local Python version of
`PyTorch-Decoder-only-Transformer.ipynb` and trains on Tiny Shakespeare by
default.

The code intentionally keeps each Transformer component separate so the model
flow is easy to inspect:

```text
token IDs
  -> token embeddings + positional embeddings
  -> decoder blocks (causal self-attention + feed-forward network)
  -> final layer normalization
  -> vocabulary projection
  -> next-character logits
```

## Project Structure

```text
PyTorch-Transformer/
├── config.py
├── data.py
├── model.py
├── train.py
├── generate.py
├── smoke_test.py
├── modern_model.py
├── modern_train.py
├── modern_generate.py
├── modern_smoke_test.py
├── requirements.txt
├── README.md
└── PyTorch-Decoder-only-Transformer.ipynb
```

- `model.py` — embeddings, normalization, causal attention, decoder blocks,
  GPT language model, and model builder.
- `data.py` — Tiny Shakespeare download, character tokenizer, train/validation
  split, and random batch sampling.
- `config.py` — validated model and training configuration dataclasses.
- `train.py` — local command-line training, evaluation, checkpoint saving, and
  sample generation.
- `generate.py` — load a saved checkpoint and generate text without retraining.
- `smoke_test.py` — fast model-only forward, causal-mask, and generation tests.
- `modern_model.py` — optional RoPE/RMSNorm/SwiGLU/GQA model with SDPA and KV cache.
- `modern_train.py` — modern training path with AMP, warmup/cosine decay, resume,
  and atomic latest/best checkpoints.
- `modern_generate.py` — modern checkpoint generation with top-k/top-p sampling.
- `modern_smoke_test.py` — causal-mask, weight-tying, GQA cache, and generation tests.
- `PyTorch-Decoder-only-Transformer.ipynb` — the step-by-step notebook version.

## Requirements

- Python 3.10 or newer
- PyTorch 2.1 or newer
- A CUDA GPU is optional; CPU execution is supported

## Installation on Windows

Open PowerShell in this directory:

```powershell
cd D:\PyTorch-Transformer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For an NVIDIA GPU, install the appropriate CUDA-enabled PyTorch build using the
official PyTorch installation selector, then run the remaining commands in this
README. The scripts automatically select CUDA when it is available.

## Verify the Installation

Run the model-only smoke test first. It does not download a dataset or train the
model:

```powershell
python smoke_test.py
```

Expected final line:

```text
Smoke test passed.
```

Then run a two-iteration end-to-end test. This downloads Tiny Shakespeare,
creates batches, trains a tiny model, saves a checkpoint, and generates a short
sample:

```powershell
python train.py --smoke-test
```

## Full Training

The notebook configuration is the default local configuration:

| Parameter | Value |
|---|---:|
| `batch_size` | 32 |
| `block_size` | 128 |
| `d_model` | 128 |
| `num_heads` | 4 |
| `num_layers` | 6 |
| `d_ff` | 512 |
| `dropout` | 0.1 |
| `learning_rate` | 3e-4 |
| `max_iters` | 15,000 |

Start full training:

```powershell
python train.py
```

Default paths:

- Dataset: `data/input.txt`
- Checkpoint: `checkpoints/tiny_gpt.pt`

The dataset is downloaded only when `data/input.txt` does not already exist.

### Common Training Options

Use CPU explicitly:

```powershell
python train.py --device cpu
```

Use CUDA explicitly and fail early when CUDA is unavailable:

```powershell
python train.py --device cuda
```

Train a smaller model:

```powershell
python train.py `
  --batch-size 16 `
  --block-size 64 `
  --d-model 64 `
  --num-heads 4 `
  --num-layers 4 `
  --d-ff 256 `
  --max-iters 5000
```

Train on a custom UTF-8 text file without downloading Tiny Shakespeare:

```powershell
python train.py --data-path D:\datasets\my_text.txt --no-download
```

View every available option:

```powershell
python train.py --help
```

## Generate Text from a Checkpoint

After training, generate text without retraining:

```powershell
python generate.py `
  --checkpoint checkpoints\tiny_gpt.pt `
  --prompt "ROMEO:" `
  --max-new-tokens 500 `
  --temperature 0.8 `
  --top-k 40
```

Sampling controls:

- Lower `temperature` values make output more conservative.
- Higher `temperature` values increase randomness.
- `top_k` restricts sampling to the most likely token candidates.
- Set `--top-k 0` to disable top-k filtering.

The prompt may contain only characters present in the training vocabulary. The
script reports unsupported characters instead of silently replacing them.

## Optional Modern LLM Implementation

The original `model.py`, `train.py`, and `generate.py` remain unchanged as a
readable baseline. A separate modern path adds commonly used LLM algorithms:

| Component | Modern implementation |
|---|---|
| Position information | Rotary Position Embeddings (RoPE) |
| Normalization | RMSNorm |
| Feed-forward network | SwiGLU |
| Attention | Fused projections, grouped-query attention, and PyTorch SDPA |
| Parameters | Tied token embedding and language-model head |
| Generation | KV cache, top-k/top-p, temperature, and repetition penalty |
| Training | AdamW parameter groups, AMP, warmup, and cosine decay |
| Reliability | Resume support plus atomic latest and best checkpoints |

Run the modern model-only checks:

```powershell
python modern_smoke_test.py
```

Run a two-step end-to-end modern training check:

```powershell
python modern_train.py --smoke-test
```

Start a normal modern training run:

```powershell
python modern_train.py
```

The default modern model uses eight query heads and two key/value heads. To use
standard multi-head attention instead of grouped-query attention, set the two
counts to the same value:

```powershell
python modern_train.py --num-heads 8 --num-kv-heads 8
```

Resume an interrupted run. `--max-iters` is the desired total number of
completed optimizer steps, not the number of additional steps:

```powershell
python modern_train.py `
  --resume checkpoints\modern_gpt.pt `
  --max-iters 20000
```

Generate from the modern checkpoint:

```powershell
python modern_generate.py `
  --checkpoint checkpoints\modern_gpt.best.pt `
  --prompt "ROMEO:" `
  --max-new-tokens 500 `
  --temperature 0.8 `
  --top-k 40 `
  --top-p 0.95 `
  --repetition-penalty 1.05
```

Use `--no-kv-cache` to compare cached and uncached generation. The cache is
rebuilt when the sliding context reaches `block_size`, preserving the original
fixed-window behavior.

## Checkpoint Contents

Each checkpoint stores:

- model parameters
- optimizer state
- model configuration
- training configuration
- character-to-token and token-to-character vocabularies
- evaluation history

The local checkpoint format remains compatible with the keys used by the
notebook (`config`, `stoi`, `itos`, and `model_state_dict`).

## Model Components

1. `InputEmbeddings` maps character IDs to trainable vectors.
2. `PositionalEmbeddings` adds learned sequence positions.
3. `LayerNormalization` normalizes each token's feature vector.
4. `SelfAttentionHead` applies scaled dot-product attention with a causal mask.
5. `MultiHeadAttentionBlock` combines several independent attention heads.
6. `FeedForwardBlock` applies a position-wise two-layer MLP.
7. `ResidualConnection` uses pre-normalization and residual addition.
8. `DecoderBlock` combines attention and feed-forward sublayers.
9. `Decoder` stacks multiple decoder blocks.
10. `ProjectionLayer` converts hidden vectors into vocabulary logits.
11. `GPTLanguageModel` computes loss and performs autoregressive generation.

## Notes

- Full CPU training can be slow. Use `--smoke-test` before starting a long run.
- The causal-mask test verifies that future tokens cannot affect earlier logits.
- Checkpoints and downloaded datasets are excluded by `.gitignore` because they
  can become large.
- Training is character-level: every distinct character is one vocabulary token.
