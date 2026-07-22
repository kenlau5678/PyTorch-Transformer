# Composable PyTorch Transformer

A readable, from-first-principles implementation of decoder-only Transformer
modules in PyTorch. The repository keeps each algorithmic component independent
so models can be assembled by configuration instead of maintaining separate
"old" and "new" implementations.

```text
token IDs
  -> token embedding
  -> learned positions or RoPE
  -> decoder blocks
       -> LayerNorm or RMSNorm
       -> manual attention or PyTorch SDPA
       -> MHA, GQA, or MQA
       -> ReLU FFN or SwiGLU
  -> final normalization
  -> vocabulary projection
  -> next-token logits
```

The project trains a character-level language model on Tiny Shakespeare by
default. The notebook remains a step-by-step introduction; the Python package
is the composable implementation used for experiments.

## Repository Structure

```text
PyTorch-Transformer/
├── transformer/
│   ├── modules/
│   │   ├── attention.py       # causal MHA/GQA/MQA, manual or SDPA
│   │   ├── decoder.py         # pre-normalized residual decoder block
│   │   ├── embeddings.py      # token and learned position embeddings
│   │   ├── feed_forward.py    # ReLU FFN and SwiGLU
│   │   ├── normalization.py   # LayerNorm and RMSNorm
│   │   └── position.py        # rotary position embeddings
│   ├── config.py              # component choices and named presets
│   ├── data.py                # tokenizer, dataset, and batch sampling
│   ├── model.py               # assembled decoder language model
│   └── training.py            # optimizer, schedule, evaluation, checkpoint
├── train.py                   # one training entry point for every combination
├── generate.py                # one checkpoint generation entry point
├── smoke_test.py              # component, causality, and KV-cache checks
├── PyTorch-Decoder-only-Transformer.ipynb
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10 or newer
- PyTorch 2.1 or newer
- CUDA is optional

Windows PowerShell setup:

```powershell
cd D:\PyTorch-Transformer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Verify the Installation

The smoke test does not download data or train a model:

```powershell
python smoke_test.py
```

It verifies:

- learned-position MHA and RoPE GQA configurations;
- arbitrary cross-composition of modules;
- output shapes and finite loss;
- causal masking;
- full-forward and incremental KV-cache equivalence;
- weight tying and attention-map access;
- generation after the context window fills.

Run a two-step end-to-end training check:

```powershell
python train.py --smoke-test
```

## Assemble a Model

`DecoderConfig` is the single source of truth. Every major component can be
selected independently:

```python
from transformer import DecoderConfig, DecoderLanguageModel

config = DecoderConfig(
    vocab_size=65,
    block_size=128,
    d_model=128,
    num_layers=6,
    num_heads=4,
    num_kv_heads=2,
    d_ff=384,
    normalization="layernorm",
    position_encoding="rope",
    feed_forward="swiglu",
    attention_backend="manual",
    tie_embeddings=True,
)
model = DecoderLanguageModel(config)
```

This example intentionally mixes LayerNorm, RoPE, SwiGLU, manual attention,
GQA, and tied embeddings. Components are not restricted to a preset.

### Component Options

| Setting | Choices | Effect |
|---|---|---|
| `normalization` | `layernorm`, `rmsnorm` | decoder pre-normalization |
| `position_encoding` | `learned`, `rope` | additive or attention-level positions |
| `feed_forward` | `relu`, `swiglu` | position-wise transformation |
| `attention_backend` | `manual`, `sdpa` | readable equations or optimized PyTorch op |
| `num_kv_heads` | `num_heads`, smaller, `1` | MHA, GQA, or MQA |
| `tie_embeddings` | `False`, `True` | separate or shared input/output weights |
| `initialization` | `xavier`, `normal` | parameter initialization scheme |

The manual backend stores the latest attention maps for inspection. The SDPA
backend delegates attention computation to
`torch.nn.functional.scaled_dot_product_attention`.

## Named Component Combinations

Presets are conveniences, not separate model implementations.

### `learned_mha`

```text
learned positions + LayerNorm + ReLU FFN + manual MHA + Xavier initialization
```

Train it with:

```powershell
python train.py --preset learned_mha
```

### `rope_gqa`

```text
RoPE + RMSNorm + SwiGLU + SDPA/GQA + tied embeddings + normal initialization
```

Train it with:

```powershell
python train.py --preset rope_gqa
```

Override any preset component from the command line:

```powershell
python train.py `
  --preset learned_mha `
  --position-encoding rope `
  --feed-forward swiglu `
  --attention-backend sdpa `
  --num-heads 8 `
  --num-kv-heads 2 `
  --tie-embeddings
```

View every model and training option:

```powershell
python train.py --help
```

## Training System

The shared training path includes:

- AdamW with no weight decay on one-dimensional norm and bias parameters;
- linear warmup followed by cosine learning-rate decay;
- CUDA BF16/FP16 automatic mixed precision;
- gradient clipping;
- train and validation loss estimation;
- atomic latest and best checkpoints;
- optimizer, history, step, vocabulary, and RNG state restoration.

Train on a custom UTF-8 file:

```powershell
python train.py --data-path D:\datasets\my_text.txt --no-download
```

Resume an interrupted run. `--max-iters` is the desired total number of
completed optimizer steps:

```powershell
python train.py `
  --resume checkpoints\decoder_lm.pt `
  --max-iters 20000
```

## Generate Text

```powershell
python generate.py `
  --checkpoint checkpoints\decoder_lm.best.pt `
  --prompt "ROMEO:" `
  --max-new-tokens 500 `
  --temperature 0.8 `
  --top-k 40 `
  --top-p 0.95 `
  --repetition-penalty 1.05
```

Generation supports KV caching for every valid component combination. Use
`--no-kv-cache` for comparison. When the context reaches `block_size`, the
cache is rebuilt from the current sliding window.

## Design Principles

1. **Algorithms are modules.** LayerNorm, RMSNorm, learned positions, RoPE,
   ReLU, SwiGLU, attention backends, and head groupings are independent.
2. **Configurations assemble models.** A named combination does not own a
   duplicate model or training script.
3. **Readable and optimized paths coexist.** Manual attention exposes its
   weights; SDPA provides an optimized execution path behind the same API.
4. **Tests target invariants.** Causality and cached/full equivalence are tested
   across representative combinations.
5. **Checkpoints are self-describing.** The full component configuration is
   stored with the model state.

## Current Scope

- Decoder-only autoregressive language modeling
- Character-level tokenization
- Single-device training
- Fixed-size sliding context

Natural extensions include encoder blocks, encoder-decoder composition, BPE
tokenization, experiment logging, and reproducible architecture ablations.
