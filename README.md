# PyTorch Transformer

A readable, from-first-principles implementation of Transformer modules in
PyTorch. The repository keeps each algorithmic component independent so
decoder-only and encoder-decoder models can be assembled by configuration.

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

The project includes character-level language modeling on Tiny Shakespeare and
a word-level translation example for parallel text. The notebook remains a
step-by-step decoder introduction; the Python package is the composable
implementation used for experiments.

## Architecture at a Glance

The repository uses one set of reusable components to assemble both supported
Transformer architectures. Presets select convenient combinations; they do not
create separate implementations.

<p align="center">
  <a href="docs/figures/module-composition.png">
    <img src="docs/figures/module-composition.png" width="680" alt="Reusable Transformer modules composed into decoder-only and encoder-decoder models">
  </a><br>
  <em>Shared modules and the two model assemblies. Click the figure to view it at full resolution.</em>
</p>

## Repository Structure

```text
PyTorch-Transformer/
├── transformer/
│   ├── modules/
│   │   ├── attention.py       # causal MHA/GQA/MQA, manual or SDPA
│   │   ├── decoder.py         # pre-normalized residual decoder block
│   │   ├── encoder.py         # bidirectional encoder block
│   │   ├── encoder_decoder.py # decoder self-attention and cross-attention
│   │   ├── embeddings.py      # token and learned position embeddings
│   │   ├── feed_forward.py    # ReLU FFN and SwiGLU
│   │   ├── normalization.py   # LayerNorm and RMSNorm
│   │   └── position.py        # rotary position embeddings
│   ├── config.py              # component choices and named presets
│   ├── data.py                # tokenizer, dataset, and batch sampling
│   ├── model.py               # assembled decoder language model
│   ├── seq2seq.py             # assembled encoder-decoder model
│   └── training.py            # optimizer, schedule, evaluation, checkpoint
├── examples/translation/
│   ├── data.py                # word tokenizer, toy corpus, TSV batching
│   ├── prepare_data.py        # download and filter a larger parallel corpus
│   ├── train.py               # teacher-forced seq2seq training
│   └── translate.py           # greedy translation from a checkpoint
├── train.py                   # one training entry point for every combination
├── generate.py                # one checkpoint generation entry point
├── plot_training.py           # checkpoint history to PNG/SVG training curves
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
- encoder bidirectional attention and decoder cross-attention;
- source/target padding masks and padded-token invariance;
- encoder-decoder causal masking and seq2seq loss;
- learned-position/manual and RoPE/SDPA encoder-decoder combinations.

Run a two-step end-to-end training check:

```powershell
python train.py --smoke-test
```

## Assemble a Model

`DecoderConfig` is the single source of truth. Every major component can be
selected independently:

<p align="center">
  <a href="docs/figures/decoder-only-architecture.png">
    <img src="docs/figures/decoder-only-architecture.png" width="680" alt="Decoder-only Transformer with RoPE, grouped-query causal self-attention, RMSNorm, and SwiGLU">
  </a><br>
  <em>Decoder-only data flow illustrated with the <code>rope_gqa</code>-style component combination.</em>
</p>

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

### Attention and Causal Masking

Multi-head attention projects the hidden states into queries, keys, and values,
applies scaled dot-product attention independently in each head, and combines
the resulting representations.

<p align="center">
  <a href="docs/figures/multi-head-attention.png">
    <img src="docs/figures/multi-head-attention.png" width="680" alt="Multi-head attention and scaled dot-product attention">
  </a><br>
  <em>Multi-head attention and its scaled dot-product attention operation.</em>
</p>

For autoregressive decoding, the causal mask removes attention to future
positions. Padding masks are handled separately and prevent real tokens from
attending to padded source or target positions.

<p align="center">
  <a href="docs/figures/causal-attention-mask.png">
    <img src="docs/figures/causal-attention-mask.png" width="680" alt="Causal self-attention mask that hides future tokens">
  </a><br>
  <em>Causal masking: each token can attend only to itself and earlier tokens.</em>
</p>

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

### Decoder-Only Training Result

<p align="center">
  <a href="docs/figures/results/decoder-training-curves.png">
    <img src="docs/figures/results/decoder-training-curves.png" width="680" alt="Decoder-only Transformer train and validation loss with learning-rate schedule">
  </a><br>
  <em>Tiny Shakespeare training history. The best validation loss is marked on the loss curve.</em>
</p>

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

## Encoder-Decoder Translation

`Seq2SeqConfig` assembles an encoder-decoder Transformer from the same
normalization, position, feed-forward, attention-backend, and head-grouping
choices used by the decoder language model.

<p align="center">
  <a href="docs/figures/encoder-decoder-architecture.png">
    <img src="docs/figures/encoder-decoder-architecture.png" width="680" alt="Classic encoder-decoder Transformer architecture">
  </a><br>
  <em>Classic encoder-decoder flow: bidirectional source encoding followed by causal decoding and cross-attention.</em>
</p>

```text
source tokens
  -> source embedding
  -> bidirectional encoder self-attention
  -> encoder states

target tokens shifted right
  -> causal decoder self-attention
  -> cross-attention over encoder states
  -> target vocabulary logits
```

The implementation includes source and target padding masks, teacher forcing,
cross-entropy with the PAD label ignored, checkpoint resume, atomic latest/best
checkpoints, and greedy autoregressive translation.

Run a short end-to-end test on the built-in English-French toy corpus:

```powershell
python -m examples.translation.train --smoke-test
```

Train for longer on the toy corpus:

```powershell
python -m examples.translation.train --max-iters 2000
```

### Train on a Larger Parallel Corpus

Prepare 50,000 shuffled English-French sentence pairs from the Tatoeba corpus
distributed by ManyThings:

```powershell
python -m examples.translation.prepare_data --max-pairs 50000
```

The generated dataset and attribution notice are written under
`data/translation/`, which is intentionally excluded from Git. Train a larger
run with:

```powershell
New-Item -ItemType Directory -Force logs | Out-Null

python -u -m examples.translation.train `
  --data-path data\translation\fra-eng.tsv `
  --device auto `
  --max-iters 10000 `
  --eval-interval 100 `
  --eval-iters 50 `
  --batch-size 32 `
  --attention-backend sdpa `
  --checkpoint checkpoints\translation_50k.pt `
  2>&1 | Tee-Object logs\translation_50k.txt
```

The preparation command applies token-length filters, removes exact duplicate
pairs, and performs a deterministic shuffle before selecting the requested
subset. The tokenizers are built from the training split only. The source
sentences come from the [Tatoeba Project](https://tatoeba.org/) via
[ManyThings](https://www.manythings.org/anki/) and are distributed under
[CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/).

<p align="center">
  <a href="docs/figures/results/translation-training-curves.png">
    <img src="docs/figures/results/translation-training-curves.png" width="680" alt="Encoder-decoder Transformer train and validation loss with learning-rate schedule">
  </a><br>
  <em>English-French training on 50,000 sentence pairs. The best validation loss occurs near the end of the schedule.</em>
</p>

Regenerate either figure directly from its checkpoint history:

```powershell
python plot_training.py checkpoints\translation_50k.pt `
  --labels "Encoder-Decoder - 50k sentence pairs" `
  --title "Encoder-Decoder Transformer Training" `
  --output docs\figures\results\translation-training-curves
```

Translate with the saved checkpoint:

```powershell
python -m examples.translation.translate "thank you"
```

For a custom corpus, provide a UTF-8 TSV file with exactly one
`source<TAB>target` pair per line:

```powershell
python -m examples.translation.train `
  --data-path D:\datasets\parallel.tsv `
  --attention-backend sdpa `
  --position-encoding rope
```

The built-in corpus is intentionally tiny and is only a functional/overfitting
test. Translation-quality claims require a larger parallel corpus, a subword
tokenizer, and metrics such as BLEU or chrF.

## Design Principles

1. **Algorithms are modules.** LayerNorm, RMSNorm, learned positions, RoPE,
   ReLU, SwiGLU, attention backends, and head groupings are independent.
2. **Configurations assemble models.** A named combination does not own a
   duplicate model or training script.
3. **Readable and optimized paths coexist.** Manual attention exposes its
   weights; SDPA provides an optimized execution path behind the same API.
4. **Tests target invariants.** Causality, padding isolation, cross-attention,
   and cached/full equivalence are tested across representative combinations.
5. **Checkpoints are self-describing.** The full component configuration is
   stored with the model state.

## Current Scope

- Decoder-only autoregressive language modeling
- Encoder-decoder sequence-to-sequence modeling
- Character-level and simple word-level tokenization
- Teacher-forced translation training and greedy decoding
- Single-device training
- Fixed-size sliding context

Natural extensions include BPE tokenization, beam search, BLEU/chrF evaluation,
experiment logging, and reproducible architecture ablations.
