# ML Capstone — Gemma4-4B Pre-Training Project Log

> **Project**: Pre-train a ~4B parameter Gemma4-architecture LLM on the C4 dataset using MaxText, then post-train with Tunix.
> **Hardware**: TPU v4-8 (4 chips × 32 GiB HBM = 128 GiB total)
> **Date Started**: 2026-04-28

---

## Table of Contents

1. [Environment Setup](#1-environment-setup)
2. [Hardware Analysis](#2-hardware-analysis)
3. [Model Architecture Design](#3-model-architecture-design)
4. [Configuration Files](#4-configuration-files)
5. [Sharding Strategy](#5-sharding-strategy)
6. [Smoke Test Results](#6-smoke-test-results)
7. [Batch Size Optimization](#7-batch-size-optimization)
8. [Training Configuration](#8-training-configuration)
9. [Pre-Training Run (Active)](#9-pre-training-run-active)
10. [Change Log](#change-log)

---

## 1. Environment Setup

### 1.1 Problem: System Python Incompatible

The server had Python 2.7.18 (`python`) and Python 3.8.10 (`python3`). MaxText requires **Python ≥ 3.12**.

### 1.2 Solution: `uv` + Python 3.12 Virtual Environment

We used [uv](https://github.com/astral-sh/uv) (MaxText's recommended tool) because it auto-downloads the exact Python version needed and is 10-100x faster than pip.

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.cargo/env

# Create Python 3.12 venv in the project root
cd /home/yaacovneuer/ML-Capstone/LLM_Training
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
# Result: Python 3.12.13
```

### 1.3 MaxText Installation (TPU target)

```bash
cd /home/yaacovneuer/ML-Capstone/LLM_Training/maxtext
uv pip install -e ".[tpu]" --resolution=lowest
install_tpu_pre_train_extra_deps
```

- `--resolution=lowest`: Uses MaxText's pinned dependency versions for reproducibility
- `-e` (editable): Allows our source modifications (e.g., adding custom model name) to take effect immediately

### 1.4 Symlink Fix

The repo uses `src/MaxText/` (uppercase) but internal imports use `maxtext` (lowercase). On case-sensitive Linux, this requires a symlink:

```bash
ln -s MaxText /home/yaacovneuer/ML-Capstone/LLM_Training/maxtext/src/maxtext
```

### 1.5 HuggingFace Token

To access the Gemma tokenizer (gated model), we created a HuggingFace account and generated a read access token:

```bash
export HF_TOKEN=hf_<token>
echo 'export HF_TOKEN=hf_<token>' >> ~/.bashrc  # persist across sessions
```

The token was verified by successfully loading the `google/gemma-2-2b` tokenizer (vocab_size=256000).

### 1.6 Verification Results

| Component | Version / Status |
|-----------|-----------------|
| Python | 3.12.13 ✅ |
| MaxText | v0.2.1 ✅ |
| JAX | v0.9.2 ✅ |
| TPU Devices | 4× TPU v4 ✅ |
| Gemma Tokenizer | 256K vocab ✅ |

---

## 2. Hardware Analysis

### 2.1 TPU v4-8 Specifications

| Property | Value |
|----------|-------|
| **TPU Generation** | v4 |
| **Chips per host** | 4 |
| **HBM per chip** | 30.75 GiB usable (33 GiB physical) |
| **Total HBM** | ~123 GiB usable |
| **Topology** | 2×2 (coords: (0,0,0), (1,0,0), (0,1,0), (1,1,0)) |
| **Host CPU** | AMD EPYC 7B12 |
| **Host RAM** | ~400 GiB |

### 2.2 Memory Budget for Training

For training with AdamW in mixed precision (bf16 activations, fp32 master weights), each parameter requires ~14 bytes total:

| Component | Bytes/Param | Total (3.54B params) |
|-----------|-------------|---------------------|
| bf16 weights (active) | 2 | 7.1 GB |
| fp32 master weights | 4 | 14.2 GB |
| Adam 1st moment (m) | 4 | 14.2 GB |
| Adam 2nd moment (v) | 4 | 14.2 GB |
| **Subtotal** | **14** | **~49.6 GB** |

With **FSDP across 4 chips**, each chip stores ~1/4: **~12.4 GB** for params+optimizer, leaving ~18 GB per chip for activations and temporary buffers.

---

## 3. Model Architecture Design

### 3.1 Design Goals

1. **~4 billion parameters** to fit within TPU v4-8 memory
2. **Gemma4 architecture** to use its latest innovations
3. **Dense model** (no MoE) — MoE adds complexity and is hard to train from scratch at small scale
4. **Preserve all Gemma4 innovations** from the 26B/31B reference models

### 3.2 Gemma4 Architectural Features Preserved

| Feature | Description | Config Value |
|---------|-------------|------------|
| **Alternating Attention** | 5 local-sliding + 1 global layer (repeating) | `decoder_block: gemma4` |
| **Shared KV Projections** | K and V share weights in global layers | `share_kv_projections: true` |
| **Separate Head Dims** | Global=512, Local=256 | `head_dim: 256, global_head_dim: 512` |
| **Fewer Global KV Heads** | Efficient global attention | `global_num_kv_heads: 2` |
| **GELU-Linear MLP** | Gated MLP activation | `mlp_activations: ["gelu","linear"]` |
| **Post norms** | Extra RMSNorm after attention/FFW | `use_post_attn_norm: true, use_post_ffw_norm: true` |
| **Logit soft-capping** | Training stability | `final_logits_soft_cap: 30.0` |
| **Weight tying** | Shared embedding/output | `logits_via_embedding: True` |
| **Partial RoPE** | 25% for global, 100% for local | `global_rope_proportion: 0.25` |

### 3.3 Scaling Decisions

| Parameter | Gemma4-26b (MoE) | Gemma3-4b | **Our Gemma4-4b** | Rationale |
|-----------|------------------|-----------|-------------------|-----------|
| `decoder_block` | gemma4 | gemma3 | **gemma4** | Latest architecture |
| `num_decoder_layers` | 30 | 34 | **30** | Matches Gemma4 depth |
| `emb_dim` | 2816 | 2560 | **2560** | Proven at ~4B scale |
| `num_query_heads` | 16 | 8 | **8** | 8×256=2048 ≈ emb_dim |
| `num_kv_heads` | 8 | 4 | **4** | 2:1 GQA ratio |
| `mlp_dim` | 2112 (shared) | 10240 | **10240** | Standard 4× emb_dim |
| `num_experts` | 128 | 1 | **1 (dense)** | Simplicity for pre-training |
| `vocab_size` | 262144 | 262144 | **262144** | Padded from tokenizer's 256K for sharding |

### 3.4 Verified Parameter Count

MaxText reported: **3.542 billion parameters** (smoke test confirmation).

---

## 4. Configuration Files

### 4.1 Model Config

**File**: [configs/models/gemma4-4b-custom.yml](file:///home/yaacovneuer/ML-Capstone/LLM_Training/maxtext/src/MaxText/configs/models/gemma4-4b-custom.yml)

Contains only model architecture parameters. Loaded automatically when `model_name=gemma4-4b-custom` is specified.

### 4.2 Training Config

**File**: [configs/gemma4-4b-c4-pretrain.yml](file:///home/yaacovneuer/ML-Capstone/LLM_Training/maxtext/src/MaxText/configs/gemma4-4b-c4-pretrain.yml)

Combines base.yml inheritance with dataset, optimizer, checkpointing, and monitoring settings. Used as `base_config` for the training command.

### 4.3 Source Modification

**File**: [configs/types.py](file:///home/yaacovneuer/ML-Capstone/LLM_Training/maxtext/src/MaxText/configs/types.py) (line 239)

Added `"gemma4-4b-custom"` to the `ModelName` literal type so MaxText accepts our custom model name:

```diff
     "gemma4-26b",
     "gemma4-31b",
+    "gemma4-4b-custom",
     "qwen2.5-1.5b",
```

---

## 5. Sharding Strategy

### 5.1 FSDP Across 4 Chips

We use the MaxText default: **FSDP (Fully Sharded Data Parallelism)** across all 4 ICI-connected TPU chips:

```yaml
ici_fsdp_parallelism: -1  # Auto-fills to 4 (all chips)
ici_data_parallelism: 1
ici_tensor_parallelism: 1
```

Each chip holds **1/4** of the model weights and optimizer states. During forward/backward, all-gather operations collect needed weight shards.

### 5.2 Why FSDP?

- **Simple and well-supported** for models ≤8B parameters
- **Lowest memory footprint** per chip (each holds 1/4 of everything)
- **Tensor parallelism** would be overkill for 3.5B params and adds complexity
- **Pipeline parallelism** is for multi-host setups we don't need

### 5.3 Rematerialization

```yaml
remat_policy: "full"
```

Full rematerialization recomputes all activations during the backward pass instead of storing them. This uses the least HBM (~33% more compute) — critical at batch_size=8 where we're at 29.4/30.75 GB.

---

## 6. Smoke Test Results

### 6.1 Test: Synthetic Data, batch=1, seq=512, 5 steps

**Command:**
```bash
python3 -m maxtext.trainers.pre_train.train \
  run_name=gemma4-4b-smoke-test-3 \
  model_name=gemma4-4b-custom \
  base_output_directory=maxtext_output \
  dataset_type=synthetic \
  per_device_batch_size=1 \
  max_target_length=512 \
  steps=5 \
  enable_checkpointing=false \
  enable_tensorboard=true \
  tokenizer_type=huggingface \
  tokenizer_path=google/gemma-2-2b \
  log_config=false
```

**Results:**

| Metric | Value |
|--------|-------|
| Parameters | **3.542 billion** ✅ |
| HBM per chip | 10.05 / 30.75 GB (32.7%) |
| Step 0 (includes compile) | 4.671s |
| Step 1 (steady state) | 0.245s |
| Peak TFLOP/s/device | 65.1 |
| Initial loss | ~12.96 (expected for random weights, 262K vocab) |
| All steps | ✅ Passed |

---

## 7. Batch Size Optimization

We tested progressively larger batch sizes with `max_target_length=2048` (production sequence length):

### 7.1 Results

| Batch Size | Total Memory | HBM Used | Peak TFLOP/s | Peak Tokens/s | Global Batch | Status |
|------------|-------------|----------|-------------|--------------|-------------|--------|
| 4 | 21.7 GB | 32.8% | 644 | 29,320 | 32,768 | ✅ |
| **8** | **29.4 GB** | **32.4%** | **1,153** | **52,471** | **65,536** | **✅ Selected** |

### 7.2 Decision: `per_device_batch_size=8`

- Uses 29.4 GB out of 30.75 GB — close to the limit but stable across all 3 test steps
- Nearly **2× throughput** over batch_size=4
- Global batch of 65,536 tokens per step (4 chips × 8 sequences × 2048 tokens)
- This means each training step processes ~65K tokens of C4 text

---

## 8. Training Configuration

### 8.1 Final Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `per_device_batch_size` | 8 | Max that fits in HBM (§7) |
| `max_target_length` | 2048 | Standard context length |
| `steps` | 10,000 | ~655M tokens total |
| `learning_rate` | 3×10⁻⁴ | Standard for ~4B models (Chinchilla scaling) |
| `lr_schedule_type` | cosine | Warmup → cosine decay → 0 |
| `warmup_steps_fraction` | 0.05 | 500 steps linear warmup |
| `learning_rate_final_fraction` | 0.1 | Decays to 3×10⁻⁵ |
| `opt_type` | adamw | Standard |
| `adam_b1` / `adam_b2` | 0.9 / 0.95 | Llama2-style |
| `adam_weight_decay` | 0.1 | Standard regularization |
| `gradient_clipping_threshold` | 1.0 | Training stability |
| `remat_policy` | full | Minimize HBM usage |

### 8.2 Checkpointing

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `enable_checkpointing` | true | Recovery from failures |
| `checkpoint_period` | 2000 | Save every 2K steps (5 checkpoints total) |
| `async_checkpointing` | true | Non-blocking saves |
| `save_checkpoint_on_completion` | true | Always save final state |

Checkpoints save to: `maxtext_output/gemma4-4b-c4-pretrain/checkpoints/`

### 8.3 Monitoring

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `enable_tensorboard` | true | Visual training metrics |
| `log_period` | 10 | Log every 10 steps |
| `eval_interval` | 500 | Evaluate on C4 validation every 500 steps |
| `eval_steps` | 20 | 20 eval batches per evaluation |

TensorBoard logs save to: `maxtext_output/gemma4-4b-c4-pretrain/tensorboard/`

**Launch TensorBoard:**
```bash
tensorboard --logdir=maxtext_output/gemma4-4b-c4-pretrain/tensorboard --port=6006
```

### 8.4 Dataset

| Parameter | Value |
|-----------|-------|
| `dataset_type` | hf (HuggingFace streaming) |
| `hf_path` | allenai/c4 |
| `hf_data_dir` | en (English) |
| `train_split` | train (~364M docs) |
| `hf_eval_split` | validation |
| `tokenizer_path` | google/gemma-2-2b (256K vocab) |

### 8.5 Training Command

```bash
source /home/yaacovneuer/ML-Capstone/LLM_Training/.venv/bin/activate

cd /home/yaacovneuer/ML-Capstone/LLM_Training/maxtext

python3 -m maxtext.trainers.pre_train.train \
  src/MaxText/configs/gemma4-4b-c4-pretrain.yml
```

### 8.6 Reproducibility

| Parameter | Value |
|-----------|-------|
| `data_shuffle_seed` | 42 |
| `init_weights_seed` | 42 |

---

## 9. Pre-Training Run (Active)

### 9.1 Launch Details

| Property | Value |
|----------|-------|
| **Started** | 2026-04-28 ~03:48 UTC |
| **tmux session** | `training` |
| **Log file** | `/home/yaacovneuer/ML-Capstone/LLM_Training/training_output.log` |
| **Checkpoints** | `maxtext_output/gemma4-4b-c4-pretrain/checkpoints/` |
| **TensorBoard** | `maxtext_output/gemma4-4b-c4-pretrain/tensorboard/` |
| **Estimated duration** | ~7.5 hours (10,000 steps × ~2.7s/step) |
| **Expected completion** | ~11:15 UTC |

The training was launched in a `tmux` session to survive SSH disconnects:

```bash
tmux new-session -d -s training "source .venv/bin/activate && \
  export HF_TOKEN=hf_<token> && \
  cd maxtext && \
  python3 -m maxtext.trainers.pre_train.train \
    src/MaxText/configs/gemma4-4b-c4-pretrain.yml \
    2>&1 | tee ../training_output.log; bash"
```

### 9.2 Early Training Metrics (First 8 Steps)

| Step | Loss | Perplexity | TFLOP/s | Tokens/s | Step Time |
|------|------|-----------|---------|----------|----------|
| 0 | 12.939 | 416,290 | 35.4 | 1,610 | 10.18s (compile) |
| 1 | 12.939 | 416,181 | 10,799 | 491,481 | 0.03s (cached) |
| 2 | 12.939 | 416,181 | 10,799 | 491,481 | 0.03s (cached) |
| 3 | 12.942 | 417,662 | 133.5 | 6,078 | 2.70s |
| 4 | 12.937 | 415,298 | 132.6 | 6,035 | 2.72s |
| 5 | 12.953 | 421,955 | 132.7 | 6,040 | 2.71s |
| 6 | 12.943 | 418,099 | 132.7 | 6,038 | 2.71s |
| 7 | 12.930 | 412,364 | 132.7 | 6,039 | 2.71s |
| 8 | 12.948 | 420,149 | 132.6 | 6,037 | 2.71s |

**Steady-state throughput**: ~133 TFLOP/s/device, ~6,038 tokens/s/device, ~2.71s per step.

The initial loss of ~12.94 is expected for a randomly-initialized model with 262K vocab (ln(262144) ≈ 12.48).

### 9.3 Monitoring Commands

```bash
# Reconnect to live training output
tmux attach -t training
# Detach: Ctrl+B then D

# Check latest progress
tail -5 /home/yaacovneuer/ML-Capstone/LLM_Training/training_output.log

# Check which step we're on
grep "completed step" /home/yaacovneuer/ML-Capstone/LLM_Training/training_output.log | tail -1

# Launch TensorBoard
tensorboard --logdir=maxtext_output/gemma4-4b-c4-pretrain/tensorboard --port=6006
```

---

## Change Log

| Date | Action | Files |
|------|--------|-------|
| 2026-04-28 | Installed `uv` v0.11.8 | `~/.local/bin/uv` |
| 2026-04-28 | Created Python 3.12.13 venv | `.venv/` |
| 2026-04-28 | Installed MaxText v0.2.1 `[tpu]` | `.venv/` |
| 2026-04-28 | Created lowercase symlink | `src/maxtext → src/MaxText` |
| 2026-04-28 | Configured HuggingFace token | `~/.bashrc` |
| 2026-04-28 | Verified Gemma tokenizer access | `google/gemma-2-2b` (256K vocab) |
| 2026-04-28 | Created Gemma4-4B model config | `configs/models/gemma4-4b-custom.yml` |
| 2026-04-28 | Registered model name | `configs/types.py` (line 239) |
| 2026-04-28 | Smoke test passed (5 steps, synthetic) | 3.542B params, 10.05 GB/chip |
| 2026-04-28 | Batch size optimization | Tested bs=4 (21.7 GB), bs=8 (29.4 GB) |
| 2026-04-28 | Created training config | `configs/gemma4-4b-c4-pretrain.yml` |
| 2026-04-28 | **Launched C4 pre-training** | tmux session `training`, ~7.5h ETA |
