# Inference Log

## Goal

Run text generation from the trained MaxText checkpoint for the custom `gemma4-4b-custom` model.

Training details and the source checkpoint are documented in `TRAINING_LOG.md`. This file records the inference-side work needed to turn the training checkpoint into a usable decode checkpoint and then run generation successfully.

---

## Relevant Paths

- Project root: `/home/yaacovneuer/ML-Capstone/LLM_Training`
- MaxText repo: `/home/yaacovneuer/ML-Capstone/LLM_Training/maxtext`
- Training log: `/home/yaacovneuer/ML-Capstone/LLM_Training/TRAINING_LOG.md`
- Source training checkpoint:
  `gs://ml-capstone-2026-maxtext-richj-20260412/team-gemini/models/gemma4-4b-pretrain-base/step-9999/items`
- Output decode checkpoint:
  `gs://ml-capstone-2026-maxtext-richj-20260412/team-gemini/inference_ckpts/gemma4-4b-pretrain-base-decode/checkpoints/0/items`

---

## What Needed To Be Present First

Before inference worked, the following had to already be in place:

1. A completed MaxText training run with a readable full-state checkpoint.
2. A model config that exists in MaxText: `model_name=gemma4-4b-custom`.
3. Hugging Face tokenizer access configured with a non-empty `HF_TOKEN` environment variable.
4. Access to the tokenizer repo used for inference: `google/gemma-2-2b`.
5. A TPU VM environment with the MaxText codebase and Python environment already set up.
   - The project-level `.venv` (Python 3.12, JAX 0.9.2) must be used — the system Python 3.8
     does not have JAX or any MaxText dependencies installed.
   - `PYTHONPATH` must include `maxtext/src/` so that `python -m maxtext...` can resolve the package.
     The wrapper script handles both of these automatically.
6. GCS access to both the training checkpoint bucket and the inference output bucket.

Important note:

- `maxtext.inference.decode` does not consume the full training checkpoint directly.
- It requires a parameter-only decode checkpoint.

---

## What We Tried

### 1. Initial param-only conversion attempt with forced unroll

We first tried generating the decode checkpoint with:

- `force_unroll=true`

That failed with:

```text
ValueError: Missing layers in training_state or training_state_annotations.
```

Interpretation:

- The training checkpoint did load correctly.
- But this checkpoint layout did not contain the `layers` structure expected by MaxText's forced unroll path.
- So `force_unroll=true` was not the right choice for this checkpoint.

### 2. Successful param-only conversion without forced unroll

We reran conversion without `force_unroll=true`, and it succeeded.

Working command:

```bash
python3 -m maxtext.utils.generate_param_only_checkpoint \
  src/MaxText/configs/base.yml \
  run_name=gemma4-4b-pretrain-base-decode \
  base_output_directory=gs://ml-capstone-2026-maxtext-richj-20260412/team-gemini/inference_ckpts \
  model_name=gemma4-4b-custom \
  tokenizer_type=huggingface \
  tokenizer_path=google/gemma-2-2b \
  hf_access_token=${HF_TOKEN} \
  load_full_state_path=gs://ml-capstone-2026-maxtext-richj-20260412/team-gemini/models/gemma4-4b-pretrain-base/step-9999/items \
  async_checkpointing=false
```

Success output ended with:

```text
Successfully generated decode checkpoint at: gs://ml-capstone-2026-maxtext-richj-20260412/team-gemini/inference_ckpts/gemma4-4b-pretrain-base-decode/checkpoints/0/items
```

---

## Decode Attempts and What We Learned

### 3. Decode attempt with `scan_layers=false`

We then tried decode with `scan_layers=false`.

That failed.

The important clue was a large warning saying keys such as:

- `params/params/decoder/layers_0/...`
- `params/params/decoder/layers_1/...`
- etc.

were not loaded from the checkpoint.

Then decode crashed with a JAX type error involving `ShapeDtypeStruct`.

Interpretation:

- `scan_layers=false` made the decode model expect unscanned per-layer parameter names like `layers_0`, `layers_1`, etc.
- But the generated decode checkpoint was still in scanned layout.
- Therefore the checkpoint and inference model layout did not match.

### 4. Decode attempt with `scan_layers=true`

We changed decode to:

- `scan_layers=true`

This resolved the checkpoint layout mismatch.

That was the correct setting for this checkpoint.

### 5. Hugging Face token issue

After the layer-layout issue was fixed, the next failure was in tokenizer loading.

The root cause was that the Hugging Face tokenizer loader in MaxText passes:

```python
token=hf_access_token
```

to `transformers.AutoTokenizer.from_pretrained(...)`.

If `hf_access_token` is an empty string, Hugging Face can attempt to send an invalid header:

```text
Authorization: Bearer 
```

which causes an HTTP error.

So one requirement for working decode was:

- `HF_TOKEN` must be set to a real, non-empty token
- and `hf_access_token=${HF_TOKEN}` must be passed into the decode command

---

## Final Working Decode Command

This command worked:

```bash
python3 -m maxtext.inference.decode \
  src/MaxText/configs/base.yml \
  run_name=gemma4-4b-sample \
  base_output_directory=gs://ml-capstone-2026-maxtext-richj-20260412/team-gemini/inference_runs \
  model_name=gemma4-4b-custom \
  tokenizer_type=huggingface \
  tokenizer_path=google/gemma-2-2b \
  hf_access_token=${HF_TOKEN} \
  load_parameters_path=gs://ml-capstone-2026-maxtext-richj-20260412/team-gemini/inference_ckpts/gemma4-4b-pretrain-base-decode/checkpoints/0/items \
  per_device_batch_size=1 \
  max_prefill_predict_length=128 \
  max_target_length=256 \
  prompt="The capital of France is" \
  decode_sampling_temperature=0.8 \
  attention=dot_product \
  scan_layers=true \
  async_checkpointing=false
```

---

## Final Result

The model successfully ran end-to-end inference and produced output for the prompt.

Observed output:

```text
Input `The capital of France is` -> ` the capital of the Italian state of France. It is the capital of the Italian state of France. It is the capital of the Italian state of France.
The capital of France is the capital of the Italian state of France. It is the capital of the Italian state of France.
The capital of the Italian state of France is the capital of the Italian state of France. It is the capital of the Italian state of France.
The capital of the Italian state of France is the capital of the Italian state of France. It is the capital of the Italian state of France.
The capital of the Italian state of France is the capital`
```

Interpretation:

- Infrastructure and checkpoint conversion are working.
- The model is capable of generating tokens from the checkpoint.
- The output quality is poor and repetitive, which appears to be a model-quality issue rather than an inference plumbing issue.

---

## Key Takeaways

1. The full training checkpoint had to be converted into a param-only decode checkpoint first.
2. `force_unroll=true` was incorrect for this checkpoint and caused conversion failure.
3. The generated decode checkpoint remained compatible with `scan_layers=true`.
4. `scan_layers=false` caused a layout mismatch and decode failure.
5. `HF_TOKEN` had to be present and non-empty so Hugging Face tokenizer loading could succeed.
6. End-to-end decode is now confirmed working for this model/checkpoint.

---

## Recommended Repro Steps

If this needs to be repeated later, use this exact sequence:

1. Ensure `HF_TOKEN` is exported and non-empty.
2. Generate the param-only checkpoint using the successful conversion command above.
3. Run decode using the successful decode command above.
4. Keep `scan_layers=true` for this checkpoint unless the checkpoint format changes in a future run.

### Easier: use the wrapper script

`scripts/run_maxtext_inference.py` wraps both steps with the correct defaults pre-filled.
It automatically uses `.venv/bin/python` and sets `PYTHONPATH=maxtext/src`.

```bash
# One-off decode (decode checkpoint already exists):
export HF_TOKEN='hf_...'
python3 scripts/run_maxtext_inference.py decode --prompt "Your prompt here"

# Convert training checkpoint → decode checkpoint, then run decode in one shot:
python3 scripts/run_maxtext_inference.py all --prompt "Your prompt here"

# Preview the exact MaxText command without running it:
python3 scripts/run_maxtext_inference.py decode --dry-run --prompt "Your prompt here"
```

---

## Confirmed Re-run (2026-04-30)

The wrapper script was run against the existing decode checkpoint and produced successful output:

```text
Input `The capital of France is` -> ` the capital of the Italian state of France. ...`
```

This confirms the decode checkpoint at
`gs://ml-capstone-2026-maxtext-richj-20260412/team-gemini/inference_ckpts/gemma4-4b-pretrain-base-decode/checkpoints/0/items`
remains valid and the repro path is fully automated via `scripts/run_maxtext_inference.py`.

---

## Inference Series (2026-04-30)

Six prompts were run back-to-back via the wrapper script with identical settings:

- `temperature=0.8`, `max_prefill_predict_length=128`, `max_target_length=256`
- `scan_layers=true`, `attention=dot_product`, `per_device_batch_size=1`
- Decode checkpoint: `gemma4-4b-pretrain-base-decode/checkpoints/0/items`

### Results

**Prompt 1:** `The capital of France is`
```
the capital of the Italian state of France. It is the capital of the Italian state of France.
It is the capital of the Italian state of France.
```

**Prompt 2:** `Once upon a time in a land far away`
```
, the world was a place of great beauty and beauty. The world was a place of great beauty and
beauty. The world was a place of great beauty and beauty. [repeats]
```

**Prompt 3:** `The theory of relativity states that`
```
the universe is a system of systems of systems of systems of systems of systems of systems of
systems of systems [...] [repeats to max_target_length]
```

**Prompt 4:** `Artificial intelligence will`
```
be the next big thing in the world of AI.
```

**Prompt 5:** `The best way to learn a new language is`
```
to learn a new language.
```

**Prompt 6:** `In the year 2050`
```
, the United States was the world's largest economy. It was the world's largest economy, and
the world's largest economy. It was the world's largest economy, and the world's largest
economy. [repeats]
```

### Observations

- All 6 inferences completed successfully with exit code 0.
- The model consistently falls into **repetition loops**, which is the dominant failure mode
  across all prompts. This is consistent with the pre-training checkpoint not having
  undergone any RLHF, instruction tuning, or repetition-penalty decoding.
- Short-stopping responses (Prompts 4 and 5) show the model can terminate generation early
  and produce grammatically plausible completions, but they are shallow/tautological.
- Factual grounding is weak (e.g. France's capital described as an "Italian state"), which
  is expected at this stage of training.
- Infrastructure is solid: checkpoint loading, tokenizer, and TPU decode all ran without
  errors across all 6 runs.

### Next Steps (if quality is a goal)

- Apply repetition penalty (`decode_sampling_repetition_penalty`) to reduce looping.
- Run post-training / instruction fine-tuning (see `gemma4-4b-fingpt-posttrain.yml`).
- Experiment with lower temperature or top-p/top-k sampling.
