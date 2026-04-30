# FinGPT Post-Training — Quick Instructions

Purpose: run post-training of the Gemma4-4B pretrained model on the FinGPT dataset, write a separate timestamped run log, and store checkpoints & TensorBoard logs in GCS.

Prerequisites
- Python 3.12 virtualenv activated (project `.venv` recommended).
- Install the post-training extras so `tunix` is available:
```bash
cd /home/eitant/ML-Capstone/LLM_Training/maxtext
uv pip install -e ".[tpu-post-train]" --resolution=lowest
install_tpu_post_train_extra_deps
```
- `gsutil` and `gcloud` available and authenticated for the target GCS bucket.
- TPU or VM with access to the pretrained checkpoint in GCS.
- MaxText installed in `.venv` (see project README in `LLM_Training/maxtext`).

Quick checklist
- Ensure the GCS bucket exists and you have write permissions.
- Place or point `--fingpt-path` to the FinGPT dataset (local path or `gs://...`).
- Confirm the pretrained checkpoint path (e.g., `gs://.../checkpoints/checkpoint-7500`).

Using the Hugging Face FinGPT dataset
- If you want to use a Hugging Face-hosted FinGPT dataset, pass `--use-hf --hf-id <HF_DATASET_ID>` to the script.
- Example HF dataset IDs include `FinGPT/fingpt-sentiment-train` or `FinGPT/fingpt-finred` — check https://huggingface.co/FinGPT under "Datasets" for available IDs.



Module-style run (matches TRAINING_LOG.md style)
```bash
python3 -m maxtext.trainers.post_train.sft.train_sft \
  src/MaxText/configs/post_train/sft.yml \
  run_name=gemma4-4b-fingpt-posttrain \
  model_name=gemma4-4b-custom \
  base_output_directory=gs://ml-capstone-2026-maxtext-richj-20260412/team-gemini/runs/gemma4-4b-fingpt-posttrain \
  dataset_type=hf \
  hf_path=FinGPT/fingpt-sentiment-train \
  train_split=train \
  hf_eval_split=validation \
  train_data_columns=['messages'] \
  eval_data_columns=['messages'] \
  per_device_batch_size=4 \
  max_target_length=2048 \
  steps=5 \
  load_parameters_path=gs://ml-capstone-2026-maxtext-richj-20260412/team-gemini/runs/gemma4-4b-c4-pretrain/checkpoints/checkpoint-7500 \
  tokenizer_path=google/gemma-2-2b
```
```

What the script does
- Activates `.venv` if available.
- Calls the MaxText trainer with `configs/gemma4-4b-fingpt-posttrain.yml` and runtime overrides.
- Writes a timestamped log to `scripts/logs/posttrain_fingpt_<TIMESTAMP>.log`.
- Directs checkpoints and TensorBoard logs to the supplied `--gcs-out` location.

Smoke test (recommended)
- Run a short smoke test to verify GCS checkpointing and logging:
```bash
./scripts/run_posttrain_fingpt.sh --fingpt-path /tmp/small-fingpt --gcs-out gs://my-bucket/test-runs --pretrained-checkpoint <checkpoint> --steps 5 --batch 1
```

TensorBoard (GCS)
- You can point TensorBoard at the GCS logdir directly:
```bash
tensorboard --logdir gs://ml-capstone-2026-maxtext-richj-20260412/team-gemini/runs/gemma4-4b-fingpt-posttrain/tensorboard --port 6006
```
- Or copy logs locally with `gsutil -m cp -r gs://... /local/path` then run TensorBoard locally.

Notes and tips
- The built-in SFT runner expects the config file first, then `key=value` overrides.
- Use `load_parameters_path=...` to load the pretrained checkpoint for post-training.
- Use `--log-dir` to keep each training run in a separate user-owned log folder; this avoids confusion with TPU driver logs under `/tmp/tpu_logs`.
- If the chosen FinGPT dataset does not use a `messages` column, update `train_data_columns` and `eval_data_columns` to match the dataset schema.
- If running on TPU, ensure the service account and VM have the `storage.objectAdmin` permission for the bucket.
- Monitor free disk space on the VM; the script writes only logs locally but training may produce temporary local files depending on MaxText/Orbax settings.
- If you see `Could not open the log file '/tmp/tpu_logs/... Permission denied'`, check whether the TPU driver log symlink points to a file owned by a different account. The current shell user can inspect it with `ls -l /tmp/tpu_logs` and open the target directly, but a stale symlink from a previous TPU session may need a VM reset or a fresh TPU start.

Support
- If you want, I can run a smoke test (5 steps) now to validate GCS checkpointing — say the word and provide the checkpoint and GCS path.
