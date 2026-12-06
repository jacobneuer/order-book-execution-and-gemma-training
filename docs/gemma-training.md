# Gemma pretraining and inference

The team configured an approximately four-billion-parameter Gemma model for C4 pretraining with MaxText on a Google Cloud TPU v4-8 VM. The [training log](../LLM_Training/TRAINING_LOG.md) records environment setup, sharding, batch-size experiments, and checkpointing changes made under memory and storage constraints.

## From training checkpoint to generated text

1. **Pretrain.** Use the model and run configuration documented in the training log. The recorded MaxText environment used Python 3.12 on the TPU VM.
2. **Convert.** Export a parameter-only checkpoint from the training checkpoint. The [inference log](../LLM_Training/INFERENCE_LOG.md) documents the successful conversion without forced parameter unrolling.
3. **Decode.** Load the converted checkpoint with the corresponding model configuration and tokenizer, then generate text from a prompt.

The [inference wrapper](../LLM_Training/scripts/run_maxtext_inference.py) exposes these steps as `convert`, `decode`, and `all`. From the repository root, inspect its options before configuring your own run:

```bash
python LLM_Training/scripts/run_maxtext_inference.py convert --help
python LLM_Training/scripts/run_maxtext_inference.py decode --help
```

A full run requires a compatible MaxText environment, a tokenizer and input checkpoint you can access, and writable storage for new outputs. Set the checkpoint and output paths for your environment. On macOS, the vendored MaxText paths can collide on a case-insensitive filesystem. Use a case-sensitive checkout for the cloud workflow.

## Recorded outcome

The converted checkpoint generated text end to end. The output was repetitive, so the experiment demonstrated that the checkpoint could be converted and decoded while leaving generation quality unresolved. The inference log records the successful run and its qualitative output.
