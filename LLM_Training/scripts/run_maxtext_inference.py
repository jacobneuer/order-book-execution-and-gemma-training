#!/usr/bin/env python3
"""Helper for generating a MaxText decode checkpoint and running inference."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


DEFAULT_CONFIG = "src/MaxText/configs/base.yml"
DEFAULT_MODEL_NAME = "gemma4-4b-custom"
DEFAULT_TOKENIZER_TYPE = "huggingface"
DEFAULT_TOKENIZER_PATH = "google/gemma-2-2b"
DEFAULT_TRAINING_STATE_PATH = (
    "gs://ml-capstone-2026-maxtext-richj-20260412/"
    "team-gemini/models/gemma4-4b-pretrain-base/step-9999/items"
)
DEFAULT_INFERENCE_CKPT_DIR = (
    "gs://ml-capstone-2026-maxtext-richj-20260412/"
    "team-gemini/inference_ckpts"
)
DEFAULT_INFERENCE_RUN_DIR = (
    "gs://ml-capstone-2026-maxtext-richj-20260412/"
    "team-gemini/inference_runs"
)
DEFAULT_CONVERT_RUN_NAME = "gemma4-4b-pretrain-base-decode"
DEFAULT_DECODE_RUN_NAME = "gemma4-4b-sample"
DEFAULT_PROMPT = "The capital of France is"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def resolve_hf_token(cli_token: str | None, dry_run: bool = False) -> str:
    token = cli_token or os.environ.get("HF_TOKEN")
    if dry_run and not token:
        return "${HF_TOKEN}"
    if not token:
        raise SystemExit(
            "Missing Hugging Face token. Pass --hf-token or export HF_TOKEN first."
        )
    return token


def build_decode_checkpoint_path(base_output_directory: str, run_name: str) -> str:
    return f"{base_output_directory.rstrip('/')}/{run_name}/checkpoints/0/items"


def venv_python(project_root: Path) -> str:
    """Return the .venv Python interpreter if present, otherwise sys.executable."""
    venv_py = project_root / ".venv" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def run_command(command: list[str], cwd: Path, dry_run: bool) -> None:
    printable = " ".join(command)
    print(f"\n[run] {printable}\n")
    if dry_run:
        return
    # Ensure maxtext/src is on PYTHONPATH so `python -m maxtext...` resolves.
    env = os.environ.copy()
    src_path = str(cwd / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}:{existing}" if existing else src_path
    subprocess.run(command, cwd=cwd, check=True, env=env)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--tokenizer-type", default=DEFAULT_TOKENIZER_TYPE)
    parser.add_argument("--tokenizer-path", default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--async-checkpointing", choices=("true", "false"), default="false")
    parser.add_argument("--dry-run", action="store_true")


def convert_command(args: argparse.Namespace) -> list[str]:
    hf_token = resolve_hf_token(args.hf_token, dry_run=args.dry_run)
    return [
        venv_python(repo_root()),
        "-m",
        "maxtext.utils.generate_param_only_checkpoint",
        args.config,
        f"run_name={args.run_name}",
        f"base_output_directory={args.base_output_directory}",
        f"model_name={args.model_name}",
        f"tokenizer_type={args.tokenizer_type}",
        f"tokenizer_path={args.tokenizer_path}",
        f"hf_access_token={hf_token}",
        f"load_full_state_path={args.load_full_state_path}",
        f"async_checkpointing={args.async_checkpointing}",
    ]


def decode_command(args: argparse.Namespace) -> list[str]:
    hf_token = resolve_hf_token(args.hf_token, dry_run=args.dry_run)
    load_parameters_path = args.load_parameters_path or build_decode_checkpoint_path(
        args.checkpoint_base_output_directory, args.checkpoint_run_name
    )
    return [
        venv_python(repo_root()),
        "-m",
        "maxtext.inference.decode",
        args.config,
        f"run_name={args.run_name}",
        f"base_output_directory={args.base_output_directory}",
        f"model_name={args.model_name}",
        f"tokenizer_type={args.tokenizer_type}",
        f"tokenizer_path={args.tokenizer_path}",
        f"hf_access_token={hf_token}",
        f"load_parameters_path={load_parameters_path}",
        f"per_device_batch_size={args.per_device_batch_size}",
        f"max_prefill_predict_length={args.max_prefill_predict_length}",
        f"max_target_length={args.max_target_length}",
        f'prompt={args.prompt}',
        f"decode_sampling_temperature={args.decode_sampling_temperature}",
        f"attention={args.attention}",
        f"scan_layers={'true' if args.scan_layers else 'false'}",
        f"async_checkpointing={args.async_checkpointing}",
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run MaxText checkpoint conversion and inference with a simpler CLI."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    convert = subparsers.add_parser(
        "convert", help="Generate a parameter-only decode checkpoint from training state."
    )
    add_common_args(convert)
    convert.add_argument("--run-name", default=DEFAULT_CONVERT_RUN_NAME)
    convert.add_argument(
        "--base-output-directory", default=DEFAULT_INFERENCE_CKPT_DIR
    )
    convert.add_argument(
        "--load-full-state-path", default=DEFAULT_TRAINING_STATE_PATH
    )

    decode = subparsers.add_parser("decode", help="Run decode from a parameter-only checkpoint.")
    add_common_args(decode)
    decode.add_argument("--run-name", default=DEFAULT_DECODE_RUN_NAME)
    decode.add_argument("--base-output-directory", default=DEFAULT_INFERENCE_RUN_DIR)
    decode.add_argument(
        "--checkpoint-base-output-directory", default=DEFAULT_INFERENCE_CKPT_DIR
    )
    decode.add_argument("--checkpoint-run-name", default=DEFAULT_CONVERT_RUN_NAME)
    decode.add_argument("--load-parameters-path", default=None)
    decode.add_argument("--per-device-batch-size", default="1")
    decode.add_argument("--max-prefill-predict-length", default="128")
    decode.add_argument("--max-target-length", default="256")
    decode.add_argument("--prompt", default=DEFAULT_PROMPT)
    decode.add_argument("--decode-sampling-temperature", default="0.8")
    decode.add_argument("--attention", default="dot_product")
    decode.add_argument("--scan-layers", type=parse_bool, default=True)

    all_parser = subparsers.add_parser(
        "all", help="Generate the decode checkpoint and then immediately run decode."
    )
    add_common_args(all_parser)
    all_parser.add_argument("--convert-run-name", default=DEFAULT_CONVERT_RUN_NAME)
    all_parser.add_argument(
        "--checkpoint-base-output-directory", default=DEFAULT_INFERENCE_CKPT_DIR
    )
    all_parser.add_argument(
        "--load-full-state-path", default=DEFAULT_TRAINING_STATE_PATH
    )
    all_parser.add_argument("--decode-run-name", default=DEFAULT_DECODE_RUN_NAME)
    all_parser.add_argument("--decode-base-output-directory", default=DEFAULT_INFERENCE_RUN_DIR)
    all_parser.add_argument("--per-device-batch-size", default="1")
    all_parser.add_argument("--max-prefill-predict-length", default="128")
    all_parser.add_argument("--max-target-length", default="256")
    all_parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    all_parser.add_argument("--decode-sampling-temperature", default="0.8")
    all_parser.add_argument("--attention", default="dot_product")
    all_parser.add_argument("--scan-layers", type=parse_bool, default=True)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    cwd = repo_root() / "maxtext"

    if args.command == "convert":
        run_command(convert_command(args), cwd=cwd, dry_run=args.dry_run)
        print("Decode checkpoint path:")
        print(build_decode_checkpoint_path(args.base_output_directory, args.run_name))
        return 0

    if args.command == "decode":
        run_command(decode_command(args), cwd=cwd, dry_run=args.dry_run)
        return 0

    convert_args = argparse.Namespace(
        config=args.config,
        model_name=args.model_name,
        tokenizer_type=args.tokenizer_type,
        tokenizer_path=args.tokenizer_path,
        hf_token=args.hf_token,
        async_checkpointing=args.async_checkpointing,
        dry_run=args.dry_run,
        run_name=args.convert_run_name,
        base_output_directory=args.checkpoint_base_output_directory,
        load_full_state_path=args.load_full_state_path,
    )
    run_command(convert_command(convert_args), cwd=cwd, dry_run=args.dry_run)

    decode_args = argparse.Namespace(
        config=args.config,
        model_name=args.model_name,
        tokenizer_type=args.tokenizer_type,
        tokenizer_path=args.tokenizer_path,
        hf_token=args.hf_token,
        async_checkpointing=args.async_checkpointing,
        dry_run=args.dry_run,
        run_name=args.decode_run_name,
        base_output_directory=args.decode_base_output_directory,
        checkpoint_base_output_directory=args.checkpoint_base_output_directory,
        checkpoint_run_name=args.convert_run_name,
        load_parameters_path=None,
        per_device_batch_size=args.per_device_batch_size,
        max_prefill_predict_length=args.max_prefill_predict_length,
        max_target_length=args.max_target_length,
        prompt=args.prompt,
        decode_sampling_temperature=args.decode_sampling_temperature,
        attention=args.attention,
        scan_layers=args.scan_layers,
    )
    run_command(decode_command(decode_args), cwd=cwd, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
