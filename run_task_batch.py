from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the workflow for each patient under MIMIC-IV/<task>.")
    parser.add_argument("task", help="Task name (e.g., ICD).")
    parser.add_argument(
        "--patient_root",
        type=Path,
        default=None,
        help="Override the automatically derived patient root directory.",
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=Path("runs"),
        help="Base output directory (default: runs).",
    )
    parser.add_argument(
        "--llm_provider",
        default="vllm",
        help="Provider passed to CLI.",
    )
    parser.add_argument(
        "--llm_model",
        default="Qwen-flash",
        help="LLM model identifier.",
    )
    parser.add_argument("--llm_endpoint", help="Optional LLM endpoint override.")
    parser.add_argument(
        "--vision_model",
        default="Qwen3-VL-8B",
        help="Vision model identifier (default: Qwen3-VL-8B).",
    )
    parser.add_argument(
        "--vision_base_url",
        default="https://localhost:8000/v1",
        help="Vision model base URL.",
    )
    parser.add_argument(
        "--llm_use_chat_completion",
        action="store_true",
        help="Force chat-completion endpoint for providers that support both modes.",
    )
    parser.add_argument(
        "--llm_max_tokens",
        type=int,
        help="Override maximum tokens returned by the LLM backend.",
    )
    parser.add_argument(
        "--llm_temperature",
        type=float,
        help="Override sampling temperature for the LLM backend.",
    )
    parser.add_argument(
        "--extra_cli_args",
        nargs=argparse.REMAINDER,
        help="Additional CLI arguments appended verbatim after '--'.",
    )
    parser.add_argument(
        "--max_concurrency",
        type=int,
        default=1,
        help="Maximum number of patients processed simultaneously (default: 1).",
    )
    return parser.parse_args()


DATASET_BASE = Path("/data0/medical_dataset/MIMIC-IV-Unpair")
TASK_PATIENT_DIRS = {
    "icd": "ICD_subjects",
    "mortality": "mortality_subjects",
    "readmission": "readmission_subjects",
    "longstay": "longstay_subjects",
}
API_KEYS = {
    # DMX
    "VLM_API_KEY": "dummy-key",
    "LLM_API_KEY": "dummy-key",
}

for key, value in API_KEYS.items():
    os.environ.setdefault(key, value)


def _resolve_patient_root(task: str, override: Path | None) -> Path:
    if override:
        return override
    task_key = task.lower()
    subdir = TASK_PATIENT_DIRS.get(task_key, f"{task_key}_subjects")
    return DATASET_BASE / subdir


def _build_cli_command(
    patient_id: str,
    patient_dir: Path,
    task: str,
    output_dir: Path,
    args: argparse.Namespace,
) -> list[str]:
    cmd: list[str] = [
        sys.executable,
        "-m",
        "src.cli",
        "--patient_id",
        patient_id,
        "--task",
        task,
        "--patient_dir",
        str(patient_dir),
        "--output",
        str(output_dir),
        "--llm_provider",
        args.llm_provider,
    ]
    if args.llm_model:
        cmd.extend(["--llm_model", args.llm_model])
    if args.llm_temperature is not None:
        cmd.extend(["--llm_temperature", str(args.llm_temperature)])
    if args.llm_endpoint:
        cmd.extend(["--llm_endpoint", args.llm_endpoint])
    if args.vision_model:
        cmd.extend(["--vision_model", args.vision_model])
    if args.vision_base_url:
        cmd.extend(["--vision_base_url", args.vision_base_url])
    if args.llm_use_chat_completion:
        cmd.append("--llm_use_chat_completion")
    if args.llm_max_tokens is not None:
        cmd.extend(["--llm_max_tokens", str(args.llm_max_tokens)])
    if args.extra_cli_args:
        cmd.extend(args.extra_cli_args)
    return cmd


def main() -> int:
    args = _parse_args()
    task_label = args.task.lower()
    patient_root = _resolve_patient_root(args.task, args.patient_root)
    if not patient_root.exists():
        print(f"[skip] Task directory not found: {patient_root}")
        return 1

    patient_dirs = sorted(p for p in patient_root.glob("p_*") if p.is_dir())
    if not patient_dirs:
        print(f"[skip] No patient directories under {patient_root}")
        return 1

    jobs: list[tuple[str, list[str]]] = []
    for patient_dir in patient_dirs:
        patient_id = patient_dir.name
        output_dir = args.output_root / task_label / patient_id
        if output_dir.exists():
            print(f"[skip] Output already exists for {patient_id}, skipping.")
            continue
        output_dir.mkdir(parents=True, exist_ok=True)
        cmd = _build_cli_command(patient_id, patient_dir, task_label, output_dir, args)
        jobs.append((patient_id, cmd))

    if not jobs:
        print("[done] No pending patients to process.")
        return 0

    max_concurrency = max(1, args.max_concurrency)
    asyncio.run(_run_in_batches(jobs, max_concurrency))
    return 0


async def _run_in_batches(jobs: list[tuple[str, list[str]]], max_concurrency: int) -> None:
    semaphore = asyncio.Semaphore(max_concurrency)

    async def _runner(patient_id: str, cmd: list[str]) -> None:
        async with semaphore:
            print(f"[run] {' '.join(cmd)}")
            try:
                process = await asyncio.create_subprocess_exec(*cmd)
            except Exception as exc:  # pragma: no cover - defensive fallback
                print(f"[warn] Failed to start workflow for {patient_id}: {exc}")
                return
            returncode = await process.wait()
            if returncode != 0:
                print(f"[warn] Patient {patient_id} failed with code {returncode}")

    tasks = [asyncio.create_task(_runner(patient_id, cmd)) for patient_id, cmd in jobs]
    if not tasks:
        return
    await asyncio.gather(*tasks)


if __name__ == "__main__":
    raise SystemExit(main())
