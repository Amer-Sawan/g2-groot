"""Fine-tune π0.5 (openpi) on a g2-recorder dataset (LeRobot v2.1).

    pi05/train.sh <dataset> <run-dir> [steps]           (wrapper, sets the env)

Runs openpi's own norm-stats computation and training loop on a G2 config built from the
arguments; nothing in openpi is modified. Writes into <run-dir>:

    g2_pi05.json            the run spec (the server rebuilds the pipeline from it)
    g2_deploy.json          start pose + action ranges for the runner (from the dataset)
    <dataset-id>/           norm stats
    checkpoints/<step>/     params + norm stats, servable with pi05/serve.sh
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import pathlib
import shutil
import sys

OPENPI_DIR = pathlib.Path(
    os.environ.get("OPENPI_DIR", pathlib.Path(__file__).resolve().parent.parent / "third_party" / "openpi")
)


def _load_openpi_script(name: str):
    """Import openpi's scripts/<name>.py (not a package) without touching sys.path order."""
    spec = importlib.util.spec_from_file_location(f"openpi_{name}", OPENPI_DIR / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def check_dataset(path: pathlib.Path) -> None:
    info = path / "meta" / "info.json"
    if not info.exists():
        sys.exit(f"{path} is not a LeRobot dataset (no meta/info.json)")
    meta = json.loads(info.read_text())
    if meta.get("codebase_version") != "v2.1":
        sys.exit(f"{path}: codebase_version {meta.get('codebase_version')!r}, need 'v2.1'")
    if not (path / "meta" / "g2_deploy.json").exists():
        sys.exit(
            f"{path}/meta/g2_deploy.json missing — prepare the recording first:\n"
            f"  train/prepare_dataset.py --src <recording> --out {path}"
        )
    features = meta["features"]
    need = ["observation.state", "action", "observation.images.head_color",
            "observation.images.hand_left_color", "observation.images.hand_right_color"]
    missing = [k for k in need if k not in features]
    if missing:
        sys.exit(f"{path}: missing features {missing}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("dataset", type=pathlib.Path, help="prepared LeRobot v2.1 dataset folder")
    p.add_argument("run_dir", type=pathlib.Path, help="output folder for this run (new)")
    p.add_argument("--steps", type=int, default=10_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--action-horizon", type=int, default=30, help="steps per chunk (30 = 1 s)")
    p.add_argument("--lr", type=float, default=2.5e-5, help="peak learning rate")
    p.add_argument("--full", action="store_true",
                   help="full fine-tuning instead of LoRA (needs ~70 GB+ GPU memory)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--keep-every", type=int, default=5000, help="checkpoints at multiples are never deleted")
    p.add_argument("--resume", action="store_true", help="continue the run in <run-dir>")
    p.add_argument("--max-frames", type=int, default=None, help="norm stats from a sample (faster)")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--dummy-model", action="store_true", help=argparse.SUPPRESS)  # pipeline test only
    args = p.parse_args()

    dataset = args.dataset.resolve()
    run_dir = args.run_dir.resolve()
    check_dataset(dataset)
    # LeRobot reads $HF_LEROBOT_HOME/<repo_id> at import time: set it before openpi loads.
    os.environ["HF_LEROBOT_HOME"] = str(dataset.parent)
    import g2_pi05

    if args.resume:
        spec = g2_pi05.RunSpec.load(run_dir)
        if pathlib.Path(spec.dataset) != dataset:
            sys.exit(f"--resume: this run was trained on {spec.dataset}, not {dataset}")
    else:
        if run_dir.exists() and any(run_dir.iterdir()):
            sys.exit(f"{run_dir} exists and is not empty — choose a new run folder, or --resume")
        run_dir.mkdir(parents=True, exist_ok=True)
        spec = g2_pi05.RunSpec(
            run_dir=str(run_dir), dataset=str(dataset), steps=args.steps,
            batch_size=args.batch_size, action_horizon=args.action_horizon, lora=not args.full,
            lr=args.lr, num_workers=args.num_workers, save_every=args.save_every,
            keep_every=args.keep_every, wandb=args.wandb, dummy_model=args.dummy_model,
        )
        spec.save()
        shutil.copy(dataset / "meta" / g2_pi05.DEPLOY_FILE, run_dir / g2_pi05.DEPLOY_FILE)

    config = g2_pi05.make_train_config(spec)
    if args.resume:
        config = dataclasses.replace(config, resume=True)
    g2_pi05.register(config)

    stats = run_dir / spec.repo_id / "norm_stats.json"
    if not stats.exists():
        print(f"computing norm stats -> {stats}", flush=True)
        _load_openpi_script("compute_norm_stats").main(config.name, max_frames=args.max_frames)

    print(f"training {config.name}: {spec.steps} steps, batch {spec.batch_size}, "
          f"{'LoRA' if spec.lora else 'full'}{' (dummy model)' if spec.dummy_model else ''}", flush=True)
    train = _load_openpi_script("train")
    train.init_logging()
    train.main(config)
    print(f"done: {run_dir} (serve it with pi05/serve.sh {run_dir})")


if __name__ == "__main__":
    main()
