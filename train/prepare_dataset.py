"""Turn a g2-recorder dataset (LeRobot v2.1) into a GR00T N1.7 training dataset.

The recorder already writes LeRobot v2.1, the format GR00T reads natively, so
no conversion is needed. This script makes a prepared copy (the recording
itself is never modified) and then:

  1. checks the camera set matches the G2 embodiment (3 colour cameras),
  2. writes meta/modality.json (the G2 slot map: which state/action columns
     belong to which body part, and which video is which view),
  3. fills in the v2.1 layout keys GR00T's stats loader reads,
  4. re-encodes the cameras so every view has one size (640x400). GR00T stacks
     the views into one tensor, so mixed sizes (640x400 head vs 1280x1056
     hands) crash the first batch. g2_runner.py applies the same plain resize
     to live frames, so training and inference see the same images,
  5. computes GR00T's normalisation stats (incl. relative-action stats),
  6. writes meta/g2_deploy.json: start pose and action ranges that
     g2_runner.py uses for its pre-flight check and safety clamps.

Usage (from the repo root, with the GR00T env from train/setup.sh):

    third_party/Isaac-GR00T/.venv/bin/python train/prepare_dataset.py \
        --src /data/datasets/pick-cube-v1 --out /data/prepared/pick-cube-v1
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
EMBODIMENT_DIR = REPO_ROOT / "embodiment"
MODALITY_JSON = EMBODIMENT_DIR / "modality.json"
MODALITY_CONFIG = EMBODIMENT_DIR / "g2_modality_config.py"
DEFAULT_GROOT_DIR = REPO_ROOT / "third_party" / "Isaac-GR00T"

EMBODIMENT_TAG = "NEW_EMBODIMENT"
ROBOT_TYPE = "agibot_g2"
DEPLOY_FILE = "g2_deploy.json"

V21_INFO_DEFAULTS: dict[str, object] = {
    "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
    "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    "chunks_size": 1000,
}


# --------------------------------------------------------------------------- info


def read_info(root: Path) -> dict:
    return json.loads((root / "meta" / "info.json").read_text())


def write_info(root: Path, info: dict) -> None:
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=4))


def video_features(info: dict) -> dict[str, dict]:
    return {k: f for k, f in info.get("features", {}).items() if f.get("dtype") == "video"}


def backfill_layout_keys(info: dict) -> dict:
    defaults = {**V21_INFO_DEFAULTS, "splits": {"train": f"0:{info.get('total_episodes', 0)}"}}
    return {**info, **{k: v for k, v in defaults.items() if k not in info}}


# ----------------------------------------------------------------------- checks


def check_source(src: Path) -> dict:
    info = read_info(src)
    version = str(info.get("codebase_version", ""))
    if not version.startswith("v2.1"):
        sys.exit(
            f"{src}: codebase_version is {version!r}; record with "
            "G2_REC__DATASET_FORMAT=v2.1 (the recorder default)"
        )
    if int(info.get("total_episodes", 0)) == 0:
        sys.exit(f"{src}: no episodes — record and finalize at least one episode first")
    return info


def check_cameras(info: dict) -> None:
    """The recording must carry exactly the cameras the embodiment consumes."""
    modality = json.loads(MODALITY_JSON.read_text())
    expected = {v["original_key"] for v in modality["video"].values()}
    recorded = set(video_features(info))
    if recorded != expected:
        sys.exit(
            "camera set mismatch:\n"
            f"  recorded: {sorted(recorded)}\n"
            f"  expected: {sorted(expected)}\n"
            "Record with G2_REC__CAMERA_KEYS=head_color,hand_left_color,hand_right_color "
            "(the recorder default)."
        )


# -------------------------------------------------------------- camera geometry


def video_geometry(feature: dict) -> tuple[int, int] | None:
    """(width, height) of a video feature; the recorder's `names` give the axis order."""
    shape = feature.get("shape") or []
    if len(shape) != 3:
        return None
    names = feature.get("names")
    if isinstance(names, list) and len(names) == 3:
        lowered = [str(n).lower() for n in names]
        if {"height", "width"} <= set(lowered):
            return int(shape[lowered.index("width")]), int(shape[lowered.index("height")])
    if shape[0] in (1, 3):
        return int(shape[2]), int(shape[1])
    return int(shape[1]), int(shape[0])


def camera_scale_plan(info: dict) -> dict[str, tuple[int, int]]:
    """{video_key: (w, h)} for every stream that must be scaled to the smallest view."""
    sizes = {k: g for k, f in video_features(info).items() if (g := video_geometry(f))}
    if len(set(sizes.values())) <= 1:
        return {}
    target = min(sizes.values(), key=lambda wh: wh[0] * wh[1])
    return {key: target for key, size in sizes.items() if size != target}


def rescaled_shape(feature: dict, width: int, height: int) -> list[int]:
    shape = list(feature.get("shape") or [])
    names = feature.get("names")
    channels_first = (
        str(names[0]).lower() == "channels"
        if isinstance(names, list) and len(names) == 3
        else len(shape) == 3 and shape[0] in (1, 3)
    )
    if channels_first:
        return [shape[0], height, width]
    return [height, width, 3]


def run_streaming(argv: list[str], label: str, cwd: Path | None = None) -> None:
    proc = subprocess.Popen(
        argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    tail: deque[str] = deque(maxlen=40)
    for line in proc.stdout:  # type: ignore[union-attr]
        print(line, end="", flush=True)
        tail.append(line)
    if proc.wait() != 0:
        raise RuntimeError(f"{label} failed (rc={proc.returncode}):\n{''.join(tail)}")


def rescale_video(mp4: Path, width: int, height: int) -> None:
    """Plain scale (no crop, aspect not preserved) — g2_runner.py does the same."""
    tmp = mp4.with_suffix(".tmp.mp4")
    run_streaming(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-i", str(mp4),
            "-vf", f"scale={width}:{height}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-an", str(tmp),
        ],
        label=f"ffmpeg rescale of {mp4}",
    )
    tmp.replace(mp4)


def normalize_camera_geometry(root: Path) -> None:
    info = read_info(root)
    plan = camera_scale_plan(info)
    for key, (width, height) in plan.items():
        mp4s = sorted((root / "videos").glob(f"chunk-*/{key}/episode_*.mp4"))
        if not mp4s:
            raise FileNotFoundError(f"no videos for {key} under {root / 'videos'}")
        print(f"scaling {key} to {width}x{height} ({len(mp4s)} videos)", flush=True)
        for mp4 in mp4s:
            rescale_video(mp4, width, height)
        feature = info["features"][key]
        feature["shape"] = rescaled_shape(feature, width, height)
        if isinstance(feature.get("info"), dict):
            feature["info"]["video.width"] = width
            feature["info"]["video.height"] = height
    if plan:
        write_info(root, info)


# ------------------------------------------------------------------------ stats


def regen_stats(root: Path, groot_dir: Path) -> None:
    python = groot_dir / ".venv" / "bin" / "python"
    run_streaming(
        [
            str(python), "-m", "gr00t.data.stats",
            "--dataset-path", str(root),
            "--embodiment-tag", EMBODIMENT_TAG,
            "--modality-config-path", str(MODALITY_CONFIG),
        ],
        label="GR00T stats",
        cwd=groot_dir,
    )


# ------------------------------------------------------------------ deploy meta


def load_frames(root: Path) -> pd.DataFrame:
    files = sorted((root / "data").glob("chunk-*/episode_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no episode parquet under {root / 'data'}")
    return pd.concat(
        [pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state", "action"])
         for f in files],
        ignore_index=True,
    )


def write_deploy_meta(root: Path, info: dict) -> Path:
    """Start pose + action ranges the runner checks against on the robot."""
    frames = load_frames(root)
    state = np.stack(frames["observation.state"].to_numpy()).astype(np.float64)
    action = np.stack(frames["action"].to_numpy()).astype(np.float64)
    first = frames.groupby("episode_index")["frame_index"].idxmin()
    start = state[first.to_numpy()]

    tasks = [
        json.loads(line)["task"]
        for line in (root / "meta" / "tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    meta = {
        "fps": int(info["fps"]),
        "joint_names": info["features"]["observation.state"]["names"],
        "instructions": tasks,
        "episodes": int(len(start)),
        "start_pose": {"mean": start.mean(0).tolist(), "std": start.std(0).tolist()},
        "action_range": {"min": action.min(0).tolist(), "max": action.max(0).tolist()},
        "state_range": {"min": state.min(0).tolist(), "max": state.max(0).tolist()},
    }
    path = root / "meta" / DEPLOY_FILE
    path.write_text(json.dumps(meta, indent=2))
    return path


# ------------------------------------------------------------------------- main


def prepare(src: Path, out: Path, groot_dir: Path, skip_stats: bool) -> None:
    info = check_source(src)
    check_cameras(info)

    if out.exists():
        sys.exit(f"{out} already exists — choose a new --out (prepared data is never overwritten)")
    print(f"copying {src} -> {out}", flush=True)
    shutil.copytree(
        src, out,
        ignore=lambda _d, names: [n for n in names if n.startswith(".") or n == "images"],
    )

    shutil.copy(MODALITY_JSON, out / "meta" / "modality.json")
    info = backfill_layout_keys({**read_info(out), "robot_type": ROBOT_TYPE})
    write_info(out, info)

    normalize_camera_geometry(out)
    if skip_stats:
        print("skipping stats (GR00T computes them on the fly at training start)")
    else:
        regen_stats(out, groot_dir)

    deploy = write_deploy_meta(out, read_info(out))
    print(f"\nprepared: {out}\n  episodes: {info['total_episodes']}  frames: "
          f"{info['total_frames']}\n  deploy meta: {deploy}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--src", required=True, type=Path, help="recorded dataset (g2-recorder output)")
    p.add_argument("--out", required=True, type=Path, help="where the prepared copy goes (new dir)")
    p.add_argument("--groot-dir", type=Path, default=DEFAULT_GROOT_DIR)
    p.add_argument("--skip-stats", action="store_true", help="skip GR00T stats (debug only)")
    args = p.parse_args()
    prepare(args.src.resolve(), args.out.resolve(), args.groot_dir.resolve(), args.skip_stats)


if __name__ == "__main__":
    main()
