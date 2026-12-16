"""GR00T N1.7 policy server for the AgiBot G2.

Loads a fine-tuned checkpoint and serves action chunks over HTTP:

  GET  /health                     -> {status, checkpoint, action_horizon, state_dim, views, ...}
  GET  /deploy                     -> the checkpoint's g2_deploy.json (start pose, action ranges)
  POST /act  (application/msgpack) -> {actions: float32 (action_horizon, 16)}

/act request body (msgpack, numpy arrays via msgpack-numpy):
  {
    "video.head":  uint8 (400, 640, 3),   # RGB, plain-resized to 640x400 like training
    "video.left":  uint8 (400, 640, 3),
    "video.right": uint8 (400, 640, 3),
    "state":       float32 (24,),         # g2-recorder joint order
    "instruction": str,
    # optional — real-time chunking against the previous chunk:
    "rtc":   {"rtc_overlap_steps": int, "rtc_frozen_steps": int, "rtc_ramp_rate": float},
    "reset": bool,                        # drop the cached chunk (start of a session)
  }

Action columns: left_arm(7), left_gripper(1), right_arm(7), right_gripper(1) — absolute
joint targets in radians.

The RTC cache makes /act stateful: ONE client (one robot) at a time.

  serve/serve.sh <checkpoint-dir> [--host 0.0.0.0] [--port 8100]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import threading
import time
from pathlib import Path
from typing import Any

import msgpack
import msgpack_numpy
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool

from rtc_policy import RtcGr00tPolicy

log = logging.getLogger("g2_policy_server")

DEPLOY_FILE = "g2_deploy.json"

# 24-D state layout (g2-recorder order / embodiment/modality.json).
STATE_GROUPS: list[tuple[str, int]] = [
    ("waist", 5),
    ("head", 3),
    ("left_arm", 7),
    ("left_gripper", 1),
    ("right_arm", 7),
    ("right_gripper", 1),
]
STATE_DIM = sum(dim for _, dim in STATE_GROUPS)
CONTRACT_ACTION_KEYS = ("left_arm", "left_gripper", "right_arm", "right_gripper")
STATE_SPANS: dict[str, tuple[int, int]] = {}
_offset = 0
for _group, _dim in STATE_GROUPS:
    STATE_SPANS[_group] = (_offset, _offset + _dim)
    _offset += _dim


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def assemble_actions(
    chunk: dict[str, np.ndarray], state: np.ndarray, action_horizon: int
) -> np.ndarray:
    """Model output -> (horizon, 16). Groups the checkpoint does not predict hold still."""
    columns = []
    for key in CONTRACT_ACTION_KEYS:
        if key in chunk:
            columns.append(chunk[key][0].reshape(action_horizon, -1))
        else:
            start, end = STATE_SPANS[key]
            columns.append(np.tile(state[start:end], (action_horizon, 1)))
    return np.concatenate(columns, axis=-1).astype(np.float32)


def build_observation(payload: dict[str, Any], video_keys: list[str], language_key: str) -> dict:
    state = np.asarray(payload["state"], dtype=np.float32)
    if state.shape != (STATE_DIM,):
        raise ValueError(f"state must have shape ({STATE_DIM},), got {state.shape}")

    video = {}
    for key in video_keys:
        frame = payload[f"video.{key}"]
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3:
            raise ValueError(f"video.{key} must be a uint8 (H, W, 3) array")
        video[key] = frame[None, None]  # (B=1, T=1, H, W, 3)

    states, start = {}, 0
    for group, dim in STATE_GROUPS:
        states[group] = state[start : start + dim][None, None]  # (B=1, T=1, D)
        start += dim

    instruction = payload["instruction"]
    if not isinstance(instruction, str) or not instruction:
        raise ValueError("instruction must be a non-empty string")

    return {"video": video, "state": states, "language": {language_key: [[instruction]]}}


def build_app(policy: RtcGr00tPolicy, checkpoint: str) -> FastAPI:
    modality = policy.get_modality_config()
    video_keys = modality["video"].modality_keys
    action_keys = modality["action"].modality_keys
    language_key = modality["language"].modality_keys[0]
    action_horizon = len(modality["action"].delta_indices)
    unknown = [key for key in action_keys if key not in CONTRACT_ACTION_KEYS]
    if unknown:
        raise ValueError(f"checkpoint predicts action groups outside the /act contract: {unknown}")
    held = [key for key in CONTRACT_ACTION_KEYS if key not in action_keys]
    if held:
        log.warning("checkpoint has no %s actions — holding them at the observed state", held)

    deploy_path = Path(checkpoint) / DEPLOY_FILE
    deploy = json.loads(deploy_path.read_text()) if deploy_path.exists() else None
    if deploy is None:
        log.warning("%s not found — the runner's start-pose check will be unavailable", deploy_path)

    app = FastAPI(title="g2-groot-policy-server")

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "checkpoint": checkpoint,
            "action_horizon": action_horizon,
            "denoising_steps": policy.denoising_steps,
            "state_dim": STATE_DIM,
            "views": video_keys,
            "held_action_groups": held,
            "deploy_meta": deploy is not None,
        }

    @app.get("/deploy")
    def deploy_meta() -> dict:
        if deploy is None:
            raise HTTPException(status_code=404, detail=f"{DEPLOY_FILE} missing in checkpoint")
        return deploy

    act_lock = threading.Lock()

    @app.post("/act")
    async def act(request: Request) -> Response:
        body = await request.body()
        try:
            payload = msgpack.unpackb(body, object_hook=msgpack_numpy.decode)
            rtc_options = payload.get("rtc")
            reset = bool(payload.get("reset"))
            obs = build_observation(payload, video_keys, language_key)
        except (ValueError, KeyError, msgpack.UnpackException) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def infer():
            with act_lock:
                if reset:
                    policy.reset_rtc()
                return policy.get_action(obs, rtc_options)

        t0 = time.perf_counter()
        try:
            chunk, _ = await run_in_threadpool(infer)
        except AssertionError as exc:  # Gr00tPolicy observation checks
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        latency_ms = (time.perf_counter() - t0) * 1e3

        state = np.asarray(payload["state"], dtype=np.float32)
        actions = assemble_actions(chunk, state, action_horizon)
        log.info("/act %.0f ms  actions %s  rtc state shift %.3f rad  rtc clipped %.0f%%%s",
                 latency_ms, actions.shape, policy.last_rtc_shift,
                 100 * policy.last_rtc_clipped, " (shift on)" if policy.shift_prev else "")
        packed = msgpack.packb({"actions": actions}, default=msgpack_numpy.encode)
        return Response(content=packed, media_type="application/msgpack")

    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="train.sh output dir")
    p.add_argument("--host", default="0.0.0.0", help="0.0.0.0 so the robot can reach it over LAN")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--denoising-steps", type=int, default=0,
        help="override the flow-matching steps (default: checkpoint value, typically 4)",
    )
    p.add_argument(
        "--rtc-shift", action="store_true",
        help="experimental: shift the previous chunk to the new state before RTC inpainting",
    )
    args = p.parse_args()

    set_seed(args.seed)
    log.info("Loading policy from %s ...", args.checkpoint)
    policy = RtcGr00tPolicy(
        embodiment_tag="new_embodiment", model_path=args.checkpoint, device=args.device
    )
    if args.denoising_steps:
        policy.denoising_steps = args.denoising_steps
    policy.shift_prev = args.rtc_shift
    log.info("Policy loaded (denoising steps %d), serving on %s:%d",
             policy.denoising_steps, args.host, args.port)
    uvicorn.run(build_app(policy, args.checkpoint), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
