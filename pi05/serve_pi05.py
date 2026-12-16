"""π0.5 (openpi) policy server for the AgiBot G2 — same HTTP API as serve/server.py.

    pi05/serve.sh <run-dir> [--step N] [--port 8100] [--host 0.0.0.0] [--denoising-steps N]

  GET  /health  -> {status, checkpoint, action_horizon, denoising_steps, rtc: false, ...}
  GET  /deploy  -> <run-dir>/g2_deploy.json (start pose, action ranges)
  POST /act     (application/msgpack, msgpack-numpy) ->
                {actions: float32 (action_horizon, 16)}  absolute joint targets, columns:
                left arm 7, left gripper, right arm 7, right gripper

/act request: {"video.head"|"video.left"|"video.right": uint8 (H, W, 3) RGB,
               "state": float32 (24,), "instruction": str, ["rtc": {...}], ["reset": bool]}

So g2_runner.py works unchanged. π0.5 has no chunk inpainting: the "rtc" field is ignored
and /health says rtc=false (the runner then plays chunks without it, like --no-rtc).
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import threading
import time

import msgpack
import msgpack_numpy
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool

log = logging.getLogger("g2_pi05_server")

STATE_DIM = 24
VIEWS = ("head", "left", "right")


def latest_step(run_dir: pathlib.Path) -> pathlib.Path:
    steps = sorted(
        (d for d in (run_dir / "checkpoints").glob("*") if d.name.isdigit() and (d / "params").exists()),
        key=lambda d: int(d.name),
    )
    if not steps:
        raise SystemExit(f"no checkpoints with params under {run_dir / 'checkpoints'}")
    return steps[-1]


def build_observation(payload: dict) -> dict:
    state = np.asarray(payload["state"], dtype=np.float32)
    if state.shape != (STATE_DIM,):
        raise ValueError(f"state must have shape ({STATE_DIM},), got {state.shape}")
    images = {}
    for view in VIEWS:
        frame = payload[f"video.{view}"]
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3:
            raise ValueError(f"video.{view} must be a uint8 (H, W, 3) array")
        images[view] = frame
    instruction = payload["instruction"]
    if not isinstance(instruction, str) or not instruction:
        raise ValueError("instruction must be a non-empty string")
    return {"images": images, "state": state, "prompt": instruction}


def build_app(policy, checkpoint: str, horizon: int, denoising_steps: int, deploy: dict | None) -> FastAPI:
    app = FastAPI(title="g2-pi05-policy-server")
    lock = threading.Lock()  # one inference at a time (JAX state, one robot)

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "model": "pi05",
            "checkpoint": checkpoint,
            "action_horizon": horizon,
            "denoising_steps": denoising_steps,
            "state_dim": STATE_DIM,
            "views": list(VIEWS),
            "rtc": False,
            "deploy_meta": deploy is not None,
        }

    @app.get("/deploy")
    def deploy_meta() -> dict:
        if deploy is None:
            raise HTTPException(status_code=404, detail="g2_deploy.json missing in the run folder")
        return deploy

    @app.post("/act")
    async def act(request: Request) -> Response:
        body = await request.body()
        try:
            payload = msgpack.unpackb(body, object_hook=msgpack_numpy.decode)
            obs = build_observation(payload)
        except (ValueError, KeyError, msgpack.UnpackException) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def infer() -> np.ndarray:
            with lock:
                return np.asarray(policy.infer(obs)["actions"], dtype=np.float32)

        t0 = time.perf_counter()
        actions = await run_in_threadpool(infer)
        log.info("/act %.0f ms  actions %s", (time.perf_counter() - t0) * 1e3, actions.shape)
        packed = msgpack.packb({"actions": actions}, default=msgpack_numpy.encode)
        return Response(content=packed, media_type="application/msgpack")

    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("run_dir", type=pathlib.Path, help="pi05/train.sh output folder")
    p.add_argument("--step", type=int, default=None, help="checkpoint step (default: the latest)")
    p.add_argument("--host", default="0.0.0.0", help="0.0.0.0 so the robot can reach it over LAN")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--denoising-steps", type=int, default=10, help="flow-matching steps (openpi default 10)")
    args = p.parse_args()

    run_dir = args.run_dir.resolve()
    import g2_pi05  # imports openpi (JAX)
    from openpi.policies import policy_config

    spec = g2_pi05.RunSpec.load(run_dir)
    config = g2_pi05.make_train_config(spec)
    ckpt = run_dir / "checkpoints" / str(args.step) if args.step is not None else latest_step(run_dir)
    if not (ckpt / "params").exists():
        raise SystemExit(f"{ckpt} has no params")
    deploy_path = run_dir / g2_pi05.DEPLOY_FILE
    deploy = json.loads(deploy_path.read_text()) if deploy_path.exists() else None
    if deploy is None:
        log.warning("%s not found — the runner's start-pose check will be unavailable", deploy_path)

    log.info("Loading π0.5 from %s ...", ckpt)
    policy = policy_config.create_trained_policy(
        config, ckpt, sample_kwargs={"num_steps": args.denoising_steps}
    )
    # The first call compiles the model (tens of seconds); do it before the runner's first request.
    log.info("Warming up (JIT compile) ...")
    t0 = time.perf_counter()
    warm = {
        **{f"video.{v}": np.zeros((400, 640, 3), np.uint8) for v in VIEWS},
        "state": np.asarray(deploy["start_pose"]["mean"], np.float32) if deploy else np.zeros(STATE_DIM, np.float32),
        "instruction": (deploy or {}).get("instructions", ["warm up"])[0],
    }
    out = policy.infer(build_observation(warm))["actions"]
    log.info("Ready in %.0f s: chunk %s, serving on %s:%d", time.perf_counter() - t0,
             np.asarray(out).shape, args.host, args.port)
    uvicorn.run(
        build_app(policy, str(ckpt), spec.action_horizon, args.denoising_steps, deploy),
        host=args.host, port=args.port,
    )


if __name__ == "__main__":
    main()
