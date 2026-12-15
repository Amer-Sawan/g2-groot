# g2-groot — fine-tune and run NVIDIA GR00T N1.7 on the AgiBot G2

Takes episodes recorded with **g2-recorder**, fine-tunes **GR00T N1.7-3B** on them,
and runs the trained policy on the robot.

```
G2 + VR teleop ──► g2-recorder ──► dataset (LeRobot v2.1)
                                        │  copy to the workstation
                                        ▼
                         train/prepare_dataset.py  ──►  train/train.sh  ──►  model
                                                                              │
          G2  ◄── runner/g2_runner.py ◄── LAN ── serve/serve.sh (GPU) ◄───────┘
```

| Folder | Runs on | What |
|---|---|---|
| `embodiment/` | – | The G2 description for GR00T: 24-D state (waist 5, head 3, left arm 7, left gripper, right arm 7, right gripper), actions for both arms + grippers (arms relative, grippers absolute), 16-step chunks, 3 cameras |
| `train/` | GPU workstation | Dataset preparation + fine-tuning |
| `serve/` | GPU workstation | Policy server (HTTP, port 8100) |
| `runner/` | G2 robot | Reads cameras + joints, asks the server for actions, moves the robot |

Requirements: workstation with an NVIDIA GPU ≥ 48 GB for training (RTX 6000 Ada ✓),
Ubuntu 22.04/24.04, NVIDIA driver with CUDA ≥ 12.8, `uv`, `git`, `git-lfs`, `ffmpeg`,
~150 GB free disk (base model, checkpoints, datasets). Workstation and robot on the same LAN.

---

## 0. One-time setup (workstation)

1. **Hugging Face access.** GR00T loads its language backbone from the gated
   `nvidia/Cosmos-Reason2-2B`. While logged in, open
   <https://huggingface.co/nvidia/Cosmos-Reason2-2B> and accept the terms, then create a
   *read* token (Settings → Access Tokens).
2. **Environment** (≈ 15 min, one Python env for prepare + train + serve):

   ```bash
   sudo apt install -y ffmpeg git-lfs
   curl -LsSf https://astral.sh/uv/install.sh | sh
   scripts/setup_workstation.sh
   third_party/Isaac-GR00T/.venv/bin/hf auth login     # paste the token
   ```

   The script pins Isaac-GR00T to commit `51d4c89f`. Training and serving must use the same commit.

## 1. Record (robot) → see the g2-recorder README

Rules that matter for training:
- one `--dataset-id` and one task text per campaign,
- every episode starts from the **same start pose** (it becomes the policy's start pose),
- discard (`d`) every failed or sloppy demonstration — there is no later cleaning step,
- 50–100 good episodes is a reasonable first target for one task.

When the campaign is done, finalize it in the recorder console (`f`, `y`, then `q`) and
check the episode count on the robot:

```bash
wc -l /data/g2-recorder/datasets/pick-cube-v1/meta/episodes.jsonl
```

Copy the finished dataset to the workstation:

```bash
mkdir -p /data/datasets
rsync -a agi@<robot-ip>:/data/g2-recorder/datasets/pick-cube-v1 /data/datasets/
```

## 2. Prepare the dataset (workstation)

```bash
PY=third_party/Isaac-GR00T/.venv/bin/python
$PY train/prepare_dataset.py --src /data/datasets/pick-cube-v1 --out /data/prepared/pick-cube-v1
```

This makes a prepared **copy** (the recording is untouched): adds the G2 modality map,
scales the hand cameras to 640×400 like the head camera, computes GR00T's normalisation
statistics, and writes `meta/g2_deploy.json` (start pose + action ranges for the runner).

## 3. Train (workstation)

Run it inside `tmux`, so a closed SSH session does not kill the run (`Ctrl-b d` detaches,
`tmux attach -t train` comes back):

```bash
nvidia-smi                       # the GPU must be free
tmux new -s train
train/train.sh /data/prepared/pick-cube-v1 /data/runs/pick-cube-001 10000
```

- Effective batch 32 (micro-batch 2 × accumulation 16), lr 1e-4, warmup 5 % — the
  baseline validated on a 48 GB Ada GPU. 10 000 steps is a starting point; start with a
  few thousand on a small dataset, then compare checkpoints on the robot.
- Several datasets of the same task: `train/train.sh /data/prepared/a:/data/prepared/b <out> <steps>`.
- The third argument is the number of training steps (default 10 000). It cannot be changed
  during a run; stop it (`Ctrl-C`) and start again into a new output folder.
- A checkpoint is written every 1000 steps (`SAVE_EVERY`), the last 2 are kept (`SAVE_LIMIT`).
  Each checkpoint with optimizer state is ~25 GB, so keep enough free disk
  (`df -h /data`). Set them before the command, e.g. a short run that saves every 500 steps
  and keeps the last 3:

  ```bash
  SAVE_EVERY=500 SAVE_LIMIT=3 train/train.sh /data/prepared/pick-cube-v1 /data/runs/pick-cube-001 2000
  ```

  Checkpoints land in `<output-dir>/checkpoint-<step>/`.
- Watch the loss: `WANDB=1 train/train.sh ...` (after `wandb login`), or the console log.

The trained model is `<output-dir>/` itself (`config.json`, `model-*.safetensors`,
`experiment_cfg/`, `processor_config.json`, `g2_deploy.json`).

## 4. Serve (workstation)

```bash
serve/serve.sh /data/runs/pick-cube-001          # listens on 0.0.0.0:8100
curl http://localhost:8100/health                  # ready after ~1 min
```

To try an intermediate checkpoint, serve `/data/runs/pick-cube-001/checkpoint-5000`
after copying `g2_deploy.json` into it.

## 5. Run on the robot

One-time, on the robot (the venv must use the robot's system Python, which the GDK is built for):

```bash
cd /data/workspace
git clone <this repo> g2-groot
cd g2-groot/runner && uv venv --python /usr/bin/python3 && uv sync
```

Run `git` and `curl` in a terminal where `/home/agi/app/env.sh` is **not** sourced: its
libraries break them (*symbol lookup error*). In a terminal where it is, prefix them:
`env -u LD_LIBRARY_PATH git pull`.

Every session:

1. **Stop VR teleop** — the runner and the teleop must never drive the arms together.
2. Put the robot at the training start pose (same body height, head, arms, object layout).
3. Dry run: the policy runs, **nothing moves**. Check latency and that targets are close
   to the current pose:

   ```bash
   cd /data/workspace/g2-groot/runner
   source /home/agi/app/env.sh
   uv run python g2_runner.py --server http://<workstation-ip>:8100 --dry-run
   ```

4. For real, hand on the emergency stop:

   ```bash
   uv run python g2_runner.py --server http://<workstation-ip>:8100 --goto-start
   ```

   `--goto-start` first moves the arms slowly to the training start pose; leave it out if
   the robot is already there.

   `Enter` pauses/resumes (robot holds), `q` + `Enter` or `Ctrl+C` stops.

Useful options: `--instruction "..."` (only needed when the model was trained on several tasks),
`--gripper-type ctek90d` (non-Omnipicker gripper), `--max-joint-delta 0.03` (slower).
`uv run python g2_runner.py --help` lists the safety limits.

The runner refuses to start when the robot is not at the training start pose, and stops by
itself on a stale camera, repeated implausible chunks, or a server error — the robot then
holds its position.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `GatedRepoError` / 403 for `Cosmos-Reason2-2B` | Terms not accepted or not logged in (step 0) |
| `camera set mismatch` in prepare | Recorded with depth or other cameras — record with the 3 default colour cameras |
| CUDA out of memory in training | Another process is on the GPU (`nvidia-smi`); the defaults need the full 48 GB |
| Runner: `not at the training start pose` | Move the listed joints, or use `--goto-start` for the arms |
| Runner: `stale camera frame` | Camera service hiccup — restart the runner; check the cameras in the recorder |
| Robot moves jerkily | Network latency above ~120 ms: use a cable; raise `--prefetch-lead` (e.g. 6) |
| Robot hesitates, never grasps | Start pose / scene differs from training, or too few demonstrations |

## License

The code in this repository: Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Not covered by it, and governed by their own terms:
- **GR00T N1.7 model weights, and every model you fine-tune from them**:
  [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
  Read it before deploying a trained model commercially.
- **nvidia/Cosmos-Reason2-2B**: the terms you accept on its Hugging Face page.
- **NVIDIA Isaac-GR00T** source (downloaded by the setup script): Apache-2.0.
- **AgiBot GDK** on the robot: AgiBot's vendor terms.
