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
| `pi05/` | GPU workstation | Alternative model: π0.5 (openpi) training + server, same runner (see step 7) |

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

To measure latency and tune action chunks, RTC and denoising steps, follow
[TESTING.md](TESTING.md).

The runner refuses to start when the robot is not at the training start pose, and stops by
itself on a stale camera, repeated implausible chunks, or a server error — the robot then
holds its position.

## 6. Alternative: run the policy on the robot's Jetson Thor (no workstation)

Instead of serving from the workstation (step 4), the trained model can be served on the
robot's own NVIDIA Jetson Thor. Training still happens on the workstation; only the
finished model is copied to the robot. No network latency, and the robot runs without the
workstation. Not yet tested on a G2: check the dry-run latency before moving the robot.

**Requirements on the Thor**

```bash
uname -m                        # aarch64
cat /etc/nv_tegra_release       # must say R39 (JetPack 7.2) — GR00T supports no older JetPack
df -h /data                     # ~40 GB free for the GR00T env + the model
```

With an older JetPack (e.g. R38), GR00T cannot be installed on the Thor; keep serving from
the workstation. Updating JetPack on the robot is AgiBot's business, ask them first.

**One-time setup on the Thor** (needs sudo; as user agi; env.sh libraries clash with
PyTorch, hence the `unset`):

```bash
tmux new -s install              # the installer runs 30–60 min; survives a dropped SSH session
unset LD_LIBRARY_PATH PYTHONPATH
cd /data/workspace/g2-groot      # the runner's clone from step 5
git clone https://github.com/NVIDIA/Isaac-GR00T third_party/Isaac-GR00T
cd third_party/Isaac-GR00T
git checkout --detach 51d4c89f72fda44cbf77285c6a8114b52676b8a1   # same commit as training
bash scripts/deployment/thor/install_deps.sh 2>&1 | tee ~/gr00t-install.log   # JetPack 7.2 stack
uv pip install --python .venv/bin/python fastapi uvicorn msgpack msgpack-numpy   # server packages
.venv/bin/python -c "import msgpack, msgpack_numpy, fastapi, uvicorn, torch, gr00t; print('ok, CUDA:', torch.cuda.is_available())"
.venv/bin/hf auth login                                          # same HF token as the workstation
```

The check must print `ok, CUDA: True`. `No module named 'torch'` means `install_deps.sh`
did not finish: run it again and read `~/gr00t-install.log`. Run the `uv pip install` line
again after every `install_deps.sh` run.

Never run `uv sync` or `uv run` inside `third_party/Isaac-GR00T` on the Thor: it replaces
the Thor environment with the x86 one. If it happened, run `install_deps.sh` again.

**Copy the trained model** (on the workstation; without the `checkpoint-*` folders, which
carry ~25 GB of optimizer state each):

```bash
rsync -a --exclude 'checkpoint-*' /data/runs/pick-cube-001/ agi@<robot-ip>:/data/models/pick-cube-001/
```

To deploy an intermediate checkpoint instead, copy `checkpoint-5000/` with
`g2_deploy.json` from the run folder put into it (as in step 4).

**Every session**

Terminal A, policy server, inside `tmux` so it survives a closed SSH session. The
`unset` clears what env.sh may have set earlier in this shell (its libraries clash with
PyTorch). It stays in the foreground:

```bash
tmux new -s policy
unset LD_LIBRARY_PATH PYTHONPATH
cd /data/workspace/g2-groot/third_party/Isaac-GR00T
source .venv/bin/activate && source scripts/activate_thor.sh
cd /data/workspace/g2-groot
serve/serve.sh /data/models/pick-cube-001 --host 127.0.0.1    # robot-local only
```

Check it from another terminal (or detach with `Ctrl-b d`); ready after ~1–2 min.
`env -u LD_LIBRARY_PATH` keeps curl working in a terminal where env.sh is sourced:

```bash
env -u LD_LIBRARY_PATH curl http://127.0.0.1:8100/health
```

Terminal B, runner (with env.sh, exactly as in step 5, but against the local server):

```bash
cd /data/workspace/g2-groot/runner
source /home/agi/app/env.sh
uv run python g2_runner.py --server http://127.0.0.1:8100 --dry-run
uv run python g2_runner.py --server http://127.0.0.1:8100 --goto-start   # for real, hand on the e-stop
```

All the safety steps of step 5 apply (stop VR teleop, start pose, dry run first).

If the robot's Thor is a separate computer from the one that runs the GDK (check with
`hostname -I` on both), start the server with `--host 0.0.0.0` and point the runner at the
Thor's address instead of `127.0.0.1`.

**Speed.** NVIDIA measures ~113 ms per inference on AGX Thor (PyTorch, 1 camera); with
the G2's 3 cameras expect more, and the Thor's GPU is shared with the robot's own
software. Read the latency in the dry run: if it is above ~120 ms, raise
`--prefetch-lead` (e.g. 6–8) so the next chunk is requested earlier. NVIDIA's TensorRT
build (`scripts/deployment/README.md` in Isaac-GR00T) is faster but is not wired into
this server.

## 7. Alternative model: π0.5 (openpi)

The same recordings can train **π0.5** from Physical Intelligence's
[openpi](https://github.com/Physical-Intelligence/openpi) instead of GR00T. openpi reads
the LeRobot v2.1 dataset directly; nothing in openpi is modified. Its server speaks the
same API as the GR00T server, so the runner and all of step 5 stay as they are.

| | GR00T N1.7 (steps 0–5) | π0.5 (this step) |
|---|---|---|
| Framework | PyTorch, `third_party/Isaac-GR00T` | JAX, `third_party/openpi` (separate env) |
| Fine-tuning on 48 GB | full | **LoRA** (full fine-tuning needs ~70 GB+) |
| Chunk | 16 steps | 30 steps (1 s), `--action-horizon` |
| Arms / grippers | relative / absolute | relative / absolute |
| RTC (chunk inpainting) | yes | no — the runner plays chunks without it |
| Weights license | NVIDIA Open Model License | Gemma Terms of Use (see License) |

**1. One-time setup** (workstation; the environment is ~8 GB, keep ~30 GB free):

```bash
cd g2-groot && git pull
nvidia-smi                       # the GPU must be free
df -h /data                      # ~30 GB+ free
scripts/setup_pi05.sh
```

It ends with `jax … | devices: [CudaDevice(id=0)]`. Only `CpuDevice` means JAX does not
see the GPU (driver/CUDA 12 problem): fix that before training.

**2. Copy the dataset** from the robot (as in step 1):

```bash
mkdir -p /data/datasets
rsync -a agi@<robot-ip>:/data/g2-recorder/datasets/pick-cube-v1 /data/datasets/
```

**3. Prepare** — the same prepared copy as for GR00T (step 2); a folder already prepared for
GR00T works as is. Without the GR00T env, run it with the openpi Python and skip the
GR00T statistics (π0.5 computes its own):

```bash
third_party/openpi/.venv/bin/python train/prepare_dataset.py \
    --src /data/datasets/pick-cube-v1 --out /data/prepared/pick-cube-v1 --skip-stats
```

**4. Train** inside `tmux`, so a closed SSH session does not stop it (`Ctrl-b d` detaches,
`tmux attach -t train` comes back):

```bash
tmux new -s train
pi05/train.sh /data/prepared/pick-cube-v1 /data/runs/pi05-pick-cube-001 10000
```

What you see, in order:

1. `computing norm stats -> …/norm_stats.json` (once per run),
2. the π0.5 base weights download into `~/.cache/openpi` (first run only),
3. `Step N: grad_norm=…, loss=…` every 100 steps; the loss should go down,
4. a checkpoint every 1000 steps under `<run-dir>/checkpoints/<step>/`,
5. `done: <run-dir>`.

For a first end-to-end test use `2000` steps instead of `10000`.

- First computes the normalisation stats, then trains with LoRA, batch 32.
- Options after the step count: `--batch-size`, `--action-horizon`, `--lr`,
  `--save-every 1000`, `--keep-every 5000` (checkpoints at multiples are never deleted),
  `--wandb`, `--full` (full fine-tuning, ≥ 70 GB GPU), `--resume` (continue the run).
- Writes `<run-dir>/checkpoints/<step>/`, plus `g2_pi05.json` (the run settings) and
  `g2_deploy.json` (start pose for the runner).
- One dataset per run.
- GPU out of memory: add `--batch-size 16` after the step count.
- `exists and is not empty`: choose a new run folder, or add `--resume` to continue it.

**5. Serve** (instead of `serve/serve.sh`; same port and API):

```bash
pi05/serve.sh /data/runs/pi05-pick-cube-001                 # latest checkpoint
pi05/serve.sh /data/runs/pi05-pick-cube-001 --step 5000     # a given checkpoint
curl http://localhost:8100/health                            # ready after load + warm-up
```

`--denoising-steps` (default 10) trades speed for quality, as in [TESTING.md](TESTING.md).

**6. Run on the robot**: exactly step 5 (dry run first, then `--goto-start`). The runner
prints `server has no RTC` and plays the chunks without inpainting. With 30-step chunks
the default `--execute-steps 8 --prefetch-lead 4` fit; raise `--prefetch-lead` if the
dry-run latency is above ~120 ms.

The π0.5 path was tested end to end with a tiny stand-in model (prepare → norm stats →
training → checkpoint → server → runner dry run); real π0.5 training and robot runs have
not been done yet.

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
- **openpi** source (downloaded by `scripts/setup_pi05.sh`): Apache-2.0. **π0.5 weights,
  and models fine-tuned from them**: built on Google's PaliGemma, under the
  [Gemma Terms of Use](https://ai.google.dev/gemma/terms) (`LICENSE_GEMMA.txt` in openpi).
- **AgiBot GDK** on the robot: AgiBot's vendor terms.
