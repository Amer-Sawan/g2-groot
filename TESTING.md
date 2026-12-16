# Testing a trained policy: inference, action chunks, RTC

A step-by-step plan to measure and tune a trained policy with the policy server on the GPU
workstation (README step 4) and the runner on the robot (README step 5). It goes from no
robot, to a dry run, to real motion, and changes **one thing at a time**. Phase 5 repeats the
network-dependent tests over an Ethernet cable to compare with WLAN. Everything below
uses existing options; no code changes are needed.

## The knobs

| What | Where | Option | Default |
|---|---|---|---|
| Inference steps (speed vs. quality) | server | `--denoising-steps N` | checkpoint value, usually 4 |
| Action chunk: steps played per request | runner | `--execute-steps N` | 8 (of the horizon, see `horizon` in the runner log) |
| Prefetch: how early the next chunk is requested | runner | `--prefetch-lead N` | 4 ticks = 133 ms at 30 Hz |
| RTC (blends each new chunk into the running one) | runner | `--no-rtc` to turn it off | on |
| RTC blend after the frozen steps (lower = keep more of the old chunk) | runner | `--rtc-ramp-rate X` | 5.0 |
| Log every chunk (latency, boundary jump) | runner | `--verbose` | every 10th chunk |
| Speed limit | runner | `--max-joint-delta` | 0.05 rad per tick |
| Model version | server | serve `checkpoint-N` instead of the final model | final |

Rules:

- `--prefetch-lead` + `--execute-steps` must be ≤ the horizon (the runner refuses otherwise).
- RTC is only active when `--prefetch-lead` < horizon − `--execute-steps`.
- The inference latency must fit the prefetch budget:
  **`--prefetch-lead` ≥ latency_ms / 33 + 1**.
- To serve an intermediate checkpoint, copy `g2_deploy.json` from the run folder into
  `checkpoint-N/` first.

## Phase 1: inference only, no robot (workstation, ~15 min)

Terminal 1:

```bash
serve/serve.sh /data/runs/pick-cube-001
```

Terminal 2, the runner with a synthetic robot:

```bash
cd runner && uv sync
uv run python g2_runner.py --server http://localhost:8100 --mock --dry-run --verbose
```

`--verbose` logs every chunk (default: every 10th). Let it run ~30 s, `Ctrl-C`. Read
`chunk N  XX ms` in the runner and `/act XX ms` in the
server log. Repeat with the server restarted with `--denoising-steps 2`, `4` and `8`.

**Result:** pure GPU latency per denoising setting.

## Phase 2: add the network (robot, no motion, ~10 min)

The same mock run **from the robot** measures network + inference:

```bash
cd /data/workspace/g2-groot/runner
uv run python g2_runner.py --server http://<workstation-ip>:8100 --mock --dry-run --verbose
```

Network cost = this latency − the phase 1 latency. Above ~30 ms or jumpy: use a cable
instead of WiFi.

## Phase 3: real cameras and state, still no motion (dry run, ~10 min)

Robot at the start pose, VR teleop off:

```bash
source /home/agi/app/env.sh
uv run python g2_runner.py --server http://<workstation-ip>:8100 --dry-run --verbose
```

Check:

- latency stable and inside the prefetch budget,
- `max |target-now|` small (< ~0.1 rad) at the start pose,
- no `chunk rejected` lines,
- no `chunk N late` lines (the runner prints `(N late)` when it stops),
- `boundary jump` small (a few hundredths of a rad) and `rtc state shift` in the server
  log near 0: in a dry run the arms do not move.

Choose `--prefetch-lead` from the measured latency (e.g. 120 ms → 5). This is the **base
configuration** for phase 4.

## Phase 4: real runs, one variable at a time

Same object position, same start pose, `--goto-start` every run, someone at the emergency
stop. **Dry-run each new configuration once before its real run.** 5 trials per
configuration. Base command (config A; the other configs change one option):

```bash
source /home/agi/app/env.sh
uv run python g2_runner.py --server http://<workstation-ip>:8100 --goto-start --verbose \
    --prefetch-lead <from phase 3> --execute-steps 8 --rtc-ramp-rate 5
```

Keep `--verbose` on for every run and note the largest `boundary jump` and the `late`
count for the results table.

| # | Server | Runner | What you learn |
|---|---|---|---|
| A | default | base config (RTC on, execute 8, ramp rate 5) | baseline |
| B | default | `--no-rtc` | how much RTC smooths the chunk transitions |
| C | default | `--execute-steps 4` | more reactive, more requests |
| D | default | `--execute-steps 12` (if the horizon allows) | smoother, less reactive |
| E | `--denoising-steps 2` | base | faster inference — does quality drop? |
| F | `checkpoint-5000` | base | earlier checkpoint vs. final model |
| G | default | `--rtc-ramp-rate 2` | keeps more of the old chunk: smoother changes |
| H | default | `--rtc-ramp-rate 10` | follows the new chunk sooner: more reactive |

Film each configuration with a phone: jerks at chunk boundaries are easier to see on video.

Run the runner with `--verbose` and read these log lines:

- `boundary jump X rad` (runner, every chunk): how far the first step of the new chunk is
  from the last command. With RTC working it stays close to the normal per-tick motion
  (a few hundredths of a rad). Large values at every chunk point to a chunk-blending problem.
- `chunk N late: K ticks after the request` (runner): the chunk arrived after
  `--prefetch-lead`. The runner skips the steps whose time has passed, but if a chunk comes
  later than the old chunk lasts, the robot holds and then catches up. Frequent late chunks:
  raise `--prefetch-lead` or use the cable (phase 5).
- `rtc state shift X rad` (server, every `/act`): how far the arms moved between two
  requests. The server shifts the previous chunk by this amount before blending it in
  (arm actions are relative to the state at request time).
- The runner prints `(N late)` when it stops.

What the jitter looks like tells you where it comes from:

| Looks like | Likely cause | Try |
|---|---|---|
| A jerk about 4×/s (every `--execute-steps` ticks) | chunk changes | check `boundary jump` and `late`; G/H; larger `--prefetch-lead` |
| Constant fine buzz | 30 Hz step-wise servo commands, uneven loop timing | lower `--max-joint-delta`; robot-side smoothing |
| Random, uneven motion | the model | more or cleaner demonstrations; an earlier/later checkpoint (F) |

## Phase 5: the same tests over an Ethernet cable instead of WLAN

*Question: how much of the latency, jitter and jerkiness comes from the WLAN?*
Phases 1–4 run over whatever network the robot and workstation share, usually WLAN. This
phase repeats the network-dependent tests (2, 3 and 4-A/B) over a direct cable and compares.
Phase 1 does not involve the network and is not repeated.

### Set up the cable link (temporary, gone after a reboot)

1. Connect the workstation with a **USB-Ethernet adapter on the robot** (USB 3, ≥ 1 Gbit).
   On the G2, every built-in wired interface is robot-internal and must not be used:
   `mgbe*`/`xfi*` (internal network, `10.42.x.x`), `ecat*` (EtherCAT motor buses), `can*`,
   `pad`. The robot's only external link is `wlan0`. Ask AgiBot if a dedicated service port
   exists; it would show up like the adapter, as a new interface.
2. Find the interface names and pick a subnet that neither machine uses yet:

   ```bash
   ip -br addr          # on both machines: note the cable's interface (state UP after plugging in)
   ```

   On the robot, compare before and after plugging in the adapter: use **only the new
   interface** (usually `enx…`). No new interface: stop, never use an existing one.

   The examples use `10.77.0.0/24`; choose another one if `ip -br addr` already shows it.
3. Give both ends an address (temporary, nothing is written to the network config):

   ```bash
   # workstation (interface e.g. enp5s0)
   sudo ip addr add 10.77.0.1/24 dev <ws-interface>
   # robot (the adapter's new interface, e.g. enx00e04c680123)
   sudo ip addr add 10.77.0.2/24 dev <robot-interface>
   ```

   If the robot's port already has an address on a network that reaches the workstation,
   use that instead and skip this step.
4. Check the link from the robot, and compare with the WLAN address:

   ```bash
   ping -c 100 -i 0.05 10.77.0.1            # cable
   ping -c 100 -i 0.05 <workstation-ip>     # WLAN
   ```

   Note `avg` and `max` (and `mdev`, the jitter) of the last line for both.

The policy server listens on `0.0.0.0`, so it answers on both networks at once: the runner
chooses the link by the address in `--server`. Remove the temporary addresses afterwards
with `sudo ip addr del 10.77.0.X/24 dev <interface>` (or reboot).

### Repeat the tests over the cable

Everything as in the phase above, only the server address changes to `http://10.77.0.1:8100`:

| Repeat | Command (robot) | Compare with |
|---|---|---|
| 2 (network, mock) | `uv run python g2_runner.py --server http://10.77.0.1:8100 --mock --dry-run --verbose` | phase 2 over WLAN |
| 3 (dry run) | `uv run python g2_runner.py --server http://10.77.0.1:8100 --dry-run --verbose` | phase 3 over WLAN |
| 4-A (real, base config) | base config with `--server http://10.77.0.1:8100` | A over WLAN |
| 4-B (real, no RTC) | `--no-rtc` with `--server http://10.77.0.1:8100` | B over WLAN |

With a lower latency over the cable, the phase 3 rule may allow a smaller `--prefetch-lead`;
keep the WLAN base configuration for the 4-A/B repeats so that only the network changes,
then optionally try the smaller value as an extra configuration.

**What you learn:** if the cable clearly lowers latency spikes and makes A/B smoother,
use a cable (or a better WLAN) for deployment; if both are the same, the network is not
the bottleneck and the remaining jerkiness comes from the model or the settings.

## Safety for every real run

- VR teleop off, robot at the start pose, someone at the emergency stop.
- **Never** paste the dry run and the real run together: read the dry run first.
- First real run of each configuration with `--max-joint-delta 0.03` (slower).
- `Enter` pauses (the robot holds), `q` + `Enter` stops.

## Results

Phases 1–3:

| Setting | Where | Latency avg (ms) | Latency max (ms) | Notes |
|---|---|---|---|---|
| denoising 2 | workstation, mock | | | |
| denoising 4 | workstation, mock | | | |
| denoising 8 | workstation, mock | | | |
| denoising 4 | robot, mock | | | |
| denoising 4 | robot, dry run | | | |

Chosen base configuration: `--prefetch-lead ___`  `--execute-steps ___`  `--rtc-ramp-rate ___`  denoising `___`

Phase 4 (success: y/n; smoothness 1 = jerky … 5 = smooth):

| Config | Trial | Success | Time (s) | Smoothness | Max latency (ms) | Max boundary jump (rad) | Late chunks | Rejections | Stop / notes |
|---|---|---|---|---|---|---|---|---|---|
| A | 1 | | | | | | | | |
| A | 2 | | | | | | | | |
| A | 3 | | | | | | | | |
| A | 4 | | | | | | | | |
| A | 5 | | | | | | | | |
| B | 1 | | | | | | | | |
| B | 2 | | | | | | | | |
| B | 3 | | | | | | | | |
| B | 4 | | | | | | | | |
| B | 5 | | | | | | | | |
| C | 1–5 | | | | | | | | |
| D | 1–5 | | | | | | | | |
| E | 1–5 | | | | | | | | |
| F | 1–5 | | | | | | | | |
| G | 1–5 | | | | | | | | |
| H | 1–5 | | | | | | | | |

Phase 5, WLAN vs Ethernet:

| Measurement | WLAN | Ethernet |
|---|---|---|
| ping avg / max / mdev (ms) | | |
| Phase 2 mock latency avg / max (ms) | | |
| Phase 3 dry-run latency avg / max (ms) | | |
| Phase 3 rejections | | |
| Phase 3 late chunks | | |
| A: max boundary jump (rad) | | |
| A: successes / 5, avg smoothness | | |
| B: successes / 5, avg smoothness | | |

Suggested order: phases 1–3 (~30 min), then A and B (RTC is the most visible difference),
then G/H (RTC ramp rate), then the phase 5 cable comparison, then C/D, then E/F.
