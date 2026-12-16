"""Run a GR00T policy on the AgiBot G2.

Reads joints + the three colour cameras through the vendor SDK (agibot_gdk),
asks the policy server (serve/server.py) for 16-step action chunks, and streams
the arm/gripper targets to the robot at 30 Hz.

    source /home/agi/app/env.sh
    uv run python g2_runner.py --server http://<workstation-ip>:8100 \
        --instruction "pick the cube and place it in the box" --dry-run

Always start with --dry-run (computes chunks, moves nothing), then run for real.

Keys while running:  Enter = pause / resume     q + Enter (or Ctrl+C) = stop
On stop or pause the robot holds its current position.

Safety envelope (every value can be tightened on the command line):
  * pre-flight: the robot must be near the start pose of the training episodes
    (per joint: 3 sigma of the recorded start poses, at least --pose-tol rad);
    --goto-start moves the arms and grippers there first, slowly.
  * a chunk whose arm targets jump more than --max-step-delta rad between two
    steps is rejected (the previous chunk keeps playing);
    --max-rejections consecutive rejections stop the run.
  * every tick: arm targets move at most --max-joint-delta rad from the last
    command (velocity clamp), then are clamped to the joint limits; grippers are
    clamped to the range seen in the training data.
  * a camera frame older than --frame-max-age s stops the run.

The VR teleop must NOT be driving the robot while this runs.
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import cv2
import httpx
import msgpack
import msgpack_numpy
import numpy as np

log = logging.getLogger("g2_runner")

TICK_HZ = 30.0  # training fps; action steps are 1/30 s apart
IMAGE_SIZE = (640, 400)  # (w, h) — same plain resize prepare_dataset.py applied

# g2-recorder order: observation.state / action columns.
JOINT_NAMES: tuple[str, ...] = (
    "idx01_body_joint1", "idx02_body_joint2", "idx03_body_joint3",
    "idx04_body_joint4", "idx05_body_joint5",
    "idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3",
    "idx21_arm_l_joint1", "idx22_arm_l_joint2", "idx23_arm_l_joint3", "idx24_arm_l_joint4",
    "idx25_arm_l_joint5", "idx26_arm_l_joint6", "idx27_arm_l_joint7",
    "idx31_gripper_l_inner_joint1",
    "idx61_arm_r_joint1", "idx62_arm_r_joint2", "idx63_arm_r_joint3", "idx64_arm_r_joint4",
    "idx65_arm_r_joint5", "idx66_arm_r_joint6", "idx67_arm_r_joint7",
    "idx71_gripper_r_inner_joint1",
)
LEFT_GRIPPER = "idx31_gripper_l_inner_joint1"
RIGHT_GRIPPER = "idx71_gripper_r_inner_joint1"
GRIPPERS = (LEFT_GRIPPER, RIGHT_GRIPPER)

# /act action columns: left_arm(7), left_gripper, right_arm(7), right_gripper.
ACTION_SLOTS: tuple[str, ...] = JOINT_NAMES[8:24]
ARM_SLOTS = tuple(n for n in ACTION_SLOTS if n not in GRIPPERS)
ARM_COLS = [i for i, n in enumerate(ACTION_SLOTS) if n not in GRIPPERS]

# G2 arm joint soft limits (rad), from the GDK's t2_soft_limit.json.
_ARM_LIMITS = [
    (-3.072, 3.072), (-2.060, 2.060), (-3.072, 3.072), (-2.496, 1.012),
    (-3.072, 3.072), (-1.012, 1.012), (-1.536, 1.536),
]
JOINT_LIMITS: dict[str, tuple[float, float]] = {
    **{f"idx2{i + 1}_arm_l_joint{i + 1}": lim for i, lim in enumerate(_ARM_LIMITS)},
    **{f"idx6{i + 1}_arm_r_joint{i + 1}": lim for i, lim in enumerate(_ARM_LIMITS)},
}
GRIPPER_MARGIN = 0.02  # rad beyond the gripper range seen in training

CAMERAS = {"head": "kHeadColor", "left": "kHandLeftColor", "right": "kHandRightColor"}
CONTROL_MODE_POSITION = 1  # joint position control
GRIPPER_EPSILON = 1e-3


# ------------------------------------------------------------------- robot I/O


class G2Robot:
    """The few agibot_gdk calls the runner needs."""

    def __init__(self, gripper_type: str) -> None:
        try:
            import agibot_gdk
        except ImportError:
            sys.exit("agibot_gdk not importable — run `source /home/agi/app/env.sh` first")
        self._gdk = agibot_gdk
        self._gripper_type = gripper_type
        res = agibot_gdk.gdk_init()
        if res not in (0, agibot_gdk.GDKRes.kSuccess):
            sys.exit(f"gdk_init failed ({res})")
        self._robot = agibot_gdk.Robot()
        time.sleep(2.0)
        self._camera = agibot_gdk.Camera()
        self._camera_lock = threading.Lock()  # GDK objects are not thread-safe
        time.sleep(3.0)  # camera DDS discovery
        self._camera_types = {
            view: getattr(agibot_gdk.CameraType, name) for view, name in CAMERAS.items()
        }
        self._ensure_position_mode()

    def _ensure_position_mode(self) -> None:
        try:
            mode = int(self._robot.get_motion_control_status().control_mode)
        except Exception:
            log.warning("could not read the arm control mode", exc_info=True)
            return
        if mode != CONTROL_MODE_POSITION:
            log.warning("arm control mode is %d; switching to joint position control", mode)
            self._robot.set_control_mode(CONTROL_MODE_POSITION)

    def read_state(self) -> np.ndarray:
        """24 joint positions (rad) in JOINT_NAMES order — same fields the recorder uses."""
        js = self._robot.get_joint_states()
        pos = {s["name"]: float(s["motor_position"]) for s in js.get("states", [])}
        end = self._robot.get_end_state()
        for side, joint in (("left_end_state", LEFT_GRIPPER), ("right_end_state", RIGHT_GRIPPER)):
            states = end.get(side, {}).get("end_states", [])
            if states:
                pos[joint] = float(states[0].get("position", 0.0))
        missing = [n for n in JOINT_NAMES if n not in pos]
        if missing:
            raise RuntimeError(f"joint state missing {missing}")
        return np.array([pos[n] for n in JOINT_NAMES], dtype=np.float32)

    def read_frame(self, view: str) -> np.ndarray | None:
        """Latest RGB uint8 frame of one camera, or None."""
        try:
            with self._camera_lock:
                img = self._camera.get_latest_image(self._camera_types[view], 100)
        except RuntimeError:
            return None
        if img is None:
            return None
        # bytes in some GDK builds, a numpy array in others (GDK 4.1.5 on the G2)
        buf = np.frombuffer(bytes(img.data), dtype=np.uint8)
        if not buf.size:
            return None
        encoding = str(getattr(img, "encoding", ""))
        fmt = str(getattr(img, "color_format", ""))
        if "JPEG" in encoding or "PNG" in encoding:
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        raw = buf.reshape(img.height, img.width, 3)
        return raw.copy() if "RGB" in fmt else cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

    def servo_arms(self, targets: dict[str, float]) -> None:
        req = self._gdk.JointServoControlReq()
        req.control_period = 1.0 / TICK_HZ
        req.joint_names = list(targets)
        req.joint_positions = list(targets.values())
        res = self._robot.joint_servo_control(req, enable_low_latency=False)
        if res != 0:
            log.warning("joint_servo_control returned %s", res)

    def move_grippers(self, left: float, right: float) -> None:
        states = []
        for value in (left, right):
            s = self._gdk.JointState()
            s.position = float(value)
            states.append(s)
        cmd = self._gdk.JointStates()
        cmd.group = "dual_tool"
        if hasattr(cmd, "target_type"):  # removed in GDK 4.1.5 (implied by the mounted tool)
            cmd.target_type = self._gripper_type
        cmd.states = states
        cmd.nums = 2
        res = self._robot.move_ee_pos(cmd)
        if res not in (0, self._gdk.GDKRes.kSuccess):
            log.warning("move_ee_pos returned %s", res)

    def move_arms_blocking(self, targets: dict[str, float], velocity: float) -> None:
        """Slow joint move (returns when the arms arrived) — used by --goto-start only."""
        req = self._gdk.JointControlReq()
        req.life_time = 5.0
        req.joint_names = list(targets)
        req.joint_positions = list(targets.values())
        req.joint_velocities = [velocity] * len(targets)
        res = self._robot.joint_control_request(req)
        if res not in (0, self._gdk.GDKRes.kSuccess):
            raise RuntimeError(f"joint_control_request returned {res}")

    def close(self) -> None:
        try:
            self._gdk.gdk_release()
        except Exception:
            pass


class MockRobot:
    """No hardware: holds the training start pose, serves noise frames, ignores writes."""

    def __init__(self, start: np.ndarray) -> None:
        self._state = start.astype(np.float32).copy()
        self._rng = np.random.default_rng(0)

    def read_state(self) -> np.ndarray:
        return self._state.copy()

    def read_frame(self, view: str) -> np.ndarray:
        h, w = (400, 640) if view == "head" else (1056, 1280)
        return self._rng.integers(0, 255, (h, w, 3), dtype=np.uint8)

    def servo_arms(self, targets: dict[str, float]) -> None:
        for name, value in targets.items():
            self._state[JOINT_NAMES.index(name)] = value

    def move_grippers(self, left: float, right: float) -> None:
        self._state[JOINT_NAMES.index(LEFT_GRIPPER)] = left
        self._state[JOINT_NAMES.index(RIGHT_GRIPPER)] = right

    def move_arms_blocking(self, targets: dict[str, float], velocity: float) -> None:
        self.servo_arms(targets)

    def close(self) -> None:
        pass


# --------------------------------------------------------------------- cameras


class CameraPoller:
    """One thread per camera keeps the newest frame (resized to IMAGE_SIZE) + its age."""

    def __init__(self, robot: Any) -> None:
        self._robot = robot
        self._lock = threading.Lock()
        self._frames: dict[str, np.ndarray] = {}
        self._stamps: dict[str, float] = {}
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._poll, args=(view,), daemon=True, name=f"cam-{view}")
            for view in CAMERAS
        ]
        for t in self._threads:
            t.start()

    def _poll(self, view: str) -> None:
        errors = 0
        while not self._stop.is_set():
            try:
                frame = self._robot.read_frame(view)
            except Exception as exc:  # noqa: BLE001  keep polling; a stale camera stops the run
                errors += 1
                if errors == 1 or errors % 100 == 0:
                    log.error("camera %s: read failed (%d×): %r", view, errors, exc)
                frame = None
            if frame is not None:
                if frame.shape[:2] != (IMAGE_SIZE[1], IMAGE_SIZE[0]):
                    frame = cv2.resize(frame, IMAGE_SIZE)  # plain scale, like training
                with self._lock:
                    self._frames[view] = frame
                    self._stamps[view] = time.monotonic()
            self._stop.wait(1.0 / TICK_HZ)

    def snapshot(self) -> dict[str, np.ndarray] | None:
        with self._lock:
            if len(self._frames) < len(CAMERAS):
                return None
            return dict(self._frames)

    def oldest_age(self) -> float:
        with self._lock:
            if len(self._stamps) < len(CAMERAS):
                return float("inf")
            return time.monotonic() - min(self._stamps.values())

    def stop(self) -> None:
        self._stop.set()


# ---------------------------------------------------------------------- policy


class PolicyClient:
    def __init__(self, url: str, timeout_s: float) -> None:
        self._client = httpx.Client(base_url=url, timeout=timeout_s)

    def health(self) -> dict:
        r = self._client.get("/health")
        r.raise_for_status()
        return r.json()

    def deploy_meta(self) -> dict:
        r = self._client.get("/deploy")
        r.raise_for_status()
        return r.json()

    def predict(self, obs: dict, rtc: dict | None, reset: bool) -> np.ndarray:
        message = dict(obs)
        if rtc:
            message["rtc"] = rtc
        if reset:
            message["reset"] = True
        r = self._client.post(
            "/act",
            content=msgpack.packb(message, default=msgpack_numpy.encode),
            headers={"Content-Type": "application/msgpack"},
        )
        r.raise_for_status()
        actions = msgpack.unpackb(r.content, object_hook=msgpack_numpy.decode)["actions"]
        if not isinstance(actions, np.ndarray) or actions.ndim != 2 or actions.shape[1] != 16:
            raise RuntimeError(f"bad /act response shape: {getattr(actions, 'shape', None)}")
        return actions.astype(np.float32)

    def close(self) -> None:
        self._client.close()


# ---------------------------------------------------------------------- safety


@dataclass
class Limits:
    max_step_delta: float
    max_joint_delta: float
    max_rejections: int
    frame_max_age: float
    bounds: dict[str, tuple[float, float]]


def gripper_bounds(deploy: dict) -> dict[str, tuple[float, float]]:
    lo, hi = deploy["action_range"]["min"], deploy["action_range"]["max"]
    return {
        g: (lo[JOINT_NAMES.index(g)] - GRIPPER_MARGIN, hi[JOINT_NAMES.index(g)] + GRIPPER_MARGIN)
        for g in GRIPPERS
    }


def chunk_ok(chunk: np.ndarray, limits: Limits) -> bool:
    deltas = np.abs(np.diff(chunk[:, ARM_COLS], axis=0))
    return not deltas.size or float(deltas.max()) <= limits.max_step_delta


def clamp(targets: dict[str, float], last: dict[str, float], limits: Limits) -> dict[str, float]:
    out = {}
    for name, value in targets.items():
        prev = last[name]
        value = float(np.clip(value, prev - limits.max_joint_delta, prev + limits.max_joint_delta))
        lo, hi = limits.bounds[name]
        out[name] = float(np.clip(value, lo, hi))
    return out


def start_pose_offenders(state: np.ndarray, deploy: dict, tol: float) -> list[str]:
    mean = np.asarray(deploy["start_pose"]["mean"])
    std = np.asarray(deploy["start_pose"]["std"])
    allowed = np.maximum(3.0 * std, tol)
    off = np.abs(state - mean)
    return [
        f"{JOINT_NAMES[i]}: {state[i]:+.3f} (start {mean[i]:+.3f} ± {allowed[i]:.3f})"
        for i in np.flatnonzero(off > allowed)
    ]


# ------------------------------------------------------------------------ loop


class Runner:
    def __init__(self, robot: Any, client: PolicyClient, args: argparse.Namespace,
                 limits: Limits, horizon: int) -> None:
        self.robot, self.client, self.args, self.limits = robot, client, args, limits
        self.horizon = horizon
        self.cameras = CameraPoller(robot)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="predict")
        self.pending: Future | None = None
        self.steps: np.ndarray | None = None
        self.play = 0
        self.tick = 0  # loop ticks since start
        self.request_tick = 0  # tick at which the pending request was sent
        self.late = 0  # chunks that arrived after their prefetch lead
        self.stale_cache = True
        self.rejections = 0
        self.chunks = 0
        self.paused = False
        self.toggle_pause = threading.Event()  # set by the keyboard thread, handled per tick
        self.stop = threading.Event()
        self.last: dict[str, float] = {}
        self.last_gripper: tuple[float, float] | None = None
        overlap = horizon - args.execute_steps
        self.rtc = (
            {"rtc_overlap_steps": overlap, "rtc_frozen_steps": args.prefetch_lead,
             "rtc_ramp_rate": args.rtc_ramp_rate}
            if args.rtc and 0 < args.prefetch_lead < overlap else None
        )

    def _sync_last(self) -> None:
        state = self.robot.read_state()
        self.last = {n: float(state[JOINT_NAMES.index(n)]) for n in ACTION_SLOTS}

    def _request(self) -> None:
        frames = self.cameras.snapshot()
        if frames is None:
            return  # cameras still warming up
        state = self.robot.read_state()
        obs = {f"video.{v}": frames[v] for v in CAMERAS}
        obs["state"] = state
        obs["instruction"] = self.args.instruction
        reset, self.stale_cache = self.stale_cache, False
        rtc = None if reset else self.rtc

        def predict() -> tuple[np.ndarray, float]:
            t0 = time.perf_counter()
            return self.client.predict(obs, rtc, reset), (time.perf_counter() - t0) * 1e3

        self.request_tick = self.tick
        self.pending = self.executor.submit(predict)

    def _adopt(self) -> None:
        pending, self.pending = self.pending, None
        chunk, latency = pending.result()  # type: ignore[union-attr]
        self.chunks += 1
        if not chunk_ok(chunk, self.limits):
            self.rejections += 1
            self.stale_cache = True
            log.warning("chunk %d rejected (arm jump > %.2f rad), %d in a row",
                        self.chunks, self.limits.max_step_delta, self.rejections)
            if self.rejections >= self.limits.max_rejections:
                raise RuntimeError(f"{self.rejections} consecutive chunks rejected")
            return
        self.rejections = 0
        was_holding = self.steps is None
        # The chunk's step 0 belongs to the tick the request was sent: skip the steps
        # whose time has passed (normally exactly --prefetch-lead; more if it came late).
        elapsed = self.tick - self.request_tick
        if not was_holding and elapsed > self.args.prefetch_lead:
            self.late += 1
            log.warning("chunk %d late: %d ticks after the request (lead %d, %.0f ms) — "
                        "raise --prefetch-lead", self.chunks, elapsed, self.args.prefetch_lead,
                        latency)
        self.steps = chunk
        self.play = 0 if was_holding else min(elapsed, len(chunk) - 1)
        arms = chunk[:, ARM_COLS]
        now = np.array([self.last[n] for n in ARM_SLOTS])
        # jump = how far the first step played from this chunk is from the last command
        jump = float(np.abs(arms[self.play] - now).max())
        if self.args.dry_run or self.args.verbose or self.chunks % 10 == 1:
            log.info("chunk %d  %.0f ms  boundary jump %.3f rad  max |target-now| %.3f rad  "
                     "grippers L %.3f R %.3f", self.chunks, latency, jump,
                     float(np.abs(arms - now).max()), chunk[0, 7], chunk[0, 15])

    def _command(self) -> None:
        if self.steps is None:
            return
        step = self.steps[min(self.play, len(self.steps) - 1)]
        self.play += 1
        raw = dict(zip(ACTION_SLOTS, map(float, step), strict=True))
        targets = clamp(raw, self.last, self.limits)
        if not self.args.dry_run:
            self.robot.servo_arms({n: targets[n] for n in ARM_SLOTS})
            grip = (targets[LEFT_GRIPPER], targets[RIGHT_GRIPPER])
            if self.last_gripper is None or max(
                abs(a - b) for a, b in zip(grip, self.last_gripper, strict=True)
            ) > GRIPPER_EPSILON:
                self.robot.move_grippers(*grip)
                self.last_gripper = grip
            self.last.update(targets)
        else:
            self._sync_last()  # dry run: the robot does not move, so "last" is the real pose

    def _handle_pause(self) -> None:
        if not self.toggle_pause.is_set():
            return
        self.toggle_pause.clear()
        self.paused = not self.paused
        if self.paused:
            self.steps, self.pending, self.stale_cache = None, None, True
            log.info("PAUSED — robot holds; Enter to resume, q + Enter to stop")
        else:
            self._sync_last()
            self.last_gripper = None
            log.info("resumed from the current pose")

    def _tick(self) -> None:
        self.tick += 1
        age = self.cameras.oldest_age()
        if age > self.limits.frame_max_age:
            raise RuntimeError(f"stale camera frame ({age:.2f} s old)")
        self._handle_pause()
        if self.paused:
            return
        lead = self.args.prefetch_lead
        if self.pending is not None and self.pending.done() and (
            self.steps is None or self.play >= self.args.execute_steps + lead
        ):
            self._adopt()
        if self.pending is None and (self.steps is None or self.play >= self.args.execute_steps):
            self._request()
        self._command()

    def _keyboard(self) -> None:
        for line in sys.stdin:
            if line.strip().lower() == "q":
                self.stop.set()
                return
            self.toggle_pause.set()

    def run(self) -> None:
        self._sync_last()
        threading.Thread(target=self._keyboard, daemon=True).start()
        deadline = time.monotonic() + 10.0
        while self.cameras.snapshot() is None:
            if time.monotonic() > deadline:
                raise RuntimeError("no frames from all three cameras within 10 s")
            time.sleep(0.1)
        log.info("running%s — Enter = pause/resume, q + Enter or Ctrl+C = stop",
                 " (DRY RUN: robot will not move)" if self.args.dry_run else "")
        period = 1.0 / TICK_HZ
        try:
            while not self.stop.is_set():
                t0 = time.monotonic()
                self._tick()
                self.stop.wait(max(0.0, period - (time.monotonic() - t0)))
        finally:
            self.cameras.stop()
            self.executor.shutdown(wait=False, cancel_futures=True)
            log.info("stopped after %d chunks (%d late) — robot holds its last position",
                     self.chunks, self.late)


# ------------------------------------------------------------------------ main


def goto_start(robot: Any, deploy: dict, velocity: float) -> None:
    mean = deploy["start_pose"]["mean"]
    arms = {n: float(mean[JOINT_NAMES.index(n)]) for n in ARM_SLOTS}
    print("\n--goto-start will move BOTH ARMS to the training start pose at "
          f"{velocity} rad/s and set the grippers. Clear the workspace.")
    if input("Type 'yes' to move: ").strip().lower() != "yes":
        sys.exit("aborted")
    robot.move_arms_blocking(arms, velocity)
    robot.move_grippers(mean[JOINT_NAMES.index(LEFT_GRIPPER)],
                        mean[JOINT_NAMES.index(RIGHT_GRIPPER)])
    time.sleep(1.5)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--server", required=True, help="policy server, e.g. http://192.168.1.50:8100")
    p.add_argument("--instruction", default="", help="task text (default: the training task)")
    p.add_argument("--dry-run", action="store_true", help="infer but never command the robot")
    p.add_argument("--mock", action="store_true", help="no robot at all (synthetic state/frames)")
    p.add_argument("--goto-start", action="store_true", help="move arms to the start pose first")
    p.add_argument("--goto-velocity", type=float, default=0.3, help="rad/s for --goto-start")
    p.add_argument("--skip-pose-check", action="store_true", help="(not recommended)")
    p.add_argument("--pose-tol", type=float, default=0.03, help="min start-pose tolerance, rad")
    p.add_argument("--gripper-type", default="omnipicker",
                   help="GDK target_type (e.g. ctek90d); ignored on GDK >= 4.1.5")
    p.add_argument("--execute-steps", type=int, default=8, help="chunk steps played per request")
    p.add_argument("--prefetch-lead", type=int, default=4,
                   help="request the next chunk this many ticks early (covers inference latency)")
    p.add_argument("--no-rtc", dest="rtc", action="store_false", help="disable chunk inpainting")
    p.add_argument("--rtc-ramp-rate", type=float, default=5.0,
                   help="RTC blend after the frozen steps: lower = keep more of the old chunk")
    p.add_argument("--verbose", action="store_true",
                   help="log every chunk (latency, boundary jump), not every 10th")
    p.add_argument("--max-step-delta", type=float, default=0.3)
    p.add_argument("--max-joint-delta", type=float, default=0.05, help="rad per tick (30 Hz)")
    p.add_argument("--max-rejections", type=int, default=3)
    p.add_argument("--frame-max-age", type=float, default=0.5)
    p.add_argument("--timeout", type=float, default=5.0, help="policy request timeout, s")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = parse_args()
    client = PolicyClient(args.server, args.timeout)
    try:
        health = client.health()
        deploy = client.deploy_meta()
    except httpx.HTTPError as exc:
        sys.exit(f"policy server {args.server} not usable: {exc}")
    horizon = int(health["action_horizon"])
    log.info("policy server ok: %s (horizon %d, %s)", health["checkpoint"], horizon,
             f"{health.get('denoising_steps')} denoising steps")
    if health.get("rtc") is False and args.rtc:
        log.info("server has no RTC (chunk inpainting): chunks are played without it")
        args.rtc = False
    if not 0 <= args.prefetch_lead <= horizon - args.execute_steps:
        sys.exit("--prefetch-lead + --execute-steps must not exceed the action horizon")
    if not args.instruction:
        if len(deploy["instructions"]) != 1:
            sys.exit(f"pass --instruction; trained tasks: {deploy['instructions']}")
        args.instruction = deploy["instructions"][0]
    log.info("instruction: %r", args.instruction)

    robot: Any = (MockRobot(np.asarray(deploy["start_pose"]["mean"])) if args.mock
                  else G2Robot(args.gripper_type))
    try:
        if args.goto_start and not args.dry_run:
            goto_start(robot, deploy, args.goto_velocity)
        offenders = start_pose_offenders(robot.read_state(), deploy, args.pose_tol)
        if offenders and not args.skip_pose_check:
            print("\nRobot is not at the training start pose:\n  " + "\n  ".join(offenders))
            print("\nMove it there (teleop, or --goto-start for the arms), then retry.")
            sys.exit(1)
        limits = Limits(
            max_step_delta=args.max_step_delta,
            max_joint_delta=args.max_joint_delta,
            max_rejections=args.max_rejections,
            frame_max_age=args.frame_max_age,
            bounds={**JOINT_LIMITS, **gripper_bounds(deploy)},
        )
        Runner(robot, client, args, limits, horizon).run()
    except KeyboardInterrupt:
        log.info("Ctrl+C — stopping; robot holds its last position")
    except Exception as exc:  # any loop failure: stop commanding, robot holds
        log.error("stopped: %s — robot holds its last position", exc)
        sys.exit(1)
    finally:
        robot.close()
        client.close()


if __name__ == "__main__":
    main()
