"""π0.5 (openpi) for the AgiBot G2: data transforms and the training config.

Shared by pi05/train_pi05.py and pi05/serve_pi05.py, so training and serving build the
exact same pipeline from one saved spec (<run-dir>/g2_pi05.json).

Data contract (the g2-recorder LeRobot v2.1 dataset, ideally the prepared copy from
train/prepare_dataset.py so every camera is 640x400 like the runner's live frames):

  observation.state                  (24,)  waist 5, head 3, left arm 7, left gripper,
                                            right arm 7, right gripper
  action                             (24,)  same order, absolute joint targets
  observation.images.head_color      -> base_0_rgb
  observation.images.hand_left_color -> left_wrist_0_rgb
  observation.images.hand_right_color-> right_wrist_0_rgb

The model sees and predicts only the 16 arm + gripper columns (8:24), the same 16 the
runner commands. Arm joints are trained as deltas to the current state (openpi's usual
setup for absolute joint targets), grippers stay absolute.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any

import einops
import numpy as np
import openpi.training.config as _config
import openpi.training.optimizer as _optimizer
import openpi.transforms as _transforms
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.training import weight_loaders
from PIL import Image

SPEC_FILE = "g2_pi05.json"
DEPLOY_FILE = "g2_deploy.json"
BASE_PARAMS = "gs://openpi-assets/checkpoints/pi05_base/params"

ARM_GRIPPER = slice(8, 24)  # columns of the 24-D state/action the model uses
NUM_ACTIONS = 16  # left arm 7, left gripper, right arm 7, right gripper
# Arm joints as deltas to the state, grippers absolute (left arm, L gripper, right arm, R gripper).
DELTA_MASK = _transforms.make_bool_mask(7, -1, 7, -1)
IMAGE_HW = (400, 640)  # every view plain-resized to this, like prepare_dataset.py and the runner
VIEWS = {  # model image key <- G2 view
    "base_0_rgb": "head",
    "left_wrist_0_rgb": "left",
    "right_wrist_0_rgb": "right",
}
DATASET_KEYS = {
    "head": "observation.images.head_color",
    "left": "observation.images.hand_left_color",
    "right": "observation.images.hand_right_color",
}


def _to_uint8_hwc(image: Any) -> np.ndarray:
    """LeRobot gives float CHW in [0, 1]; the runner sends uint8 HWC. Both -> uint8 HWC 400x640."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).clip(0, 255).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
        image = einops.rearrange(image, "c h w -> h w c")
    if image.shape[:2] != IMAGE_HW:
        image = np.asarray(
            Image.fromarray(image).resize((IMAGE_HW[1], IMAGE_HW[0]), Image.BILINEAR)
        )
    return image


@dataclasses.dataclass(frozen=True)
class G2Inputs(_transforms.DataTransformFn):
    """{images: {head, left, right}, state (24,), [actions (H, 24)], [prompt]} -> model inputs."""

    def __call__(self, data: dict) -> dict:
        images = {key: _to_uint8_hwc(data["images"][view]) for key, view in VIEWS.items()}
        inputs = {
            "state": np.array(data["state"], dtype=np.float32)[ARM_GRIPPER].copy(),
            "image": images,
            "image_mask": {key: np.True_ for key in VIEWS},
        }
        if "actions" in data:
            # copy: openpi's DeltaActions edits in place, never touch the caller's arrays
            inputs["actions"] = np.array(data["actions"], dtype=np.float32)[..., ARM_GRIPPER].copy()
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class G2Outputs(_transforms.DataTransformFn):
    """Model output (H, 32 padded) -> (H, 16) absolute targets in the runner's column order."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :NUM_ACTIONS], dtype=np.float32)}


@dataclasses.dataclass(frozen=True)
class G2DataConfig(_config.DataConfigFactory):
    """A g2-recorder dataset under $HF_LEROBOT_HOME/<repo_id> (a local folder, no Hub)."""

    @staticmethod
    def repack() -> _transforms.Group:
        return _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": dict(DATASET_KEYS),
                        "state": "observation.state",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )

    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        data_transforms = _transforms.Group(inputs=[G2Inputs()], outputs=[G2Outputs()]).push(
            inputs=[_transforms.DeltaActions(DELTA_MASK)],
            outputs=[_transforms.AbsoluteActions(DELTA_MASK)],
        )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack(),
            data_transforms=data_transforms,
            model_transforms=_config.ModelTransformFactory()(model_config),
            action_sequence_keys=("action",),
        )


@dataclasses.dataclass(frozen=True)
class RunSpec:
    """Everything that defines a run; saved as <run-dir>/g2_pi05.json at training start."""

    run_dir: str  # absolute
    dataset: str  # absolute path of the (prepared) LeRobot v2.1 dataset
    steps: int = 10_000
    batch_size: int = 32
    action_horizon: int = 30  # 1 s at 30 fps
    lora: bool = True  # full fine-tuning needs ~70 GB+ GPU memory
    lr: float = 2.5e-5
    num_workers: int = 4
    save_every: int = 1000
    keep_every: int = 5000
    seed: int = 42
    wandb: bool = False
    dummy_model: bool = False  # tiny random model, only to test the pipeline end to end

    @property
    def repo_id(self) -> str:
        return pathlib.Path(self.dataset).name

    @property
    def lerobot_home(self) -> str:
        return str(pathlib.Path(self.dataset).parent)

    def save(self) -> pathlib.Path:
        path = pathlib.Path(self.run_dir) / SPEC_FILE
        path.write_text(json.dumps(dataclasses.asdict(self), indent=2))
        return path

    @classmethod
    def load(cls, run_dir: str | pathlib.Path) -> RunSpec:
        return cls(**json.loads((pathlib.Path(run_dir) / SPEC_FILE).read_text()))


def make_train_config(spec: RunSpec) -> _config.TrainConfig:
    """openpi TrainConfig for a run. Checkpoints: <run-dir>/checkpoints/<step>/;
    norm stats: <run-dir>/<dataset-id>/norm_stats.json."""
    run = pathlib.Path(spec.run_dir)
    if spec.dummy_model:
        variants = {"paligemma_variant": "dummy", "action_expert_variant": "dummy"}
    elif spec.lora:
        variants = {"paligemma_variant": "gemma_2b_lora", "action_expert_variant": "gemma_300m_lora"}
    else:
        variants = {}
    model = pi0_config.Pi0Config(pi05=True, action_horizon=spec.action_horizon, **variants)
    freeze = model.get_freeze_filter() if (spec.lora and not spec.dummy_model) else None
    extra: dict[str, Any] = {"freeze_filter": freeze} if freeze is not None else {}
    return _config.TrainConfig(
        name=run.name,
        exp_name="checkpoints",
        model=model,
        data=G2DataConfig(repo_id=spec.repo_id, base_config=_config.DataConfig(prompt_from_task=True)),
        weight_loader=(
            weight_loaders.NoOpWeightLoader()
            if spec.dummy_model
            else weight_loaders.CheckpointWeightLoader(BASE_PARAMS)
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=min(1000, max(1, spec.steps // 10)),
            peak_lr=spec.lr,
            decay_steps=spec.steps,
            decay_lr=spec.lr / 10,
        ),
        ema_decay=None if spec.lora else 0.99,
        assets_base_dir=str(run.parent),
        checkpoint_base_dir=str(run.parent),
        seed=spec.seed,
        batch_size=spec.batch_size,
        num_workers=spec.num_workers,
        num_train_steps=spec.steps,
        save_interval=spec.save_every,
        keep_period=spec.keep_every,
        wandb_enabled=spec.wandb,
        project_name="g2-pi05",
        **extra,
    )


def register(config: _config.TrainConfig) -> None:
    """Make openpi's own scripts (compute_norm_stats, train) find the config by name."""
    _config._CONFIGS_DICT[config.name] = config
