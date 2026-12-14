"""GR00T N1.7 modality config for the AgiBot G2 (24 DOF, 3 colour cameras).

Imported by GR00T's launcher via --modality-config-path; requires `gr00t` on the
path (train.sh passes it to launch_finetune.py).
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=['head', 'left', 'right']),
    "state": ModalityConfig(delta_indices=[0], modality_keys=['waist', 'head', 'left_arm', 'left_gripper', 'right_arm', 'right_gripper']),
    "action": ModalityConfig(
        delta_indices=list(range(0, 16)),
        modality_keys=['left_arm', 'left_gripper', 'right_arm', 'right_gripper'],
        action_configs=[
        # left_arm
        ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        # left_gripper
        ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        # right_arm
        ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        # right_gripper
        ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0], modality_keys=["annotation.human.task_description"]
    ),
}

register_modality_config(config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
