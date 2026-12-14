# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2026 EXXETA AG
# SPDX-License-Identifier: Apache-2.0
#
# RtcGr00tPolicy._get_action is adapted from gr00t/policy/gr00t_policy.py in NVIDIA
# Isaac-GR00T (https://github.com/NVIDIA/Isaac-GR00T), licensed under the Apache
# License, Version 2.0. Modified: previous-chunk injection and options forwarding.

"""Gr00tPolicy subclass that enables GR00T N1.7's native Real-Time-Chunking inpainting.

If the model inputs contain an ``action`` tensor (the previous chunk, in the model's
normalized action space), the flow-matching sampler inpaints the new chunk: the first
``rtc_frozen_steps`` are frozen, an exponential velocity ramp (``rtc_ramp_rate``) covers
the rest of the ``rtc_overlap_steps`` overlap, and only the tail is denoised freely.
``Gr00tPolicy._get_action`` does not pass this through, hence this subclass. Its
``_get_action`` mirrors the parent implementation at the pinned Isaac-GR00T commit,
adding only the previous-chunk injection and options forwarding.

Without ``options`` (or after ``reset_rtc()``) it behaves exactly like Gr00tPolicy.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from gr00t.data.types import MessageType
from gr00t.policy.gr00t_policy import Gr00tPolicy, _rec_to_dtype


class RtcGr00tPolicy(Gr00tPolicy):
    """Gr00tPolicy with optional RTC inpainting across consecutive chunks.

    Pass ``options={"rtc_overlap_steps": int, "rtc_frozen_steps": int,
    "rtc_ramp_rate": float}`` to ``get_action``. The first call after
    construction or ``reset_rtc()`` runs without inpainting (no previous chunk);
    subsequent calls inpaint against the cached previous prediction.
    """

    _last_action_pred: torch.Tensor | None = None

    def reset_rtc(self) -> None:
        self._last_action_pred = None

    @property
    def denoising_steps(self) -> int:
        return self.model.action_head.num_inference_timesteps

    @denoising_steps.setter
    def denoising_steps(self, steps: int) -> None:
        if steps < 1:
            raise ValueError(f"denoising steps must be >= 1, got {steps}")
        self.model.action_head.num_inference_timesteps = steps

    def _get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        unbatched_observations = self._unbatch_observation(observation)
        processed_inputs = []
        states = []
        for obs in unbatched_observations:
            vla_step_data = self._to_vla_step_data(obs)
            states.append(vla_step_data.states)
            messages = [{"type": MessageType.EPISODE_STEP.value, "content": vla_step_data}]
            processed_inputs.append(self.processor(messages))

        collated_inputs = self.collate_fn(processed_inputs)
        collated_inputs = _rec_to_dtype(collated_inputs, dtype=torch.bfloat16)

        model_options: dict[str, Any] | None = None
        rtc_active = False
        if options and "rtc_overlap_steps" in options and self._last_action_pred is not None:
            action_horizon = len(self.modality_configs["action"].delta_indices)
            assert options["rtc_frozen_steps"] < options["rtc_overlap_steps"] <= action_horizon
            collated_inputs["inputs"]["action"] = self._last_action_pred
            model_options = {
                "action_horizon": action_horizon,
                "rtc_overlap_steps": options["rtc_overlap_steps"],
                "rtc_frozen_steps": options["rtc_frozen_steps"],
                "rtc_ramp_rate": options.get("rtc_ramp_rate", 5.0),
            }
            rtc_active = True

        with torch.inference_mode():
            model_pred = self.model.get_action(**collated_inputs, options=model_options)
        normalized_action = model_pred["action_pred"].float()
        self._last_action_pred = normalized_action.clone()

        batched_states = {}
        for k in self.modality_configs["state"].modality_keys:
            batched_states[k] = np.stack([s[k] for s in states], axis=0)  # (B, T, D)
        unnormalized_action = self.processor.decode_action(
            normalized_action.cpu().numpy(), self.embodiment_tag, batched_states
        )

        casted_action = {
            key: value.astype(np.float32) for key, value in unnormalized_action.items()
        }
        return casted_action, {"rtc_active": rtc_active}
