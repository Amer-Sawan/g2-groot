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

Relative action groups (the G2 arms) are offsets from the joint state at request
time. With ``shift_prev = True`` the previous chunk is re-expressed relative to the new
request's state before it is inpainted. Off by default: on the G2 it made motion more
jittery, most likely because the shifted early steps fall outside the per-step
normalization range and GR00T clips them (``rtc clipped`` in the server log shows how
often). ``last_rtc_shift`` / ``last_rtc_clipped`` are logged either way.

Without ``options`` (or after ``reset_rtc()``) it behaves exactly like Gr00tPolicy.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from gr00t.data.types import ActionRepresentation, MessageType
from gr00t.data.utils import normalize_values_meanstd, normalize_values_minmax
from gr00t.policy.gr00t_policy import Gr00tPolicy, _rec_to_dtype


class RtcGr00tPolicy(Gr00tPolicy):
    """Gr00tPolicy with optional RTC inpainting across consecutive chunks.

    Pass ``options={"rtc_overlap_steps": int, "rtc_frozen_steps": int,
    "rtc_ramp_rate": float}`` to ``get_action``. The first call after
    construction or ``reset_rtc()`` runs without inpainting (no previous chunk);
    subsequent calls inpaint against the cached previous prediction.
    """

    _last_action_pred: torch.Tensor | None = None
    _last_ref_states: dict[str, np.ndarray] | None = None
    shift_prev: bool = False  # re-express the previous chunk relative to the new state
    last_rtc_shift: float = 0.0  # max |state change| (rad) between the last two requests
    last_rtc_clipped: float = 0.0  # share of shifted prefix values outside [-1, 1]

    def reset_rtc(self) -> None:
        self._last_action_pred = None
        self._last_ref_states = None

    def _relative_groups(self) -> list[tuple[str, str, int, int]]:
        """(action key, state key, start column, dim) for every relative action group."""
        sap = self.processor.state_action_processor
        if not sap.use_relative_action:
            return []
        tag = self.embodiment_tag.value
        cfg = self.modality_configs["action"]
        out, start = [], 0
        for key, ac in zip(cfg.modality_keys, cfg.action_configs or [None] * len(cfg.modality_keys)):
            dim = int(sap.norm_params[tag]["action"][key]["dim"].item())
            if ac is not None and ac.rep == ActionRepresentation.RELATIVE:
                out.append((key, ac.state_key or key, start, dim))
            start += dim
        return out

    def _ref_states(self, states: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        """Reference state per relative group, (B, D): the last state step, as GR00T uses."""
        return {
            skey: np.stack([np.asarray(s[skey])[-1] for s in states]).astype(np.float64)
            for _, skey, _, _ in self._relative_groups()
        }

    def _shift_prev(self, prev: torch.Tensor, new_ref: dict[str, np.ndarray]) -> torch.Tensor:
        """Re-express the previous normalized chunk relative to the new reference state.

        Joint relative actions are ``target - ref`` and normalization is affine, so the
        shift is ``norm(-(ref_new - ref_old)) - norm(0)`` per group, per step.
        """
        prev = prev.clone()
        self.last_rtc_shift = self.last_rtc_clipped = 0.0
        if not self._last_ref_states:
            return prev
        original = prev.clone()
        sap = self.processor.state_action_processor
        tag = self.embodiment_tag.value
        horizon = len(self.modality_configs["action"].delta_indices)
        meanstd = self.modality_configs["action"].mean_std_embedding_keys or []
        for key, skey, start, dim in self._relative_groups():
            delta = new_ref[skey] - self._last_ref_states[skey]  # (B, D)
            self.last_rtc_shift = max(self.last_rtc_shift, float(np.abs(delta).max()))
            params = sap.norm_params[tag]["action"][key]
            norm = normalize_values_meanstd if key in meanstd else normalize_values_minmax
            for b in range(delta.shape[0]):
                moved = np.tile(-delta[b], (horizon, 1))
                shift = norm(moved, params) - norm(np.zeros_like(moved), params)  # (T, D)
                prev[b, :horizon, start : start + dim] += torch.as_tensor(
                    shift, dtype=prev.dtype, device=prev.device
                )
        overlap = prev[:, :horizon]
        self.last_rtc_clipped = float((overlap.abs() > 1.0).float().mean())
        return prev if self.shift_prev else original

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
        self.last_rtc_shift = self.last_rtc_clipped = 0.0
        rtc_active = False
        if options and "rtc_overlap_steps" in options and self._last_action_pred is not None:
            action_horizon = len(self.modality_configs["action"].delta_indices)
            assert options["rtc_frozen_steps"] < options["rtc_overlap_steps"] <= action_horizon
            collated_inputs["inputs"]["action"] = self._shift_prev(
                self._last_action_pred, self._ref_states(states)
            )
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
        self._last_ref_states = self._ref_states(states)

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
