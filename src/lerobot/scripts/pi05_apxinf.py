"""Shared prepared-tensor boundary for version-specific PI0.5 native adapters.

Model loading and RTC API selection belong to the verified delivery adapter.
Image normalization, patch ordering, token selection and output slicing stay here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from lerobot.policies.pi05.modeling_pi05 import preprocess_pi05_images
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


@dataclass(frozen=True)
class PreparedNativeInput:
    patches: np.ndarray
    tokens: np.ndarray
    mask: np.ndarray
    native_buffer: object | None = None


def normalized_image_patches(values):
    """Exact dual-camera NCHW-to-native layout; no image preprocessing."""
    if values.shape != (1, 2, 3, 224, 224):
        raise ValueError("Expected batch size one and two 224x224 views")
    patches = values[0].reshape(2, 3, 16, 14, 16, 14).transpose(0, 2, 4, 1, 3, 5).reshape(512, 588)
    return np.ascontiguousarray(patches, dtype=np.float32)


class ApxInfPreparedPolicy:
    # Every prediction returns a private CPU allocation (including preset heads),
    # never an alias of a native graph's replay buffers. The shared engine may
    # transfer those tensors directly to its output worker without cloning again.
    output_storage_owned = True

    def prepare_inference_noise(self, *, seed=None):
        from lerobot.scripts.pi05_sampling import prepare_flow_noise
        return prepare_flow_noise(self.config, 'cpu', seed=seed)

    @property
    def action_horizon(self):
        return self.config.chunk_size

    @property
    def latent_action_dim(self):
        return self.config.max_action_dim

    @property
    def rtc_action_dim(self):
        return self.config.output_features["action"].shape[0]

    def eval(self):
        return self

    def _rtc_inputs(self, prefix, delay, execution_horizon):
        raise NotImplementedError("A delivery adapter must implement explicit RTC conditioning")

    def _ensure_runner(self):
        if self.runner is None:
            self._runner_geometry_ready = False
            self.runner = self._runner_factory()
            if (self.runner.action_horizon, self.runner.action_dim, self.runner.num_views) != (
                    self.action_horizon, self.latent_action_dim, len(self.config.image_features)):
                raise RuntimeError("Loaded ApxInf network dimensions differ from profile")
            self._runner_geometry_ready = True
        if not getattr(self, '_runner_geometry_ready', True):
            raise RuntimeError("Loaded ApxInf network dimensions differ from profile")

    def _infer_prepared(self, patches, tokens, mask, noise, conditioning):
        return self.runner._infer_patches(
            patches, tokens[0],
            noise[0], **conditioning,
        )

    def _infer_ready(self, ready, noise, conditioning):
        return self._infer_prepared(ready.patches, ready.tokens, ready.mask, noise, conditioning)

    def _prepare_native_text(self, batch):
        mask = batch[OBS_LANGUAGE_ATTENTION_MASK].bool().cpu().numpy()
        tokens = batch[OBS_LANGUAGE_TOKENS].cpu().numpy()
        compact = np.ascontiguousarray(tokens[0][mask[0]], dtype=np.uint32)[None]
        return compact, np.ones(compact.shape, dtype=np.bool_)

    def prepare_inference_inputs(self, batch, *, prepared_images=None):
        patches = self.prepare_image_inputs(batch) if prepared_images is None else prepared_images
        patches = np.ascontiguousarray(patches, dtype=np.float32)
        tokens, mask = self._prepare_native_text(batch)
        # Prepared values are owned, source-bound, and never changed by forward.
        for value in (patches, tokens, mask):
            value.setflags(write=False)
        return PreparedNativeInput(patches, tokens, mask)

    def prepare_image_inputs(self, batch):
        """Prepare patches on the input thread, never call the native runner."""
        keys = tuple(getattr(self.config, "image_features", ()))
        if (
            len(keys) == 2
            and not getattr(self.config, "mem_vit_enabled", False)
            and tuple(getattr(self.config, "image_resolution", ())) == (224, 224)
            and all(
                key in batch
                and isinstance(batch[key], torch.Tensor)
                and batch[key].device.type == "cpu"
                and batch[key].dtype == torch.float32
                and tuple(batch[key].shape) == (1, 3, 224, 224)
                for key in keys
            )
        ):
            # Preserve the two float32 rounding operations while writing
            # directly in native patch order. Never reuse a published buffer:
            # the next observation may be prepared during current inference.
            patches = np.empty((2, 16, 16, 3, 14, 14), dtype=np.float32)
            for camera, key in enumerate(keys):
                pixels = batch[key].detach().numpy()[0]
                np.multiply(
                    pixels.reshape(3, 16, 14, 16, 14).transpose(1, 3, 0, 2, 4),
                    np.float32(2), out=patches[camera],
                )
            np.subtract(patches, np.float32(1), out=patches)
            return patches.reshape(512, 588)
        images, masks, _ = preprocess_pi05_images(batch, self.config, torch.device("cpu"))
        if len(images) != 2 or any(not bool(mask.all()) for mask in masks):
            raise ValueError("This ApxInf handoff requires both cameras")
        values = torch.stack(images, dim=1).detach().numpy()
        return normalized_image_patches(values)

    def predict_action_chunk(self, batch, *, noise=None, inference_delay=0, prev_chunk_left_over=None,
                             prepared_images=None, execution_horizon=None):
        conditioning = self._rtc_inputs(prev_chunk_left_over, inference_delay, execution_horizon)
        self._ensure_runner()
        ready = (prepared_images if isinstance(prepared_images, PreparedNativeInput)
                 else self.prepare_inference_inputs(batch, prepared_images=prepared_images))
        if noise is None:
            noise = torch.randn(1, self.action_horizon, self.latent_action_dim)
        latent = noise.detach().cpu().numpy()
        if latent.shape != (1, self.action_horizon, self.latent_action_dim):
            raise ValueError("Flow noise shape differs from checkpoint horizon/latent action width")
        result = np.asarray(
            self._infer_ready(
                ready,
                np.ascontiguousarray(latent, dtype=np.float32),
                conditioning,
            ),
            dtype=np.float32,
        )
        if result.shape != (self.action_horizon, self.latent_action_dim) or not np.isfinite(result).all():
            raise RuntimeError("Invalid ApxInf action tensor")
        return torch.from_numpy(result[None, :, :self.rtc_action_dim].copy())

    predict_action_chunk_in_eval = predict_action_chunk

    def close(self):
        self.runner = None
