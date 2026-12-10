from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from lerobot.scripts import pi05_apxinf as module
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


@pytest.mark.parametrize("layout", ["contiguous", "transpose", "channels_last"])
@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_cpu_patch_fusion_is_exact_ordered_and_owned(layout, seed):
    policy = module.ApxInfPreparedPolicy()
    policy.config = SimpleNamespace(
        image_features=("wrist", "base"), image_resolution=(224, 224), mem_vit_enabled=False,
    )
    batch = {}
    for key in policy.config.image_features:
        pixels = torch.from_numpy(
            np.random.default_rng(seed + len(batch)).random((1, 3, 224, 224), dtype=np.float32)
        )
        if layout == "transpose":
            pixels = pixels.transpose(-1, -2)
        elif layout == "channels_last":
            pixels = pixels.contiguous(memory_format=torch.channels_last)
        batch[key] = pixels
    images, _, _ = module.preprocess_pi05_images(batch, policy.config, torch.device("cpu"))
    reference = torch.stack(images, dim=1).numpy()[0]
    reference = reference.reshape(2, 3, 16, 14, 16, 14).transpose(0, 2, 4, 1, 3, 5).reshape(512, 588)
    actual = policy.prepare_image_inputs(batch)
    np.testing.assert_array_equal(actual, reference)
    assert actual.dtype == np.float32 and actual.flags.c_contiguous
    saved = actual.copy()
    policy.prepare_image_inputs({key: value * 0 for key, value in batch.items()})
    np.testing.assert_array_equal(actual, saved)
    assert all(not np.shares_memory(actual, value.numpy()) for value in batch.values())


def test_cpu_patch_fusion_retains_resize_and_missing_camera_validation():
    policy = module.ApxInfPreparedPolicy()
    policy.config = SimpleNamespace(
        image_features=("base", "wrist"), image_resolution=(224, 224), mem_vit_enabled=False,
    )
    batch = {key: torch.rand(1, 3, 29, 37) for key in policy.config.image_features}
    images, _, _ = module.preprocess_pi05_images(batch, policy.config, torch.device("cpu"))
    reference = torch.stack(images, dim=1).numpy()[0]
    reference = reference.reshape(2, 3, 16, 14, 16, 14).transpose(0, 2, 4, 1, 3, 5).reshape(512, 588)
    np.testing.assert_array_equal(policy.prepare_image_inputs(batch), reference)
    with pytest.raises(ValueError):
        policy.prepare_image_inputs({"base": batch["base"]})


def test_shared_boundary_uses_delivery_specific_conditioning(monkeypatch):
    policy = module.ApxInfPreparedPolicy()
    policy.config = SimpleNamespace(chunk_size=50,max_action_dim=32,output_features={"action":SimpleNamespace(shape=[10])})
    policy._rtc_inputs = Mock(return_value={"prefix":"explicit"})
    policy.runner = SimpleNamespace(_infer_patches=Mock(return_value=np.ones((50,32), np.float32)))
    images = [torch.arange(3*224*224, dtype=torch.float32).reshape(1,3,224,224)]*2
    monkeypatch.setattr(module, "preprocess_pi05_images", lambda *args: (images, [torch.tensor([True])]*2, None))
    batch = {OBS_LANGUAGE_TOKENS:torch.tensor([[9,8,0]]), OBS_LANGUAGE_ATTENTION_MASK:torch.tensor([[True,True,False]])}
    out = policy.predict_action_chunk(batch, noise=torch.zeros(1,50,32), inference_delay=5, prev_chunk_left_over="previous")
    policy._rtc_inputs.assert_called_once_with("previous", 5, None)
    call = policy.runner._infer_patches.call_args
    assert call.kwargs == {"prefix":"explicit"}
    np.testing.assert_array_equal(call.args[1], [9,8])
    patches = call.args[0]
    assert patches.shape == (512,588) and patches.flags.c_contiguous
    np.testing.assert_array_equal(patches[0], images[0][0,:,:14,:14].reshape(-1).numpy())
    assert out.shape == (1,50,10) and out.eq(1).all()


def test_no_legacy_loader_or_implicit_rtc():
    assert not hasattr(module, "ApxInfPolicy")
    with pytest.raises(NotImplementedError):
        module.ApxInfPreparedPolicy()._rtc_inputs(None, 0, None)


def test_ready_patches_are_identical_and_native_stays_on_inference_thread(monkeypatch):
    from threading import Thread, get_ident
    policy = module.ApxInfPreparedPolicy()
    policy.config = SimpleNamespace(chunk_size=50,max_action_dim=32,output_features={"action":SimpleNamespace(shape=[10])})
    policy._rtc_inputs = Mock(return_value={})
    policy.runner = SimpleNamespace(_infer_patches=Mock(return_value=np.ones((50,32), np.float32)))
    images = [torch.arange(3*224*224, dtype=torch.float32).reshape(1,3,224,224)]*2
    preprocess = Mock(return_value=(images,[torch.tensor([True])]*2,None))
    monkeypatch.setattr(module, 'preprocess_pi05_images', preprocess)
    batch = {OBS_LANGUAGE_TOKENS:torch.tensor([[9,8,0]]), OBS_LANGUAGE_ATTENTION_MASK:torch.tensor([[True,True,False]])}
    prepared = []
    worker = Thread(target=lambda: prepared.append(policy.prepare_image_inputs(batch)))
    worker.start(); worker.join(2)
    assert not worker.is_alive()
    policy.runner._infer_patches.assert_not_called()
    policy.predict_action_chunk(batch,noise=torch.zeros(1,50,32),prepared_images=prepared[0])
    assert preprocess.call_count == 1
    native_patches = policy.runner._infer_patches.call_args.args[0]
    np.testing.assert_array_equal(native_patches, prepared[0])
    assert native_patches.shape == (512,588) and native_patches.flags.c_contiguous
