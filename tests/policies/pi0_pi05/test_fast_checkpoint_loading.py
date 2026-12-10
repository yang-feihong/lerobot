from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from lerobot.policies.pi05.modeling_pi05 import PI05Policy, _load_mem_vit_vision_checkpoint


class TinyPolicy(PI05Policy):
    constructions = []

    def __init__(self, config, initialize_backbone=True):
        torch.nn.Module.__init__(self)
        self.config = config
        self.constructions.append(initialize_backbone)
        self.model = torch.nn.Module()
        self.model.paligemma_with_expert = torch.nn.Module()
        self.model.paligemma_with_expert.paligemma = torch.nn.Linear(2, 2)
        self.model.extra = torch.nn.Parameter(torch.full((2,), 7.0))
        if initialize_backbone:
            with torch.no_grad():
                self.model.paligemma_with_expert.paligemma.weight.fill_(3)
                self.model.paligemma_with_expert.paligemma.bias.fill_(4)

    @staticmethod
    def _fix_pytorch_state_dict_keys(state, config):
        return state


def load_tiny(tmp_path, tensors):
    TinyPolicy.constructions = []
    save_file(tensors, tmp_path / "model.safetensors")
    return TinyPolicy.from_pretrained(
        tmp_path,
        config=SimpleNamespace(mem_vit_checkpoint=None),
        restore_checkpoint_camera_metadata=False,
        initialize_backbone=False,
        strict=False,
    )


def test_fast_loading_preserves_initialized_non_backbone_parameters(tmp_path):
    prefix = "model.paligemma_with_expert.paligemma."
    policy = load_tiny(tmp_path, {
        prefix + "weight": torch.ones(2, 2),
        prefix + "bias": torch.ones(2),
    })
    assert TinyPolicy.constructions == [False]
    assert torch.equal(policy.model.extra, torch.full((2,), 7.0))
    assert torch.equal(policy.model.paligemma_with_expert.paligemma.weight, torch.ones(2, 2))


def test_reusable_base_loading_skips_disk_and_keeps_new_task_initialization(tmp_path, monkeypatch):
    from lerobot.policies.pi05.base_state_cache import BaseStateCache
    cache = BaseStateCache()
    prefix = "model.paligemma_with_expert.paligemma."
    save_file({prefix+"weight":torch.ones(2,2),prefix+"bias":torch.ones(2)}, tmp_path/"model.safetensors")
    options = dict(config=SimpleNamespace(mem_vit_checkpoint=None),
                   restore_checkpoint_camera_metadata=False, initialize_backbone=False,
                   strict=False, base_state_cache=cache)
    first = TinyPolicy.from_pretrained(tmp_path, **options)
    import safetensors.torch
    monkeypatch.setattr(safetensors.torch,"load_file",lambda *_:pytest.fail("base reread from disk"))
    second = TinyPolicy.from_pretrained(tmp_path, **options)
    assert first.model.paligemma_with_expert.paligemma.weight.data_ptr() == second.model.paligemma_with_expert.paligemma.weight.data_ptr()
    assert first.model.extra.data_ptr() != second.model.extra.data_ptr()
    assert torch.equal(second.model.extra,torch.full((2,),7.))


def test_missing_backbone_weights_fall_back_to_normal_initialization(tmp_path):
    policy = load_tiny(tmp_path, {
        "model.paligemma_with_expert.paligemma.weight": torch.ones(2, 2),
    })
    assert TinyPolicy.constructions == [False, True]
    assert torch.equal(policy.model.paligemma_with_expert.paligemma.bias, torch.full((2,), 4.0))
    assert torch.equal(policy.model.paligemma_with_expert.paligemma.weight, torch.ones(2, 2))


def test_mem_mapping_preserves_weights_without_restoring_optimizer(tmp_path, monkeypatch):
    model = torch.nn.Linear(3, 2)
    expected = {key: torch.ones_like(value) for key, value in model.state_dict().items()}
    path = tmp_path / "mem.pt"
    torch.save(
        {"student_vision_tower": expected, "optimizer_state_dict": {"unused": torch.ones(128)}, "step": 3},
        path,
    )
    real_load = torch.load
    calls = []

    def load(*args, **kwargs):
        calls.append(kwargs)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", load)
    _load_mem_vit_vision_checkpoint(model, path)
    assert calls == [dict(map_location="cpu", weights_only=False, mmap=True)]
    for name, actual in model.state_dict().items():
        assert torch.equal(actual, expected[name])
    # Loaded parameters must not alias the mapped archive.
    with torch.no_grad():
        model.weight.zero_()
    assert torch.equal(real_load(path, weights_only=False)["student_vision_tower"]["weight"], expected["weight"])


def test_mem_mapping_rejects_missing_student(tmp_path):
    path = tmp_path / "invalid.pt"
    torch.save({"step": 3}, path)
    with pytest.raises(RuntimeError, match="missing.*student_vision_tower"):
        _load_mem_vit_vision_checkpoint(torch.nn.Linear(3, 2), path)


def test_mem_mapping_keeps_strict_shape_checks(tmp_path):
    path = tmp_path / "wrong_shape.pt"
    torch.save({"student_vision_tower": {"weight": torch.ones(4, 3), "bias": torch.ones(4)}}, path)
    with pytest.raises(RuntimeError, match="size mismatch"):
        _load_mem_vit_vision_checkpoint(torch.nn.Linear(3, 2), path)
