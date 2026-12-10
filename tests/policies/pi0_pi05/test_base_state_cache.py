import torch
from lerobot.policies.pi05.base_state_cache import BaseStateCache


def test_retains_device_storage_but_not_task_mutations(tmp_path):
    base = tmp_path / "base"
    base.write_bytes(b"base")
    cache = BaseStateCache()
    cache.bind({"policy_base": base})
    first = torch.nn.Linear(3, 2)
    cache.capture(first, first.state_dict(), set())
    second = torch.nn.Linear(3, 2)
    assert cache.restore(second) is not None
    assert first.weight.data_ptr() == second.weight.data_ptr()
    assert cache.reused_bytes == 32
    with torch.no_grad():
        first.weight.add_(1)
    assert cache.restore(torch.nn.Linear(3, 2)) is None


def test_base_change_and_architecture_change_do_not_reuse(tmp_path):
    base = tmp_path / "base"
    base.write_bytes(b"base")
    cache = BaseStateCache()
    cache.bind({"policy_base": base})
    first = torch.nn.Linear(3, 2)
    cache.capture(first, first.state_dict(), set())
    assert cache.restore(torch.nn.Linear(4, 2)) is None
    base.write_bytes(b"different")
    cache.bind({"policy_base": base})
    assert cache.restore(torch.nn.Linear(3, 2)) is None


def test_declared_weight_change_invalidates_but_tokenizer_change_does_not(tmp_path):
    base = tmp_path / "base"
    base.write_bytes(b"base")
    cache = BaseStateCache()
    paths = {"policy_base":base}
    manifest = {"requirements":{"policy_base":{"sha256":"one"},"policy_tokenizer":{"sha256":"a"}}}
    cache.bind(paths,manifest=manifest)
    model = torch.nn.Linear(3,2)
    cache.capture(model,model.state_dict(),set())
    manifest['requirements']['policy_tokenizer']['sha256'] = 'b'
    cache.bind(paths,manifest=manifest)
    assert cache.restore(torch.nn.Linear(3,2)) is not None
    manifest['requirements']['policy_base']['sha256'] = 'two'
    cache.bind(paths,manifest=manifest)
    assert cache.restore(torch.nn.Linear(3,2)) is None
