"""Worker-owned, read-only references to pristine base tensors, never adapters."""

from pathlib import Path
import json


def _base_identity(paths, manifest):
    identity = []
    for role, path in sorted(paths.items()):
        path = Path(path).resolve()
        if path.is_dir():
            path = path / "model.safetensors"
        stat = path.stat()
        identity.append((role, str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns))
    requirements = (manifest or {}).get("requirements", {})
    return (tuple(identity), json.dumps({role: requirements.get(role) for role in paths}, sort_keys=True))


def checkpoint_base_identity(policy_path):
    from lerobot.policies.base_artifacts import load_manifest, resolve_checkpoint_bases
    manifest = load_manifest(policy_path)
    if manifest is None:
        return None
    paths = resolve_checkpoint_bases(policy_path, verify_hash=False)
    return _base_identity({role:path for role,path in paths.items()
                           if role in {"policy_base", "mem_vit_base"}}, manifest)


class BaseStateCache:
    def __init__(self):
        self.identity = None
        self.tensors = {}
        self.versions = {}
        self.mem_keys = set()
        self.reused_bytes = 0

    def bind(self, paths, *, manifest=None):
        identity = _base_identity(paths, manifest)
        if identity != self.identity:
            self.tensors.clear()
            self.versions.clear()
            self.mem_keys.clear()
            self.identity = identity
        self.reused_bytes = 0

    def restore(self, model):
        current = model.state_dict()
        backbone = {key for key in current if key.startswith("model.paligemma_with_expert.")}
        if not self.tensors or not backbone <= self.tensors.keys() or any(
            key not in current or current[key].shape != value.shape or current[key].dtype != value.dtype
            or current[key].device != value.device or value._version != self.versions[key]
            for key, value in self.tensors.items()
        ):
            return None
        # assign=True retains device storage. copy_ would needlessly duplicate
        # all frozen weights. PEFT will create its own task-specific wrappers.
        result = model.load_state_dict(self.tensors, strict=False, assign=True)
        self.reused_bytes = sum(t.numel() * t.element_size() for t in self.tensors.values())
        return result

    def capture(self, model, loaded_keys, mem_keys):
        state = model.state_dict()
        self.mem_keys = set(mem_keys)
        self.tensors = {key: state[key] for key in set(loaded_keys) | self.mem_keys if key in state}
        self.versions = {key: value._version for key, value in self.tensors.items()}

    def has_complete_vision(self, model):
        keys = {key for key in model.state_dict() if
                key.startswith("model.paligemma_with_expert.paligemma.model.vision_tower.")}
        return bool(keys) and keys == self.mem_keys
