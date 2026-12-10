#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import json
import copy
import logging
import shutil
from contextlib import contextmanager
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from lerobot.configs.train import TrainPipelineConfig
from lerobot.optim import (
    load_optimizer_state,
    load_optimizer_state_dict,
    load_scheduler_state,
    save_optimizer_state,
    save_scheduler_state,
)
from lerobot.policies import PreTrainedPolicy
from lerobot.policies.base_artifacts import artifact_uri, write_manifest
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.processor import PolicyProcessorPipeline
from lerobot.utils.constants import (
    CHECKPOINTS_DIR,
    LAST_CHECKPOINT_LINK,
    PRETRAINED_MODEL_DIR,
    TRAINING_STATE_DIR,
    TRAINING_STEP,
)
from lerobot.utils.hub import find_latest_hub_checkpoint
from lerobot.utils.io_utils import load_json, write_json
from lerobot.utils.random_utils import load_rng_state, save_rng_state


@contextmanager
def _peft_modules_to_save_from_state_dict(policy):
    """Keep PEFT checkpoint export from re-reading FSDP-wrapped modules.

    PEFT's ``ModulesToSaveWrapper.adapter_state_dict`` discovers its keys by calling
    ``state_dict()`` on the wrapped module even when a complete state dict was supplied by the
    caller. Nested FSDP modules turn that discovery call into another all-gather. At checkpoint
    time only rank 0 serializes, so that extra collective deadlocks against the other ranks'
    barrier.

    The supplied module-relative state dict already contains the exact keys PEFT needs. During
    serialization, read those keys directly and restore PEFT's methods immediately afterwards.
    """
    from peft.utils.other import ModulesToSaveWrapper

    patched_modules = []
    for module in policy.modules():
        if not isinstance(module, ModulesToSaveWrapper):
            continue
        original_method = module.adapter_state_dict

        def adapter_state_dict(adapter_name, state_dict):
            prefix = f"modules_to_save.{adapter_name}."
            return {key.removeprefix(prefix): value for key, value in state_dict.items() if key.startswith(prefix)}

        module.adapter_state_dict = adapter_state_dict
        patched_modules.append((module, original_method))

    try:
        yield
    finally:
        for module, original_method in patched_modules:
            module.adapter_state_dict = original_method


def _append_peft_base_weights(
    pretrained_dir: Path,
    model_state_dict: dict,
    *,
    key_fragment: str,
) -> int:
    """Add required base weights to a PEFT adapter checkpoint.

    PEFT saves LoRA tensors and ``modules_to_save`` but omits the MEM-ViT base tensors. Keeping
    those tensors alongside every MEM adapter makes resume and inference independent of the
    distillation checkpoint's original host path.
    """
    from peft.utils.constants import SAFETENSORS_WEIGHTS_NAME
    from safetensors.torch import load_file, save_file

    extra_state = {
        key: value
        for key, value in model_state_dict.items()
        if key_fragment in key and ".lora_" not in key
    }
    if not extra_state:
        raise RuntimeError(f"No state-dict keys matched required PEFT base-weight fragment {key_fragment!r}")

    adapter_path = pretrained_dir / SAFETENSORS_WEIGHTS_NAME
    adapter_state = load_file(adapter_path)
    adapter_state.update(extra_state)
    adapter_state = {key: value.contiguous() for key, value in adapter_state.items()}

    temporary_path = adapter_path.with_suffix(f"{adapter_path.suffix}.tmp")
    save_file(adapter_state, temporary_path, metadata={"format": "pt"})
    temporary_path.replace(adapter_path)
    return len(extra_state)


def _replace_saved_artifact_paths(pretrained_dir: Path, policy_cfg: PI05Config) -> None:
    """Remove host-specific base paths from newly written checkpoint metadata."""
    policy_uri = artifact_uri(policy_cfg.policy_base_artifact_id)
    mem_vit_uri = (
        artifact_uri(policy_cfg.mem_vit_artifact_id)
        if policy_cfg.mem_vit_artifact_id is not None
        else None
    )

    def replace_named_paths(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"base_model_name_or_path", "pretrained_path"}:
                    value[key] = policy_uri
                elif key == "mem_vit_checkpoint" and mem_vit_uri is not None:
                    value[key] = mem_vit_uri
                else:
                    replace_named_paths(item)
        elif isinstance(value, list):
            for item in value:
                replace_named_paths(item)

    for filename in ("adapter_config.json", "config.json", "train_config.json"):
        path = pretrained_dir / filename
        if not path.is_file():
            continue
        parsed = json.loads(path.read_text(encoding="utf-8"))
        replace_named_paths(parsed)
        path.write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
    processor_path = pretrained_dir / "policy_preprocessor.json"
    if processor_path.is_file() and policy_cfg.policy_tokenizer_artifact_id is not None:
        payload = json.loads(processor_path.read_text(encoding="utf-8"))
        tokenizer_uri = artifact_uri(policy_cfg.policy_tokenizer_artifact_id)
        for step in payload.get("steps", []):
            step_config = step.get("config", {})
            if step.get("registry_name") == "tokenizer_processor" and step_config.get("tokenizer_name"):
                step_config["tokenizer_name"] = tokenizer_uri
        processor_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def get_step_identifier(step: int, total_steps: int) -> str:
    num_digits = max(6, len(str(total_steps)))
    return f"{step:0{num_digits}d}"


def get_step_checkpoint_dir(output_dir: Path, total_steps: int, step: int) -> Path:
    """Returns the checkpoint sub-directory corresponding to the step number."""
    step_identifier = get_step_identifier(step, total_steps)
    return output_dir / CHECKPOINTS_DIR / step_identifier


def save_training_step(
    step: int, save_dir: Path, num_processes: int | None = None, batch_size: int | None = None
) -> None:
    state: dict = {"step": step}
    # num_processes and batch_size are recorded so a resumed run can detect a changed world size or
    # batch size: the sampler's resume offset is computed from the (num_processes, batch_size) that
    # produced `step`, since both scale how many sampler positions a step consumes (see
    # compute_sampler_state).
    if num_processes is not None:
        state["num_processes"] = num_processes
    if batch_size is not None:
        state["batch_size"] = batch_size
    write_json(state, save_dir / TRAINING_STEP)


def load_training_step(save_dir: Path) -> int:
    training_step = load_json(save_dir / TRAINING_STEP)
    return training_step["step"]


def load_training_num_processes(checkpoint_dir: Path) -> int | None:
    """World size recorded at checkpoint time, or None for checkpoints written before it was stored."""
    return load_json(checkpoint_dir / TRAINING_STATE_DIR / TRAINING_STEP).get("num_processes")


def load_training_batch_size(checkpoint_dir: Path) -> int | None:
    """Per-process batch size recorded at checkpoint time, or None for older checkpoints."""
    return load_json(checkpoint_dir / TRAINING_STATE_DIR / TRAINING_STEP).get("batch_size")


def update_last_checkpoint(checkpoint_dir: Path) -> Path:
    last_checkpoint_dir = checkpoint_dir.parent / LAST_CHECKPOINT_LINK
    if last_checkpoint_dir.is_symlink():
        last_checkpoint_dir.unlink()
    relative_target = checkpoint_dir.relative_to(checkpoint_dir.parent)
    last_checkpoint_dir.symlink_to(relative_target)


def prune_checkpoints(
    checkpoints_dir: Path,
    keep_last: int,
    keep_every_n_steps: int = 0,
) -> list[Path]:
    """Remove old numbered checkpoints while retaining recent and milestone checkpoints."""
    if keep_last < 0:
        raise ValueError(f"keep_last must be non-negative, got {keep_last}")
    if keep_every_n_steps < 0:
        raise ValueError(f"keep_every_n_steps must be non-negative, got {keep_every_n_steps}")
    if keep_last == 0:
        return []
    if not checkpoints_dir.exists():
        return []

    numbered = sorted(
        (path for path in checkpoints_dir.iterdir() if path.is_dir() and path.name.isdigit()),
        key=lambda path: int(path.name),
    )
    retained = set(numbered[-keep_last:])
    if keep_every_n_steps > 0:
        retained.update(path for path in numbered if int(path.name) % keep_every_n_steps == 0)

    removed = [path for path in numbered if path not in retained]
    for path in removed:
        shutil.rmtree(path)
    return removed


def save_checkpoint(
    checkpoint_dir: Path,
    step: int,
    cfg: TrainPipelineConfig,
    policy: PreTrainedPolicy,
    optimizer: Optimizer,
    scheduler: LRScheduler | None = None,
    preprocessor: PolicyProcessorPipeline | None = None,
    postprocessor: PolicyProcessorPipeline | None = None,
    num_processes: int | None = None,
    batch_size: int | None = None,
    model_state_dict: dict | None = None,
    optim_state_dict: dict | None = None,
) -> None:
    """This function creates the following directory structure:

    005000/  #  training step at checkpoint
    ├── pretrained_model/
    │   ├── config.json  # policy config
    │   ├── model.safetensors  # policy weights
    │   ├── train_config.json  # train config
    │   ├── processor.json  # processor config (if preprocessor provided)
    │   └── step_*.safetensors  # processor state files (if any)
    └── training_state/
        ├── optimizer_param_groups.json  #  optimizer param groups
        ├── optimizer_state.safetensors  # optimizer state
        ├── rng_state.safetensors  # rng states
        ├── scheduler_state.json  # scheduler state
        └── training_step.json  # training step

    Args:
        cfg (TrainPipelineConfig): The training config used for this run.
        step (int): The training step at that checkpoint.
        policy (PreTrainedPolicy): The policy to save.
        optimizer (Optimizer | None, optional): The optimizer to save the state from. Defaults to None.
        scheduler (LRScheduler | None, optional): The scheduler to save the state from. Defaults to None.
        preprocessor: The preprocessor/pipeline to save. Defaults to None.
        postprocessor: The postprocessor/pipeline to save. Defaults to None.
        num_processes (int | None, optional): Distributed world size to record for sample-exact
            resume. Defaults to None (not recorded).
        batch_size (int | None, optional): Per-process batch size to record for sample-exact
            resume. Defaults to None (not recorded).
        model_state_dict: Pre-gathered full (unsharded) model state dict. Required under FSDP,
            where `policy.state_dict()` would return sharded tensors; the caller gathers it via a
            cross-rank collective and passes it here so rank 0 can write it directly. It holds
            FSDP's fp32 master weights and is saved as-is (the loader casts to the policy dtype on
            read). When None (DDP / single-GPU), the model is saved the normal way. Defaults to None.
        optim_state_dict: Pre-gathered full (unsharded) optimizer state dict. Required under FSDP
            (gathered alongside `model_state_dict` via `gather_fsdp_state_dicts`); saved in the same
            safetensors format as the single-GPU path. When None, `optimizer.state_dict()` is used.
            Defaults to None.
    """
    pretrained_dir = checkpoint_dir / PRETRAINED_MODEL_DIR
    policy_cfg = policy.config
    # A fresh-optimizer fork loaded from a trained PEFT checkpoint can have
    # cfg.peft=None even though the instantiated policy is still PEFT.  The
    # policy config is authoritative for checkpoint serialization; otherwise
    # only adapter files are emitted and config/deployment metadata are lost.
    policy_uses_peft = cfg.peft is not None or (
        isinstance(policy_cfg, PI05Config) and policy_cfg.use_peft
    )
    portable_artifacts = (
        policy_uses_peft
        and isinstance(policy_cfg, PI05Config)
        and policy_cfg.policy_base_artifact_id is not None
    )
    embed_mem_vit_base = (
        policy_uses_peft
        and isinstance(policy_cfg, PI05Config)
        and policy_cfg.mem_vit_enabled
        and (not portable_artifacts or policy_cfg.mem_vit_finetune_mode == "full")
    )
    if policy_uses_peft and model_state_dict is not None:
        with _peft_modules_to_save_from_state_dict(policy):
            policy.save_pretrained(pretrained_dir, state_dict=model_state_dict)
    else:
        policy.save_pretrained(pretrained_dir, state_dict=model_state_dict)
    if embed_mem_vit_base:
        appended = _append_peft_base_weights(
            pretrained_dir,
            model_state_dict if model_state_dict is not None else policy.state_dict(),
            key_fragment=".vision_tower.",
        )
        if appended == 0:
            raise RuntimeError("MEM-ViT checkpoint export found no vision tower tensors")
        policy_cfg.mem_vit_base_weights_embedded = True
        policy_cfg.mem_vit_embedded_tensor_count = appended
        if isinstance(cfg.policy, PI05Config):
            cfg.policy.mem_vit_base_weights_embedded = True
            cfg.policy.mem_vit_embedded_tensor_count = appended
        logging.info("Stored %d MEM-ViT base tensors in the PEFT checkpoint", appended)
    if cfg.resume_ee_reference_only:
        # The migration is consumed once. Automatic recovery of this newly
        # trained checkpoint is an ordinary resume, not another migration.
        cfg = copy.copy(cfg)
        cfg.resume_ee_reference_only = False
        cfg.resume_with_updated_training_objective = False
    cfg.save_pretrained(pretrained_dir)
    migration = cfg.ee_reference_migration
    if migration is not None:
        if step <= migration["source_step"]:
            raise ValueError("A migrated checkpoint must include a completed new optimizer step")
        write_json(migration, pretrained_dir / "ee_reference_migration.json")
    if policy_uses_peft:
        # When using PEFT, policy.save_pretrained will only write the adapter weights + config, not the
        # policy config which we need for loading the model. In this case we'll write it ourselves.
        policy.config.save_pretrained(pretrained_dir)
    if portable_artifacts:
        if policy_cfg.policy_tokenizer_artifact_id is None:
            raise ValueError("Portable PI0.5 checkpoint export requires a tokenizer artifact identity")
        if policy_cfg.mem_vit_enabled and policy_cfg.mem_vit_artifact_id is None:
            raise ValueError("Portable MEM checkpoint export requires a MEM-ViT artifact identity")
        if policy_cfg.mem_vit_finetune_mode != "full":
            policy_cfg.mem_vit_base_weights_embedded = False
            policy_cfg.mem_vit_embedded_tensor_count = 0
            if isinstance(cfg.policy, PI05Config):
                cfg.policy.mem_vit_base_weights_embedded = False
                cfg.policy.mem_vit_embedded_tensor_count = 0
        # Re-save after finalizing the portable representation.
        cfg.save_pretrained(pretrained_dir)
        policy_cfg.save_pretrained(pretrained_dir)
        write_manifest(
            pretrained_dir,
            policy_artifact_id=policy_cfg.policy_base_artifact_id,
            policy_sha256=policy_cfg.policy_base_sha256,
            mem_vit_artifact_id=policy_cfg.mem_vit_artifact_id,
            mem_vit_sha256=policy_cfg.mem_vit_sha256,
            tokenizer_artifact_id=policy_cfg.policy_tokenizer_artifact_id,
            tokenizer_sha256=policy_cfg.policy_tokenizer_sha256,
        )
    if preprocessor is not None:
        preprocessor.save_pretrained(pretrained_dir)
    if postprocessor is not None:
        postprocessor.save_pretrained(pretrained_dir)
    if portable_artifacts:
        _replace_saved_artifact_paths(pretrained_dir, policy_cfg)
    save_training_state(
        checkpoint_dir,
        step,
        optimizer,
        scheduler,
        num_processes=num_processes,
        batch_size=batch_size,
        optim_state_dict=optim_state_dict,
    )


def save_training_state(
    checkpoint_dir: Path,
    train_step: int,
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    num_processes: int | None = None,
    batch_size: int | None = None,
    optim_state_dict: dict | None = None,
) -> None:
    """
    Saves the training step, optimizer state, scheduler state, and rng state.

    Args:
        save_dir (Path): The directory to save artifacts to.
        train_step (int): Current training step.
        optimizer (Optimizer | None, optional): The optimizer from which to save the state_dict.
            Defaults to None.
        scheduler (LRScheduler | None, optional): The scheduler from which to save the state_dict.
            Defaults to None.
        num_processes (int | None, optional): Distributed world size to record. Defaults to None.
        batch_size (int | None, optional): Per-process batch size to record. Defaults to None.
        optim_state_dict: Pre-gathered full optimizer state dict (for FSDP). Saved instead of
            `optimizer.state_dict()` when provided. Defaults to None.
    """
    save_dir = checkpoint_dir / TRAINING_STATE_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    save_training_step(train_step, save_dir, num_processes=num_processes, batch_size=batch_size)
    save_rng_state(save_dir)
    if optimizer is not None:
        save_optimizer_state(optimizer, save_dir, optim_state_dict=optim_state_dict)
    if scheduler is not None:
        save_scheduler_state(scheduler, save_dir)


def load_training_state(
    checkpoint_dir: Path, optimizer: Optimizer, scheduler: LRScheduler | None, load_optimizer: bool = True
) -> tuple[int, Optimizer, LRScheduler | None]:
    """
    Loads the training step, optimizer state, scheduler state, and rng state.
    This is used to resume a training run.

    Args:
        checkpoint_dir (Path): The checkpoint directory. Should contain a 'training_state' dir.
        optimizer (Optimizer): The optimizer to load the state_dict to.
        scheduler (LRScheduler | None): The scheduler to load the state_dict to (can be None).
        load_optimizer (bool, optional): Whether to load the optimizer state from disk. Defaults to
            True. Set to False under FSDP, where the sharded optimizer state must be loaded after
            `accelerator.prepare()` via `load_fsdp_optimizer_state` (the optimizer is returned
            untouched here).

    Raises:
        NotADirectoryError: If 'checkpoint_dir' doesn't contain a 'training_state' dir

    Returns:
        tuple[int, Optimizer, LRScheduler | None]: training step, optimizer and scheduler with their
            state_dict loaded.
    """
    training_state_dir = checkpoint_dir / TRAINING_STATE_DIR
    if not training_state_dir.is_dir():
        raise NotADirectoryError(training_state_dir)

    load_rng_state(training_state_dir)
    step = load_training_step(training_state_dir)
    if load_optimizer:
        optimizer = load_optimizer_state(optimizer, training_state_dir)
    if scheduler is not None:
        scheduler = load_scheduler_state(scheduler, training_state_dir)

    return step, optimizer, scheduler


def gather_fsdp_state_dicts(model, optimizer) -> tuple[dict, dict]:
    """Gather the full (unsharded) model and optimizer state dicts under FSDP.

    `model.state_dict()` and `FSDP.optim_state_dict(...)` are cross-rank collectives, so this must be
    called on *every* rank with the prepared (FSDP-wrapped) `model` and `optimizer`. With
    `rank0_only=True` and `offload_to_cpu=True`, every rank runs the all-gather but only rank 0
    materializes the full dicts (the others get empty dicts) and they are kept on CPU to bound GPU
    memory. The returned optimizer state dict is keyed by parameter FQNs and is world-size
    independent; `load_fsdp_optimizer_state` reshards it on resume.

    Returns:
        (model_state_dict, optim_state_dict): full dicts on rank 0, empty dicts on other ranks.
    """
    from torch.distributed.fsdp import (
        FullOptimStateDictConfig,
        FullStateDictConfig,
        FullyShardedDataParallel as FSDP,  # noqa F401
        StateDictType,
    )

    state_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    optim_cfg = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, state_cfg, optim_cfg):
        model_state_dict = model.state_dict()
        optim_state_dict = FSDP.optim_state_dict(model, optimizer)
    return model_state_dict, optim_state_dict


def load_fsdp_optimizer_state(model, optimizer, checkpoint_dir: Path) -> None:
    """Load the FSDP optimizer state (saved as safetensors) and reshard it into the optimizer.

    This is a cross-rank collective and must be called on every rank *after* `accelerator.prepare()`
    with the prepared (FSDP-wrapped) `model` and `optimizer`. The saved state is the full,
    world-size-independent optimizer state (keyed by parameter FQNs); `FSDP.optim_state_dict_to_load`
    reshards it to the current FSDP topology, so resume on a different number of GPUs works.
    """
    from torch.distributed.fsdp import (
        FullOptimStateDictConfig,
        FullStateDictConfig,
        FullyShardedDataParallel as FSDP,  # noqa F401
        StateDictType,
    )

    # Every rank reads the same full state from the (shared) checkpoint dir, so rank0_only=False.
    full_osd = load_optimizer_state_dict(checkpoint_dir / TRAINING_STATE_DIR)
    state_cfg = FullStateDictConfig(rank0_only=False)
    optim_cfg = FullOptimStateDictConfig(rank0_only=False)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, state_cfg, optim_cfg):
        sharded_osd = FSDP.optim_state_dict_to_load(model=model, optim=optimizer, optim_state_dict=full_osd)
    optimizer.load_state_dict(sharded_osd)


def push_checkpoint_to_hub(
    checkpoint_dir: Path,
    repo_id: str,
    *,
    private: bool | None = None,
) -> None:
    """Upload a saved checkpoint directory to the Hub under checkpoints/<name>/.

    Called once per save step when save_checkpoint_to_hub is enabled, so a
    timed-out or crashed run still leaves recoverable checkpoints on the Hub.
    The model repo is created idempotently, and the commit is tagged with the
    checkpoint step so a checkpoint can be recovered with
    --policy.pretrained_revision=<step> instead of a commit sha.
    """
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    commit = api.upload_folder(
        folder_path=str(checkpoint_dir),
        repo_id=repo_id,
        repo_type="model",
        path_in_repo=f"checkpoints/{checkpoint_dir.name}",
        commit_message=f"checkpoint {checkpoint_dir.name}",
    )
    api.create_tag(
        repo_id=repo_id,
        tag=checkpoint_dir.name,
        revision=commit.oid,
        repo_type="model",
        exist_ok=True,
    )


def resolve_resume_checkpoint(repo_id: str, output_dir: Path) -> Path:
    """Download the latest checkpoint of a Hub training repo into a local run dir.

    The symmetric counterpart to `push_checkpoint_to_hub`: given a model repo holding
    `checkpoints/<step>/{pretrained_model,training_state}` subtrees, download the highest-numbered step
    into `output_dir/checkpoints/<step>/`, recreate the local `last` symlink, and return that local
    checkpoint dir. Used to resume training from the Hub on a machine (or HF Jobs pod) that does not
    have the original local run dir.
    """
    latest = find_latest_hub_checkpoint(repo_id)
    if latest is None:
        raise FileNotFoundError(
            f"No checkpoint found in '{repo_id}' under '{CHECKPOINTS_DIR}/'. "
            "Was the run trained with --save_checkpoint_to_hub?"
        )
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        allow_patterns=f"{latest}/*",
        local_dir=str(output_dir),
    )
    checkpoint_dir = output_dir / latest
    update_last_checkpoint(checkpoint_dir)
    return checkpoint_dir
