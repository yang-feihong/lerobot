#!/usr/bin/env bash
set -euo pipefail

plan_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${plan_dir}/.." && pwd)"
env_file="${ENV_FILE:-${plan_dir}/.env}"
semantic_presets_file="${SEMANTIC_TRAINING_PRESETS:-${plan_dir}/semantic_training_presets.json}"
training_jobs_file="${TRAINING_JOBS_FILE:-${plan_dir}/training_jobs.json}"
artifacts_lock="${ARTIFACTS_LOCK_FILE:-${plan_dir}/artifacts.lock}"
[[ -f "${env_file}" ]] || { echo "Missing ${env_file}" >&2; exit 1; }
[[ -f "${semantic_presets_file}" ]] || { echo "Missing ${semantic_presets_file}" >&2; exit 1; }
[[ -f "${training_jobs_file}" ]] || { echo "Missing ${training_jobs_file}" >&2; exit 1; }
[[ -f "${artifacts_lock}" ]] || { echo "Missing ${artifacts_lock}" >&2; exit 1; }
set -a
# shellcheck disable=SC1090
source "${env_file}"
# shellcheck disable=SC1090
source "${artifacts_lock}"
set +a

required=(
  VLA_STORAGE_ROOT BASE_POLICY
  MEM_VIT_CHECKPOINT OUTPUT_ROOT WANDB_PROJECT TRAIN_STEPS GLOBAL_BATCH_SIZE
  BATCH_SIZE_PER_GPU EVAL_STEPS PHYSICAL_EVAL_SAMPLES SAVE_FREQ
  KEEP_LAST_CHECKPOINTS KEEP_CHECKPOINT_EVERY_N_STEPS
  B2_ACTION_REPRESENTATION Z1_ACTION_REPRESENTATION ACTION_SEMANTICS_PROFILE
  ACTION_LOSS_SCHEMA ACTION_CONTINUOUS_GROUP_WEIGHT ACTION_DISCRETE_GROUP_WEIGHT
  PREDICT_TASK_COMPLETE PREDICT_TASK_BLOCKED
)
for name in "${required[@]}"; do
  [[ -n "${!name:-}" ]] || { echo "Missing ${name} in ${env_file}" >&2; exit 2; }
done
[[ "${ACTION_SEMANTICS_PROFILE}" == "joint_control_arm_mode_v2" ]] || {
  echo "This training plan requires joint_control_arm_mode_v2 (mechanical-arm three-state output)." >&2
  exit 2
}
[[ "${PREDICT_TASK_COMPLETE}" == "true" ]] || {
  echo "This training plan requires PREDICT_TASK_COMPLETE=true." >&2
  exit 2
}

usage() {
  cat <<'EOF'
Usage:
  training_plan/launch.sh describe TASK_ID
  training_plan/launch.sh start TASK_ID GPU_ID [PORT]
  training_plan/launch.sh dry-run TASK_ID GPU_ID [PORT]
  training_plan/launch.sh resume TASK_ID GPU_ID CHECKPOINT [PORT]
  training_plan/launch.sh resume-dry-run TASK_ID GPU_ID CHECKPOINT [PORT]
  training_plan/launch.sh fork TASK_ID GPU_ID CHECKPOINT [PORT]
  training_plan/launch.sh fork-dry-run TASK_ID GPU_ID CHECKPOINT [PORT]

TASK_ID values are defined in training_plan/training_jobs.json:
EOF
  python3 "${plan_dir}/semantic_plan.py" \
    --presets "${semantic_presets_file}" --jobs "${training_jobs_file}" list | sed 's/^/  /'
}

task_id="${2:-}"
[[ -n "${task_id}" ]] || { usage >&2; exit 2; }
mapfile -t semantic_task_spec < <(
  python3 "${plan_dir}/semantic_plan.py" \
    --presets "${semantic_presets_file}" --jobs "${training_jobs_file}" resolve "${task_id}"
)
[[ "${#semantic_task_spec[@]}" -eq 18 ]] || {
  echo "Failed to resolve semantic task ${task_id} from ${training_jobs_file}" >&2
  exit 2
}
dataset_family="${semantic_task_spec[0]}"
memory_mode="${semantic_task_spec[1]}"
export LEROBOT_TRAINING_PROFILE="${plan_dir}/training_profile.json"
semantic_phases="${semantic_task_spec[2]}"
semantic_phase_weights="${semantic_task_spec[3]}"
semantic_state_instruction_matrix="${semantic_task_spec[4]}"
configured_node="${semantic_task_spec[5]}"
configured_gpu_ids="${semantic_task_spec[6]}"
configured_port="${semantic_task_spec[7]}"
task_train_steps="${semantic_task_spec[8]}"
semantic_views_file="${semantic_task_spec[9]:-semantic_views.json}"
allow_resume_semantic_adoption="${semantic_task_spec[10]}"
allow_resume_artifact_adoption="${semantic_task_spec[12]}"
allow_resume_instruction_extension="${semantic_task_spec[13]}"
effective_train_steps="${task_train_steps:-${TRAIN_STEPS}}"
semantic_source_weights='{}'
semantic_domain_weights="${semantic_task_spec[14]}"
semantic_instruction_domain_weights="${semantic_task_spec[15]}"
semantic_task_namespaces="${semantic_task_spec[16]}"
semantic_task_source_groups="${semantic_task_spec[17]}"

# Ordinary resume keeps the saved policy, even when an old plan omitted weights.
# A fork is required to adopt the new automatic policy on an existing run.
if [[ ( "${1:-}" == resume || "${1:-}" == resume-dry-run ) && "${semantic_domain_weights}" == null ]]; then
  semantic_domain_weights="$(python3 - "${4:?Resume requires a checkpoint}/pretrained_model/train_config.json" <<'PY_DOMAINS'
import json, sys
print(json.dumps(json.load(open(sys.argv[1]))['dataset'].get('semantic_domain_weights', {})))
PY_DOMAINS
)"
fi

dataset_resolve_args=(--jobs "${training_jobs_file}" --presets "${semantic_presets_file}"
  --task "${task_id}" --datasets-root "${VLA_STORAGE_ROOT}/datasets/b2_z1" --format-lines)
if [[ "${1:-}" == resume || "${1:-}" == resume-dry-run ]]; then
  dataset_resolve_args+=(--checkpoint "${4:?Resume requires a checkpoint}")
fi
mapfile -t dataset_release_spec < <(python3 "${plan_dir}/resolve_dataset.py" "${dataset_resolve_args[@]}")
[[ ${#dataset_release_spec[@]} -eq 3 ]] || {
  echo "No accepted training release for ${task_id}; run training_plan/prepare_dataset.sh first." >&2
  exit 2
}
dataset_root="${dataset_release_spec[0]}"
semantic_views_path="${dataset_release_spec[1]}"
dataset_artifact_id="${dataset_release_spec[2]}"

memory_args=()
case "${memory_mode}" in
  standard)
    memory_args+=(--enable-mem=false --state-action-encoding=text)
    ;;
  mem_vit)
    memory_args+=(
      --enable-mem=true --state-action-encoding=text
      --mem-random-min-num-frames=1 --mem-random-max-num-frames=1
      --mem-random-interval-sampling=false
    )
    ;;
  image_mem)
    memory_args+=(
      --enable-mem=true --state-action-encoding=text
      --mem-random-min-num-frames="${MEM_RANDOM_MIN_NUM_FRAMES}"
      --mem-random-max-num-frames="${MEM_RANDOM_MAX_NUM_FRAMES}"
      --mem-frame-interval-seconds="${MEM_FRAME_INTERVAL_SECONDS}"
      --mem-random-interval-sampling="${MEM_RANDOM_INTERVAL_SAMPLING}"
      --mem-global-interval-std-seconds="${MEM_GLOBAL_INTERVAL_STD_SECONDS}"
      --mem-local-interval-std-seconds="${MEM_LOCAL_INTERVAL_STD_SECONDS}"
      --mem-min-interval-seconds="${MEM_MIN_INTERVAL_SECONDS}"
      --mem-max-interval-seconds="${MEM_MAX_INTERVAL_SECONDS}"
    )
    ;;
  full_mem)
    memory_args+=(
      --enable-mem=true --state-action-encoding=continuous
      --mem-random-min-num-frames="${MEM_RANDOM_MIN_NUM_FRAMES}"
      --mem-random-max-num-frames="${MEM_RANDOM_MAX_NUM_FRAMES}"
      --mem-frame-interval-seconds="${MEM_FRAME_INTERVAL_SECONDS}"
      --mem-random-interval-sampling="${MEM_RANDOM_INTERVAL_SAMPLING}"
      --mem-global-interval-std-seconds="${MEM_GLOBAL_INTERVAL_STD_SECONDS}"
      --mem-local-interval-std-seconds="${MEM_LOCAL_INTERVAL_STD_SECONDS}"
      --mem-min-interval-seconds="${MEM_MIN_INTERVAL_SECONDS}"
      --mem-max-interval-seconds="${MEM_MAX_INTERVAL_SECONDS}"
    )
    ;;
esac

command="${1:-}"
gpu_id="${3:-${configured_gpu_ids}}"
if [[ "${command}" == resume || "${command}" == resume-dry-run || "${command}" == fork || "${command}" == fork-dry-run ]]; then
  port="${5:-${configured_port}}"
else
  port="${4:-${configured_port}}"
fi
[[ "${gpu_id}" == "${configured_gpu_ids}" ]] || {
  echo "Task ${task_id} requires GPUs ${configured_gpu_ids}, got ${gpu_id}." >&2
  exit 2
}
[[ "${port}" == "${configured_port}" ]] || {
  echo "Task ${task_id} requires DDP port ${configured_port}, got ${port}." >&2
  exit 2
}
common_args=(
  --gpu-id="${gpu_id}" --main-process-port="${port}"
  --job-suffix="training_job_${task_id}_arm_mode_complete"
  --dataset-root="${dataset_root}"
  --dataset-repo-id="local/b2_z1_vla_${dataset_family}_training"
  --semantic-views-path="${semantic_views_path}"
  --semantic-state-instruction-matrix="${semantic_state_instruction_matrix}"
  --semantic-phases="${semantic_phases}"
  --semantic-phase-weights="${semantic_phase_weights}"
  --semantic-source-weights="${semantic_source_weights}"
  --semantic-task-namespaces="${semantic_task_namespaces}"
  --semantic-task-source-groups="${semantic_task_source_groups}"
  --semantic-domain-weights="${semantic_domain_weights}"
  --semantic-instruction-domain-weights="${semantic_instruction_domain_weights}"
  --random-semantic-view=true
  --base-policy="${BASE_POLICY}"
  --mem-vit-checkpoint="${MEM_VIT_CHECKPOINT}"
  --policy-base-artifact-id="${BASE_POLICY_ARTIFACT_ID}"
  --policy-base-sha256="${BASE_POLICY_SHA256}"
  --mem-vit-artifact-id="${MEM_VIT_ARTIFACT_ID}"
  --mem-vit-sha256="${MEM_VIT_SHA256}"
  --policy-tokenizer-artifact-id="${POLICY_TOKENIZER_ARTIFACT_ID}"
  --policy-tokenizer-sha256="${POLICY_TOKENIZER_SHA256}"
  --steps="${effective_train_steps}"
  --batch-size-per-gpu="${BATCH_SIZE_PER_GPU}"
  --global-batch-size="${GLOBAL_BATCH_SIZE}"
  --eval-steps="${EVAL_STEPS}"
  --physical-eval-samples="${PHYSICAL_EVAL_SAMPLES}"
  --save-freq="${SAVE_FREQ}"
  --keep-last-checkpoints="${KEEP_LAST_CHECKPOINTS}"
  --keep-checkpoint-every-n-steps="${KEEP_CHECKPOINT_EVERY_N_STEPS}"
  --b2-action-representation="${B2_ACTION_REPRESENTATION}"
  --model-ee-frame="${MODEL_EE_FRAME:-}"
  --z1-action-representation="${Z1_ACTION_REPRESENTATION}"
  --ee-supervision-source="${EE_SUPERVISION_SOURCE:-recorded_action}"
  --ee-delta-reference="${EE_DELTA_REFERENCE:-previous_command}"
  --ee-reference-fallback="${EE_REFERENCE_FALLBACK:-supervision_mount_v1}"
  --action-semantics-profile="${ACTION_SEMANTICS_PROFILE}"
  --action-loss-schema="${ACTION_LOSS_SCHEMA}"
  --action-continuous-group-weight="${ACTION_CONTINUOUS_GROUP_WEIGHT}"
  --action-discrete-group-weight="${ACTION_DISCRETE_GROUP_WEIGHT}"
  --predict-task-complete="${PREDICT_TASK_COMPLETE}"
  --predict-task-blocked="${PREDICT_TASK_BLOCKED}"
  --action-history-enabled="${ACTION_HISTORY_ENABLED:-false}"
  --ee-reference-input-mode="${EE_REFERENCE_INPUT_MODE:-ee_reference_only_v1}"
  --action-history-feature-names="${ACTION_HISTORY_FEATURE_NAMES:-null}"
  --action-history-ee-semantics="${ACTION_HISTORY_EE_SEMANTICS:-null}"
  --max-action-history-dim="${MAX_ACTION_HISTORY_DIM:-32}"
  --history-pause-max-steps="${HISTORY_PAUSE_MAX_STEPS:-0}"
  --image-frame-mask-probability="${IMAGE_FRAME_MASK_PROBABILITY:-0}"
  --motion-balanced-sampling=false
  --static-horizon-sampling=true
  --interior-static-weight="${INTERIOR_STATIC_WEIGHT}"
  --terminal-static-weight="${TERMINAL_STATIC_WEIGHT}"
  --wandb-project="${WANDB_PROJECT}"
  --wandb-mode="${WANDB_MODE:-online}"
  --output-root="${OUTPUT_ROOT}"
  "${memory_args[@]}"
)
mapfile -t initialization_spec < <(python3 - "${training_jobs_file}" "${task_id}" <<'PY_INIT'
import json, sys
task = json.load(open(sys.argv[1]))["jobs"][sys.argv[2]]
print(task.get("model_init_checkpoint", ""))
print(task.get("reset_preset_sidecar", ""))
print(task.get("reset_preset_unknown_target_policy", ""))
print(task.get("initialization_stats_path", ""))
PY_INIT
)
if [[ "${command}" == start || "${command}" == dry-run ]]; then
  [[ -z "${initialization_spec[0]}" ]] || common_args+=(--model-init-checkpoint="${initialization_spec[0]}")
  [[ -z "${initialization_spec[1]}" ]] || common_args+=(--reset-preset-sidecar="${initialization_spec[1]}")
  [[ -z "${initialization_spec[2]}" ]] || common_args+=(--reset-preset-unknown-target-policy="${initialization_spec[2]}")
  [[ -z "${initialization_spec[3]}" ]] || common_args+=(--initialization-stats-path="${initialization_spec[3]}")
fi

describe() {
  printf 'dataset_artifact_id=%s\n' "${dataset_artifact_id}"
  printf 'task_id=%s\ndataset=%s\nmemory=%s\nnode=%s\ntrain_steps=%s\narm_mode=true\ntask_complete=%s\ntask_blocked=%s\ngpus=%s\n' \
    "${task_id}" "${dataset_root}" "${memory_mode}" \
    "${configured_node}" "${effective_train_steps}" "${PREDICT_TASK_COMPLETE}" "${PREDICT_TASK_BLOCKED}" "${gpu_id}"
  semantic_describe_args=(
    --presets "${semantic_presets_file}" --jobs "${training_jobs_file}" describe "${task_id}"
  )
  if [[ -f "${semantic_views_path}" ]]; then
    semantic_describe_args+=(--sidecar "${semantic_views_path}")
  fi
  python3 "${plan_dir}/semantic_plan.py" "${semantic_describe_args[@]}"
}

validate_resume_checkpoint() {
  local checkpoint="$1" relative
  local required=(
    pretrained_model/train_config.json
    pretrained_model/config.json
    training_state/optimizer_state.safetensors
    training_state/optimizer_param_groups.json
    training_state/rng_state.safetensors
    training_state/scheduler_state.json
    training_state/training_step.json
  )
  for relative in "${required[@]}"; do
    [[ -s "${checkpoint}/${relative}" ]] || {
      echo "Incomplete resume checkpoint (missing or empty ${checkpoint}/${relative})." >&2
      return 1
    }
  done
  if [[ ! -s "${checkpoint}/pretrained_model/model.safetensors" && ! -s "${checkpoint}/pretrained_model/adapter_model.safetensors" ]]; then
    echo "Incomplete resume checkpoint (no policy weight file under ${checkpoint}/pretrained_model)." >&2
    return 1
  fi
}

case "${command}" in
  describe) describe ;;
  dry-run)
    describe
    PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}" python3 - "${semantic_views_path}" <<'PY'
import sys
from lerobot.datasets.semantic_views import load_semantic_views
catalog = load_semantic_views(sys.argv[1])
print(f"semantic_runtime_loader_validation=ok episodes={len(catalog.episodes)}")
PY
    exec bash "${repo_root}/train_vla_pi05.sh" "${common_args[@]}" --dry-run=true
    ;;
  start)
    [[ -d "${dataset_root}" ]] || { echo "Missing dataset: ${dataset_root}" >&2; exit 1; }
    [[ -f "${semantic_views_path}" ]] || { echo "Missing semantic views: ${semantic_views_path}" >&2; exit 1; }
    [[ -d "${BASE_POLICY}" ]] || { echo "Missing base policy: ${BASE_POLICY}" >&2; exit 1; }
    if [[ "${memory_mode}" != standard ]]; then
      [[ -f "${MEM_VIT_CHECKPOINT}" ]] || { echo "Missing MEM ViT: ${MEM_VIT_CHECKPOINT}" >&2; exit 1; }
    fi
    describe
    exec bash "${repo_root}/train_vla_pi05.sh" "${common_args[@]}"
    ;;
  resume|resume-dry-run|fork|fork-dry-run)
    checkpoint="${4:-}"
    [[ -n "${checkpoint}" ]] || { echo "Missing checkpoint path." >&2; exit 2; }
    checkpoint="$(readlink -f "${checkpoint}")"
    validate_resume_checkpoint "${checkpoint}"
    resume_config="${checkpoint}/pretrained_model/train_config.json"
    if ! PYTHONPATH="${plan_dir}${PYTHONPATH:+:${PYTHONPATH}}" python3 - "${resume_config}" "${dataset_root}" "${semantic_phases}" "${semantic_phase_weights}" \
      "${semantic_state_instruction_matrix}" "${memory_mode}" \
      "${B2_ACTION_REPRESENTATION}" "${Z1_ACTION_REPRESENTATION}" \
      "${PREDICT_TASK_COMPLETE}" "${PREDICT_TASK_BLOCKED}" "${command}" \
      "${allow_resume_semantic_adoption}" \
      "${MEM_RANDOM_MIN_NUM_FRAMES}" "${MEM_RANDOM_MAX_NUM_FRAMES}" \
      "${MEM_FRAME_INTERVAL_SECONDS}" "${MEM_RANDOM_INTERVAL_SAMPLING}" \
      "${MEM_GLOBAL_INTERVAL_STD_SECONDS}" "${MEM_LOCAL_INTERVAL_STD_SECONDS}" \
      "${MEM_MIN_INTERVAL_SECONDS}" "${MEM_MAX_INTERVAL_SECONDS}" \
      "${allow_resume_artifact_adoption}" \
      "${BASE_POLICY_ARTIFACT_ID}" "${BASE_POLICY_SHA256}" \
      "${MEM_VIT_ARTIFACT_ID}" "${MEM_VIT_SHA256}" \
      "${POLICY_TOKENIZER_ARTIFACT_ID}" "${POLICY_TOKENIZER_SHA256}" \
      "${allow_resume_instruction_extension}" "${semantic_domain_weights}" "${semantic_instruction_domain_weights}" "${semantic_task_namespaces}" "${semantic_task_source_groups}" <<'PY'
import json
import sys

from semantic_plan import is_instruction_matrix_extension
from dataset_release import same_release_root

with open(sys.argv[1], encoding="utf-8") as stream:
    config = json.load(stream)
run_id = config.get("wandb", {}).get("run_id")
dataset = config.get("dataset", {})
policy = config.get("policy", {})
expected_phases = json.loads(sys.argv[3])
expected_phase_weights = json.loads(sys.argv[4])
expected_state_instruction_matrix = json.loads(sys.argv[5])
expected_encoding = "continuous" if sys.argv[6] == "full_mem" else "text"
saved_matrix = dataset.get("semantic_state_instruction_matrix", {})
fork_mode = sys.argv[11] in {"fork", "fork-dry-run"}
adopt_semantics = sys.argv[12] == "true"
saved_semantics_are_empty = (
    dataset.get("semantic_phases", []) == []
    and dataset.get("semantic_phase_weights", {}) == {}
    and saved_matrix == {}
)
adopt_artifacts = sys.argv[21] == "true"
artifact_fields = (
    "policy_base_artifact_id",
    "policy_base_sha256",
    "mem_vit_artifact_id",
    "mem_vit_sha256",
    "policy_tokenizer_artifact_id",
    "policy_tokenizer_sha256",
)
saved_artifacts = tuple(policy.get(name) for name in artifact_fields)
expected_artifacts = tuple(sys.argv[index] for index in range(22, 28))
artifact_contract_matches = saved_artifacts == expected_artifacts
legacy_artifact_contract_is_empty = all(value in (None, "") for value in saved_artifacts)


def matrix_topology(matrix):
    return {
        state: sorted(instructions)
        for state, instructions in matrix.items()
    } if isinstance(matrix, dict) else None


def memory_matches() -> bool:
    mode = sys.argv[6]
    enabled = bool(policy.get("mem_vit_enabled", False))
    if mode == "standard":
        return not enabled
    if not enabled:
        return False
    if mode == "mem_vit":
        return (
            policy.get("mem_vit_min_num_frames") == 1
            and policy.get("mem_vit_max_num_frames") == 1
            and policy.get("mem_vit_random_interval_sampling") is False
        )
    return (
        policy.get("mem_vit_min_num_frames") == int(sys.argv[13])
        and policy.get("mem_vit_max_num_frames") == int(sys.argv[14])
        and float(policy.get("mem_vit_frame_interval_seconds")) == float(sys.argv[15])
        and policy.get("mem_vit_random_interval_sampling") is (sys.argv[16] == "true")
        and float(policy.get("mem_vit_global_interval_std_seconds")) == float(sys.argv[17])
        and float(policy.get("mem_vit_local_interval_std_seconds")) == float(sys.argv[18])
        and float(policy.get("mem_vit_min_interval_seconds")) == float(sys.argv[19])
        and float(policy.get("mem_vit_max_interval_seconds")) == float(sys.argv[20])
    )


expected = {
    "dataset.semantic_task_source_groups": fork_mode
    or dataset.get("semantic_task_source_groups", {}) == json.loads(sys.argv[32]),
    "dataset.semantic_task_namespaces": fork_mode
    or dataset.get("semantic_task_namespaces", []) == json.loads(sys.argv[31]),
    "dataset.semantic_domain_weights": fork_mode
    or dataset.get("semantic_domain_weights", {}) == json.loads(sys.argv[29]),
    "dataset.semantic_instruction_domain_weights": fork_mode
    or dataset.get("semantic_instruction_domain_weights", {}) == json.loads(sys.argv[30]),
    "wandb.run_id": isinstance(run_id, str) and bool(run_id.strip()),
    "dataset.root": fork_mode
    or same_release_root(dataset.get("root"), sys.argv[2])
    or (adopt_semantics and saved_semantics_are_empty),
    "dataset.semantic_phases": fork_mode or dataset.get("semantic_phases") == expected_phases
    or (adopt_semantics and saved_semantics_are_empty),
    "dataset.semantic_phase_weights": fork_mode or dataset.get("semantic_phase_weights") == expected_phase_weights
    or (adopt_semantics and saved_semantics_are_empty),
    # Changed relation details require the existing explicit objective update;
    # adding instructions additionally requires a reviewed task-level opt-in.
    "dataset.semantic_state_instruction_matrix topology": fork_mode
    or matrix_topology(saved_matrix) == matrix_topology(expected_state_instruction_matrix)
    or (
        sys.argv[28] == "true"
        and is_instruction_matrix_extension(saved_matrix, expected_state_instruction_matrix)
    )
    or (adopt_semantics and saved_semantics_are_empty),
    "policy.state_action_encoding": policy.get("state_action_encoding") == expected_encoding,
    "policy memory configuration": memory_matches(),
    "policy artifact identity contract": artifact_contract_matches
    or (adopt_artifacts and legacy_artifact_contract_is_empty),
    "policy.b2_action_representation": policy.get("b2_action_representation") == sys.argv[7],
    "policy.z1_action_representation": policy.get("z1_action_representation") == sys.argv[8],
    "policy.action_predict_arm_teleop_inactive": policy.get("action_predict_arm_teleop_inactive") is True,
    "policy.action_predict_arm_reset": policy.get("action_predict_arm_reset") is True,
    "policy.action_predict_task_complete": policy.get("action_predict_task_complete") is (sys.argv[9] == "true"),
    "policy.action_predict_task_blocked": policy.get("action_predict_task_blocked") is (sys.argv[10] == "true"),
}
failed = [name for name, valid in expected.items() if not valid]
if failed:
    print("checkpoint configuration mismatch: " + ", ".join(failed), file=sys.stderr)
    raise SystemExit(1)
PY
    then
      echo "Resume checkpoint does not match task ${task_id}: ${resume_config}" >&2
      exit 1
    fi
    describe
    resume_args=(
      --gpu-id="${gpu_id}"
      --main-process-port="${port}"
      --resume-checkpoint="${checkpoint}"
      --resume-with-updated-dataset=true
      --resume-with-updated-training-objective=true
      --steps="${effective_train_steps}"
      --dataset-root="${dataset_root}"
      --dataset-repo-id="local/b2_z1_vla_${dataset_family}_training"
      --semantic-views-path="${semantic_views_path}"
      --semantic-state-instruction-matrix="${semantic_state_instruction_matrix}"
      --semantic-phases="${semantic_phases}"
      --semantic-phase-weights="${semantic_phase_weights}"
      --semantic-source-weights="${semantic_source_weights}"
      --semantic-task-namespaces="${semantic_task_namespaces}"
      --semantic-task-source-groups="${semantic_task_source_groups}"
      --semantic-domain-weights="${semantic_domain_weights}"
      --semantic-instruction-domain-weights="${semantic_instruction_domain_weights}"
      --random-semantic-view=true
      --action-loss-schema="${ACTION_LOSS_SCHEMA}"
      --action-continuous-group-weight="${ACTION_CONTINUOUS_GROUP_WEIGHT}"
      --action-discrete-group-weight="${ACTION_DISCRETE_GROUP_WEIGHT}"
      --policy-base-artifact-id="${BASE_POLICY_ARTIFACT_ID}"
      --policy-base-sha256="${BASE_POLICY_SHA256}"
      --policy-tokenizer-artifact-id="${POLICY_TOKENIZER_ARTIFACT_ID}"
      --policy-tokenizer-sha256="${POLICY_TOKENIZER_SHA256}"
    )
    if [[ "${memory_mode}" != standard ]]; then
      resume_args+=(
        --mem-vit-artifact-id="${MEM_VIT_ARTIFACT_ID}"
        --mem-vit-sha256="${MEM_VIT_SHA256}"
      )
    fi
    if [[ "${command}" == fork || "${command}" == fork-dry-run ]]; then
      fork_name="$(date +%Y%m%d_%H%M%S)_mem_pi05_b2_z1_vla_training_job_${task_id}_arm_mode_complete"
      resume_args+=(--resume-new-run-name="${fork_name}")
      if [[ -n "${EE_SUPERVISION_SOURCE:-}" ]]; then
        resume_args+=(--ee-supervision-source="${EE_SUPERVISION_SOURCE}")
      fi
      [[ -z "${initialization_spec[1]}" ]] || resume_args+=(--reset-preset-sidecar="${initialization_spec[1]}")
      [[ -z "${initialization_spec[2]}" ]] || resume_args+=(--reset-preset-unknown-target-policy="${initialization_spec[2]}")
    fi
    if [[ "${command}" == resume-dry-run || "${command}" == fork-dry-run ]]; then
      resume_args+=(--dry-run=true)
    fi
    exec bash "${repo_root}/train_vla_pi05.sh" "${resume_args[@]}"
    ;;
  *) usage >&2; exit 2 ;;
esac
