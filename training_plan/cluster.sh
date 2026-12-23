#!/usr/bin/env bash
set -euo pipefail

plan_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${plan_dir}/.." && pwd)"
env_file="${ENV_FILE:-${plan_dir}/.env}"
lock_file="${plan_dir}/artifacts.lock"
training_jobs_file="${TRAINING_JOBS_FILE:-${plan_dir}/training_jobs.json}"
[[ -f "${env_file}" ]] || { echo "Missing ${env_file}" >&2; exit 1; }
env_file="$(readlink -f "${env_file}")"
[[ "$(dirname "${env_file}")" == "${plan_dir}" ]] || {
  echo "ENV_FILE must be a maintained environment under ${plan_dir}." >&2
  exit 2
}
training_env_rel="training_plan/$(basename "${env_file}")"
[[ -f "${lock_file}" ]] || { echo "Missing ${lock_file}" >&2; exit 1; }
[[ -f "${training_jobs_file}" ]] || { echo "Missing ${training_jobs_file}" >&2; exit 1; }
training_jobs_file="$(readlink -f "${training_jobs_file}")"
[[ "$(dirname "${training_jobs_file}")" == "${plan_dir}" ]] || {
  echo "TRAINING_JOBS_FILE must be a maintained plan under ${plan_dir}." >&2
  exit 2
}
training_jobs_rel="training_plan/$(basename "${training_jobs_file}")"
set -a
# shellcheck disable=SC1090
source "${env_file}"
# shellcheck disable=SC1090
source "${lock_file}"
set +a

required=(
  CLUSTER_WANDB_PROXY_ENABLED CLUSTER_WANDB_PROXY_LOCAL_PORT CLUSTER_WANDB_PROXY_REMOTE_PORT
  CLUSTER_SSH_CONFIG CLUSTER_SSH_CONTROL_PATH CLUSTER_CONTAINER_NAME CLUSTER_IMAGE_BWLIMIT_KB
  CLUSTER_LOCAL_CHECKPOINT_ROOT CLUSTER_F_MIN_FREE_GIB CLUSTER_F_TARGET_FREE_GIB
  CLUSTER_CU124_IMAGE CLUSTER_CU124_IMAGE_ID
  CLUSTER_CU124_IMAGE_ARCHIVE CLUSTER_F_IMAGE CLUSTER_F_IMAGE_ID
  CLUSTER_F_IMAGE_ARCHIVE BASE_POLICY_SHA256 MEM_VIT_SHA256 POLICY_TOKENIZER_SHA256
  CLUSTER_F_SSH_HOST CLUSTER_F_DATA_ROOT CLUSTER_F_SOURCE_ROOT CLUSTER_F_GPU_COUNT CLUSTER_F_CONTAINER_USER
  CLUSTER_WB1_SSH_HOST CLUSTER_WB1_DATA_ROOT CLUSTER_WB1_SOURCE_ROOT CLUSTER_WB1_GPU_COUNT CLUSTER_WB1_CONTAINER_USER
  CLUSTER_WB2_SSH_HOST CLUSTER_WB2_DATA_ROOT CLUSTER_WB2_SOURCE_ROOT CLUSTER_WB2_GPU_COUNT CLUSTER_WB2_CONTAINER_USER
  CLUSTER_WB3_SSH_HOST CLUSTER_WB3_DATA_ROOT CLUSTER_WB3_SOURCE_ROOT CLUSTER_WB3_GPU_COUNT CLUSTER_WB3_CONTAINER_USER
  CLUSTER_WB4_SSH_HOST CLUSTER_WB4_DATA_ROOT CLUSTER_WB4_SOURCE_ROOT CLUSTER_WB4_GPU_COUNT CLUSTER_WB4_CONTAINER_USER
  CLUSTER_WB5_SSH_HOST CLUSTER_WB5_DATA_ROOT CLUSTER_WB5_SOURCE_ROOT CLUSTER_WB5_GPU_COUNT CLUSTER_WB5_CONTAINER_USER
  CLUSTER_WB6_SSH_HOST CLUSTER_WB6_DATA_ROOT CLUSTER_WB6_SOURCE_ROOT CLUSTER_WB6_GPU_COUNT CLUSTER_WB6_CONTAINER_USER
  CLUSTER_LEROBOT_SSH_HOST CLUSTER_LEROBOT_DATA_ROOT CLUSTER_LEROBOT_MODEL_ROOT
  CLUSTER_LEROBOT_SOURCE_ROOT CLUSTER_LEROBOT_GPU_COUNT CLUSTER_LEROBOT_CONTAINER_USER
)
for name in "${required[@]}"; do
  [[ -n "${!name:-}" ]] || { echo "Missing ${name} in ${env_file}" >&2; exit 2; }
done
[[ -f "${CLUSTER_SSH_CONFIG}" ]] || { echo "Missing SSH config: ${CLUSTER_SSH_CONFIG}" >&2; exit 1; }

nodes=(f wb1 wb2 wb3 wb4 wb5 wb6 lerobot)
semantic_plan_args=(
  python3 "${plan_dir}/semantic_plan.py"
  --presets "${plan_dir}/semantic_training_presets.json"
  --jobs "${training_jobs_file}"
)

node_profile() {
  local node="$1"
  host_model_data=""
  host_hf_cache=""
  case "${node}" in
    f)
      ssh_host="${CLUSTER_F_SSH_HOST}"
      host_data="${CLUSTER_F_DATA_ROOT}"
      host_source="${CLUSTER_F_SOURCE_ROOT}"
      image="${CLUSTER_F_IMAGE}"
      image_id="${CLUSTER_F_IMAGE_ID}"
      image_archive="${CLUSTER_F_IMAGE_ARCHIVE}"
      gpu_count="${CLUSTER_F_GPU_COUNT}"
      container_user="${CLUSTER_F_CONTAINER_USER}"
      host_model_data="${host_data}"
      host_hf_cache="${host_data}/lerobot/cache/huggingface"
      ;;
    wb6)
      ssh_host="${CLUSTER_WB6_SSH_HOST}"
      host_data="${CLUSTER_WB6_DATA_ROOT}"
      host_source="${CLUSTER_WB6_SOURCE_ROOT}"
      image="${CLUSTER_F_IMAGE}"
      image_id="${CLUSTER_F_IMAGE_ID}"
      image_archive="${CLUSTER_F_IMAGE_ARCHIVE}"
      gpu_count="${CLUSTER_WB6_GPU_COUNT}"
      container_user="${CLUSTER_WB6_CONTAINER_USER}"
      host_model_data="${host_data}"
      host_hf_cache="${host_data}/lerobot/cache/huggingface"
      ;;
    wb1|wb2|wb3|wb4|wb5)
      local prefix="CLUSTER_${node^^}"
      local ssh_var="${prefix}_SSH_HOST" data_var="${prefix}_DATA_ROOT"
      local source_var="${prefix}_SOURCE_ROOT" gpu_var="${prefix}_GPU_COUNT"
      local user_var="${prefix}_CONTAINER_USER"
      ssh_host="${!ssh_var}"
      host_data="${!data_var}"
      host_source="${!source_var}"
      image="${CLUSTER_CU124_IMAGE}"
      image_id="${CLUSTER_CU124_IMAGE_ID}"
      image_archive="${CLUSTER_CU124_IMAGE_ARCHIVE}"
      gpu_count="${!gpu_var}"
      container_user="${!user_var}"
      host_model_data="${host_data}"
      host_hf_cache="${host_data}/lerobot/cache/huggingface"
      ;;
    lerobot)
      ssh_host="${CLUSTER_LEROBOT_SSH_HOST}"
      host_data="${CLUSTER_LEROBOT_DATA_ROOT}"
      host_model_data="${CLUSTER_LEROBOT_MODEL_ROOT}"
      host_hf_cache="${host_model_data}/lerobot/cache/huggingface"
      host_source="${CLUSTER_LEROBOT_SOURCE_ROOT}"
      image="${CLUSTER_CU124_IMAGE}"
      image_id="${CLUSTER_CU124_IMAGE_ID}"
      image_archive="${CLUSTER_CU124_IMAGE_ARCHIVE}"
      gpu_count="${CLUSTER_LEROBOT_GPU_COUNT}"
      container_user="${CLUSTER_LEROBOT_CONTAINER_USER}"
      ;;
    *) echo "Unknown node: ${node}" >&2; exit 2 ;;
  esac
}

node_tasks() {
  "${semantic_plan_args[@]}" assignments | awk -F '\t' -v node="$1" '$2 == node {print $1}'
}

plan_nodes() {
  "${semantic_plan_args[@]}" assignments | awk -F '\t' '!seen[$2]++ {print $2}'
}

selected_plan_nodes() {
  local selected="${1:-all}"
  if [[ "${selected}" == all ]]; then
    plan_nodes
    return
  fi
  node_profile "${selected}" >/dev/null
  [[ -n "$(node_tasks "${selected}")" ]] || {
    echo "Node ${selected} has no task in the current plan." >&2
    return 1
  }
  printf '%s\n' "${selected}"
}

task_resources() {
  local wanted="$1"
  "${semantic_plan_args[@]}" assignments | \
    awk -F '\t' -v task="${wanted}" '$1 == task {print $3, $4; found=1} END {exit !found}'
}

task_node() {
  local wanted="$1"
  "${semantic_plan_args[@]}" assignments | \
    awk -F '\t' -v task="${wanted}" '$1 == task {print $2; found=1} END {exit !found}'
}

task_target_steps() {
  local wanted="$1" configured
  configured="$("${semantic_plan_args[@]}" resolve "${wanted}" | sed -n '9p')"
  printf '%s\n' "${configured:-${TRAIN_STEPS}}"
}

task_memory_mode() {
  "${semantic_plan_args[@]}" resolve "$1" | sed -n '2p'
}

task_dataset_family() {
  "${semantic_plan_args[@]}" resolve "$1" | sed -n '1p'
}

task_run_dir_name() {
  "${semantic_plan_args[@]}" resolve "$1" | sed -n '12p'
}

validate_plan_resources() {
  local task node gpu_csv port gpu
  local -A occupied=() ports=()
  while IFS=$'\t' read -r task node gpu_csv port; do
    node_profile "${node}"
    IFS=',' read -r -a gpu_ids <<<"${gpu_csv}"
    [[ "${#gpu_ids[@]}" -ge 1 ]] || {
      echo "${task}: expected at least one GPU, got ${gpu_csv}" >&2
      return 1
    }
    for gpu in "${gpu_ids[@]}"; do
      (( gpu < gpu_count )) || {
        echo "${task}: GPU ${gpu} is outside ${node}'s ${gpu_count}-GPU range" >&2
        return 1
      }
      [[ -z "${occupied[${node}:${gpu}]:-}" ]] || {
        echo "${task}: GPU ${node}:${gpu} overlaps ${occupied[${node}:${gpu}]}" >&2
        return 1
      }
      occupied["${node}:${gpu}"]="${task}"
    done
    [[ -z "${ports[${node}:${port}]:-}" ]] || {
      echo "${task}: DDP port ${node}:${port} overlaps ${ports[${node}:${port}]}" >&2
      return 1
    }
    ports["${node}:${port}"]="${task}"
  done < <("${semantic_plan_args[@]}" assignments)
}

ssh_node() {
  local node="$1"; shift
  node_profile "${node}"
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
    ssh -n -F "${CLUSTER_SSH_CONFIG}" \
      -o ControlMaster=auto -o ControlPersist=120 -o "ControlPath=${CLUSTER_SSH_CONTROL_PATH}" \
      "${ssh_host}" "$@"
}

ensure_wandb_proxy() {
  local node="$1" required="${2:-false}"
  node_profile "${node}"
  [[ "${CLUSTER_WANDB_PROXY_ENABLED}" == true || "${CLUSTER_WANDB_PROXY_ENABLED}" == false ]] || {
    echo 'CLUSTER_WANDB_PROXY_ENABLED must be true or false' >&2; return 2;
  }
  [[ "${CLUSTER_WANDB_PROXY_ENABLED}" == true ]] || return 0
  if ! python3 "${plan_dir}/wandb_proxy.py" --ssh-config "${CLUSTER_SSH_CONFIG}" \
    --host "${ssh_host}" --local-port "${CLUSTER_WANDB_PROXY_LOCAL_PORT}" \
    --remote-port "${CLUSTER_WANDB_PROXY_REMOTE_PORT}"; then
    [[ "${required}" != true ]] || return 1
    echo "W&B network unavailable: continue training with local records; backfill will retry." >&2
  fi
}

snapshot_file_list() {
  {
    git -C "${repo_root}" ls-files -z
    printf '%s\0' training_plan/cluster.sh training_plan/storage_guard.sh \
      training_plan/artifacts.lock training_plan/base_artifact_registry.json training_plan/README_zh.md \
      training_plan/semantic_plan.py training_plan/semantic_training_presets.json \
      training_plan/training_profile.json src/lerobot/datasets/episode_split.py \
      src/lerobot/data_domains.py \
      src/lerobot/semantic_tasks.py \
      src/lerobot/utils/command_reference.py \
      src/lerobot/policies/pi05/ee_reference_contract.py \
      src/lerobot/policies/pi05/legacy_command_checkpoints.json \
      src/lerobot/policies/pi05/command_memory.py \
      src/lerobot/datasets/state_history_sampling.py \
      src/lerobot/common/data_loader.py \
      src/lerobot/common/distributed_failure.py \
      src/lerobot/common/training_flight_recorder.py \
      src/lerobot/scripts/pi05_sampling.py \
      src/lerobot/common/training_profile.py \
      src/lerobot/common/model_initialization.py \
      src/lerobot/common/distributed_preprocessing.py \
      src/lerobot/common/semantic_input_audit.py \
      src/lerobot/common/wandb_sync.py \
      training_plan/dataset_release.py training_plan/resolve_dataset.py \
      training_plan/prepare_dataset.py training_plan/prepare_dataset.sh \
      training_plan/sync_training_release.py training_plan/wandb_proxy.py \
      training_plan/cuda_recovery.py \
      training_plan/training_jobs.json "${training_jobs_rel}" "${training_env_rel:-training_plan/.env}"
  } | sort -zu
}

code_commit() {
  local head content
  head="$(git -C "${repo_root}" rev-parse --short=8 HEAD)"
  content="$(cd "${repo_root}" && snapshot_file_list | xargs -0 sha256sum | sha256sum | cut -c1-8)"
  printf '%s-%s\n' "${head}" "${content}"
}

remote_code_dir() {
  local node="$1"
  node_profile "${node}"
  printf '%s/lerobot_main_%s\n' "${host_source}" "$(code_commit)"
}

container_code_dir() {
  printf '/workspace/source/lerobot_main_%s\n' "$(code_commit)"
}

usage() {
  cat <<'EOF'
Usage:
  training_plan/cluster.sh proxy-up NODE
  training_plan/cluster.sh proxy-resume-task TASK_ID
  training_plan/cluster.sh describe
  training_plan/cluster.sh check [all|f|wb1|wb2|wb3|wb4|wb5|wb6|lerobot]
  training_plan/cluster.sh sync-code [all|f|wb1|wb2|wb3|wb4|wb5|wb6|lerobot]
  training_plan/cluster.sh prepare [all|f|wb1|wb2|wb3|wb4|wb5|wb6|lerobot]
  training_plan/cluster.sh dry-run-plan [all|f|wb1|wb2|wb3|wb4|wb5|wb6|lerobot]
  training_plan/cluster.sh dry-run-task TASK_ID
  training_plan/cluster.sh resume-dry-run-plan
  training_plan/cluster.sh resume-dry-run-task TASK_ID [CHECKPOINT]
  training_plan/cluster.sh fork-dry-run-task TASK_ID CHECKPOINT
  training_plan/cluster.sh start-plan [all|f|wb1|wb2|wb3|wb4|wb5|wb6|lerobot]
  training_plan/cluster.sh start-task TASK_ID
  training_plan/cluster.sh resume-plan
  training_plan/cluster.sh resume-task TASK_ID [CHECKPOINT]
  training_plan/cluster.sh fork-task TASK_ID CHECKPOINT
  training_plan/cluster.sh status
  training_plan/cluster.sh archive-f-checkpoints

prepare is idempotent. It installs the exact image only when missing, uploads the
tracked Git snapshot to a versioned directory, validates data/model integrity,
and runs a disposable CUDA probe. Training uses one container per task, with the
trainer as PID 1; it never relies on docker exec (unsupported by Mizar runtime).
dry-run-plan and resume-dry-run-plan use disposable CPU-only containers. They
exercise the same image, mounts, code snapshot, task mapping, and launcher as a
real run without starting training or allocating a GPU.
EOF
}

select_nodes() {
  local selected="${1:-all}"
  if [[ "${selected}" == all ]]; then
    printf '%s\n' "${nodes[@]}"
  else
    node_profile "${selected}" >/dev/null
    printf '%s\n' "${selected}"
  fi
}

describe() {
  local node gpu port task
  local -a task_list
  printf 'commit=%s container=%s\n' "$(code_commit)" "${CLUSTER_CONTAINER_NAME}"
  for node in "${nodes[@]}"; do
    node_profile "${node}"
    printf '%s host=%s gpus=%s image=%s image_id=%s data=%s models=%s source=%s\n' \
      "${node}" "${ssh_host}" "${gpu_count}" "${image}" "${image_id}" \
      "${host_data}" "${host_model_data}" "${host_source}"
    mapfile -t task_list < <(node_tasks "${node}")
    for task in "${task_list[@]}"; do
      read -r gpu port < <(task_resources "${task}")
      printf '  gpus=%s port=%s task=%s\n' "${gpu}" "${port}" "${task}"
    done
  done
}

sync_code() {
  local node="$1" commit target tmp reference
  local -a reuse_args=()
  commit="$(code_commit)"
  node_profile "${node}"
  target="${host_source}/lerobot_main_${commit}"
  if ssh_node "${node}" "test -f '${target}/.source_commit' && test \"\$(cat '${target}/.source_commit')\" = '${commit}' && cd '${target}' && sha256sum -c .source_manifest.sha256 >/dev/null 2>&1"; then
    ssh_node "${node}" "chown -R '${container_user}' '${target}'"
    return
  fi
  tmp="${target}.partial.$$"
  ssh_node "${node}" "rm -rf '${tmp}'; mkdir -p '${tmp}'"
  reference="$(ssh_node "${node}" "find '${host_source}' -mindepth 2 -maxdepth 2 -type f -name .source_commit -printf '%T@ %h\\n' | sort -nr | head -n 1 | cut -d' ' -f2-" )"
  if [[ -n "${reference}" && "${reference%/*}" == "${host_source}" && "${reference##*/}" == lerobot_main_* ]]; then
    reuse_args+=(--link-dest="${reference}")
  fi
  snapshot_file_list | \
    env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
      rsync -a --checksum --from0 --files-from=- "${reuse_args[@]}" \
        -e "ssh -F ${CLUSTER_SSH_CONFIG} -o ControlMaster=auto -o ControlPersist=120 -o ControlPath=${CLUSTER_SSH_CONTROL_PATH}" \
        "${repo_root}/" "${ssh_host}:${tmp}/"
  ssh_node "${node}" "cd '${tmp}'; find . -type f ! -name '.source_commit' ! -name '.source_manifest.sha256' -print0 | sort -z | xargs -0 sha256sum > .source_manifest.sha256; printf '%s\\n' '${commit}' > .source_commit; cd /; rm -rf '${target}'; mv '${tmp}' '${target}'"
  ssh_node "${node}" "chown -R '${container_user}' '${target}'"
}

ensure_image() {
  local node="$1" actual remote_archive
  node_profile "${node}"
  actual="$(ssh_node "${node}" "docker image inspect '${image}' --format '{{.Id}}' 2>/dev/null || true")"
  [[ "${actual}" == "${image_id}" ]] && return
  [[ -f "${image_archive}" ]] || { echo "Missing local image archive: ${image_archive}" >&2; exit 1; }
  remote_archive="${host_data}/lerobot/images/$(basename "${image_archive}")"
  ssh_node "${node}" "mkdir -p '$(dirname "${remote_archive}")'"
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
    rsync -a --partial --bwlimit="${CLUSTER_IMAGE_BWLIMIT_KB}" \
      -e "ssh -F ${CLUSTER_SSH_CONFIG} -o ControlMaster=auto -o ControlPersist=120 -o ControlPath=${CLUSTER_SSH_CONTROL_PATH}" \
      "${image_archive}" "${ssh_host}:${remote_archive}"
  ssh_node "${node}" "gzip -dc '${remote_archive}' | docker load >/dev/null; rm -f '${remote_archive}'"
  actual="$(ssh_node "${node}" "docker image inspect '${image}' --format '{{.Id}}'")"
  [[ "${actual}" == "${image_id}" ]] || {
    echo "Image ID mismatch on ${node}: ${actual}, expected ${image_id}" >&2
    exit 1
  }
}

verify_large_file() {
  local node="$1" path="$2" expected="$3" key marker log fingerprint attempt
  node_profile "${node}"
  key="$(basename "${path}").${expected}"
  marker="${host_data}/lerobot/integrity/${key}.ok"
  log="${host_data}/lerobot/integrity/${key}.log"
  fingerprint="$(ssh_node "${node}" "stat -c '%s:%Y' '${path}'")"
  if ssh_node "${node}" "test -f '${marker}' && test \"\$(cat '${marker}')\" = '${fingerprint}'"; then
    return
  fi
  ssh_node "${node}" "mkdir -p '${host_data}/lerobot/integrity'; if ! pgrep -f '[s]ha256sum ${path}' >/dev/null; then nohup sh -c 'before=\$(stat -c \"%s:%Y\" \"${path}\"); actual=\$(sha256sum \"${path}\" | cut -d\" \" -f1); after=\$(stat -c \"%s:%Y\" \"${path}\"); test \"\$before\" = \"\$after\" && test \"\$actual\" = \"${expected}\" && printf \"%s\\n\" \"\$after\" >\"${marker}\"' >'${log}' 2>&1 </dev/null & fi"
  # The base policy is roughly 14 GiB. Slow or busy data disks can need more
  # than one minute for a cold SHA256 pass, so allow five minutes before
  # reporting a verification timeout. Subsequent checks use the size/mtime
  # fingerprint marker and return immediately.
  for attempt in {1..60}; do
    if ssh_node "${node}" "test -f '${marker}' && test \"\$(cat '${marker}')\" = '${fingerprint}'"; then
      return
    fi
    sleep 5
  done
  echo "${node}: checksum verification did not finish for ${path}; inspect ${log}" >&2
  return 1
}

verify_directory_tree() {
  local node="$1" path="$2" expected="$3" actual
  actual="$(ssh_node "${node}" "python3 - '${path}' <<'PY'
import hashlib
from pathlib import Path
import sys

root = Path(sys.argv[1])
if not root.is_dir():
    raise SystemExit(f'missing directory: {root}')
digest = hashlib.sha256()
for candidate in sorted(path for path in root.rglob('*') if path.is_file()):
    digest.update(candidate.relative_to(root).as_posix().encode())
    digest.update(b'\0')
    digest.update(str(candidate.stat().st_size).encode())
    digest.update(b'\0')
    with candidate.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
print(digest.hexdigest())
PY")"
  [[ "${actual}" == "${expected}" ]] || {
    echo "${node}: directory artifact mismatch for ${path}: ${actual}, expected ${expected}" >&2
    return 1
  }
}

verify_dataset_readable() {
  local node="$1" dataset_root="$2" label="$3" uid gid
  node_profile "${node}"
  [[ "${container_user}" == *:* ]] || return 0
  uid="${container_user%%:*}"
  gid="${container_user##*:}"
  ssh_node "${node}" "set -e
    data_file=\$(find '${dataset_root}/data' -type f -name '*.parquet' -print -quit)
    video_file=\$(find '${dataset_root}/videos' -type f -name '*.mp4' -print -quit)
    test -n \"\$data_file\" && test -n \"\$video_file\"
    for path in '${dataset_root}/meta/info.json' '${dataset_root}/meta/semantic_views.json' '${dataset_root}/meta/stage_boundaries.json' \"\$data_file\" \"\$video_file\"; do
      setpriv --reuid '${uid}' --regid '${gid}' --clear-groups test -r \"\$path\" || {
        echo '${label}: container user ${container_user} cannot read' \"\$path\" >&2
        exit 1
      }
    done" || {
      echo "${node}: ${label} dataset is not readable by container user ${container_user}" >&2
      return 1
    }
}

probe_gpu_container() {
  local node="$1" probe_name output
  node_profile "${node}"
  probe_name="${CLUSTER_CONTAINER_NAME}-gpu-probe"
  output="$(ssh_node "${node}" "docker rm -f '${probe_name}' >/dev/null 2>&1 || true; docker run -d --name '${probe_name}' --user '${container_user}' --gpus all -v '${host_data}:/data:ro' -v '${host_hf_cache}:/data/lerobot/cache/huggingface:rw' -e HOME=/data/lerobot/home -e HF_HOME=/data/lerobot/cache/huggingface -e NVIDIA_DISABLE_REQUIRE=1 -e NVIDIA_REQUIRE_CUDA= -e LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64 '${image}' /lerobot/.venv/bin/python -c 'import netrc, pathlib, torch; assert netrc.netrc().authenticators(\"api.wandb.ai\"); probe=pathlib.Path(\"/data/lerobot/cache/huggingface/.write_probe\"); probe.write_text(\"ok\"); probe.unlink(); assert torch.cuda.is_available(); print(torch.version.cuda, torch.cuda.get_device_name(0))' >/dev/null; for i in 1 2 3 4 5; do state=\$(docker inspect '${probe_name}' --format '{{.State.Status}}'); test \"\$state\" != running && break; sleep 1; done; docker inspect '${probe_name}' --format '{{.State.ExitCode}}'; docker logs '${probe_name}' 2>&1; docker rm '${probe_name}' >/dev/null")"
  [[ "${output}" == 0$'\n'* ]] || { echo "${node}: CUDA probe failed: ${output}" >&2; return 1; }
  echo "${node}: CUDA probe ${output//$'\n'/ }"
}

resolve_node_release() {
  local node="$1" code_dir="$2" task="$3" probe_name
  node_profile "${node}"
  # Use the pinned training interpreter, not the node's older system Python.
  # Keep host paths intact so the result can feed host-side readability checks.
  probe_name="${CLUSTER_CONTAINER_NAME}-release-probe-${node}-${BASHPID}"
  ssh_node "${node}" "set -e
    trap \"docker rm -f '${probe_name}' >/dev/null 2>&1\" EXIT
    docker run -d --name '${probe_name}' --user '${container_user}' --network none \\
      -e PYTHONDONTWRITEBYTECODE=1 \\
      -v '${host_data}:${host_data}:ro' -v '${code_dir}:${code_dir}:ro' \\
      --entrypoint /lerobot/.venv/bin/python '${image}' \\
      '${code_dir}/training_plan/resolve_dataset.py' \\
      --datasets-root '${host_data}/datasets/b2_z1' \\
      --jobs '${code_dir}/${training_jobs_rel}' --task '${task}' --format-lines >/dev/null
    result=\$(docker wait '${probe_name}')
    docker logs '${probe_name}'
    test \"\$result\" = 0"
}

check_node() {
  local node="$1" commit code_dir actual_image actual_gpus
  node_profile "${node}"
  commit="$(code_commit)"
  code_dir="${host_source}/lerobot_main_${commit}"
  actual_image="$(ssh_node "${node}" "docker image inspect '${image}' --format '{{.Id}}' 2>/dev/null || true")"
  [[ "${actual_image}" == "${image_id}" ]] || { echo "${node}: image mismatch" >&2; return 1; }
  actual_gpus="$(ssh_node "${node}" "nvidia-smi --query-gpu=index --format=csv,noheader | wc -l")"
  (( actual_gpus >= gpu_count )) || { echo "${node}: only ${actual_gpus}/${gpu_count} GPUs" >&2; return 1; }
  ssh_node "${node}" "test -f '${code_dir}/.source_commit' && test \"\$(cat '${code_dir}/.source_commit')\" = '${commit}' && cd '${code_dir}' && sha256sum -c .source_manifest.sha256 >/dev/null 2>&1" || {
    echo "${node}: code snapshot mismatch" >&2; return 1;
  }
  ssh_node "${node}" "test -f '${host_data}/checkpoints/lerobot_pi05_base_local_tokenizer/model.safetensors' && test -f '${host_data}/checkpoints/mem_vit_distill_20260716_142702/mem_vit_distill_latest.pt' && test -d '${host_data}/checkpoints/google_paligemma-3b-pt-224'" || {
    echo "${node}: dataset or model missing" >&2; return 1;
  }
  verify_large_file "${node}" "${host_data}/checkpoints/lerobot_pi05_base_local_tokenizer/model.safetensors" "${BASE_POLICY_SHA256}"
  verify_large_file "${node}" "${host_data}/checkpoints/mem_vit_distill_20260716_142702/mem_vit_distill_latest.pt" "${MEM_VIT_SHA256}"
  verify_directory_tree "${node}" "${host_data}/checkpoints/google_paligemma-3b-pt-224" "${POLICY_TOKENIZER_SHA256}"
  local task release_root
  while IFS= read -r task; do
    release_root="$(resolve_node_release "${node}" "${code_dir}" "${task}" | head -n 1)" || return 1
    [[ -n "${release_root}" ]] || { echo "${node}: no READY release for ${task}" >&2; return 1; }
    verify_dataset_readable "${node}" "${release_root}" "${task}"
  done < <(node_tasks "${node}")
  echo "${node}: OK image=${actual_image} gpus=${actual_gpus} code=${commit}"
}

prepare_node() {
  local node="$1"
  node_profile "${node}"
  ensure_runtime_home "${node}"
  sync_code "${node}"
  ensure_image "${node}"
  check_node "${node}"
  probe_gpu_container "${node}"
}

ensure_runtime_home() {
  local node="$1"
  node_profile "${node}"
  ssh_node "${node}" "mkdir -p '${host_source}' '${host_hf_cache}'; test ! -L '${host_data}/lerobot/home' || { echo 'Persistent HOME must be a real directory inside the mounted data root, not a symlink' >&2; exit 1; }; test ! -L '${host_hf_cache}' || { echo 'Persistent Hugging Face cache must be a real directory' >&2; exit 1; }; mkdir -p '${host_data}/lerobot/home'; if ! test -s '${host_data}/lerobot/home/.netrc' && test -s /root/.netrc; then install -m 600 /root/.netrc '${host_data}/lerobot/home/.netrc'; fi; test -s '${host_data}/lerobot/home/.netrc' || { echo 'Missing persistent W&B credential: ${host_data}/lerobot/home/.netrc' >&2; exit 1; }; chmod 600 '${host_data}/lerobot/home/.netrc'; chown -R '${container_user}' '${host_data}/lerobot/home' '${host_hf_cache}'; uid='${container_user%%:*}'; gid='${container_user##*:}'; setpriv --reuid \"\$uid\" --regid \"\$gid\" --clear-groups test -r '${host_data}/lerobot/home/.netrc' || { echo 'Container user cannot read persistent W&B credential' >&2; exit 1; }; setpriv --reuid \"\$uid\" --regid \"\$gid\" --clear-groups test -w '${host_hf_cache}' || { echo 'Container user cannot write persistent Hugging Face cache' >&2; exit 1; }"
}

task_container_name() {
  printf '%s-%s\n' "${CLUSTER_CONTAINER_NAME}" "$2"
}

prepare_resume_io() {
  local node="$1" checkpoint="$2"
  local checkpoint_rel host_checkpoint host_run container_run probe_script probe_q model_mount
  node_profile "${node}"
  [[ "${checkpoint}" == /data/models/trained/pi05/*/checkpoints/[0-9]* ]] || {
    echo "${node}: refusing to prepare unexpected resume path: ${checkpoint}" >&2
    return 1
  }
  checkpoint_rel="${checkpoint#/data/}"
  host_checkpoint="${host_model_data}/${checkpoint_rel}"
  host_run="${host_checkpoint%/checkpoints/*}"
  container_run="${checkpoint%/checkpoints/*}"
  model_mount=""
  if [[ "${host_model_data}" != "${host_data}" ]]; then
    model_mount="-v '${host_model_data}/models/trained/pi05:/data/models/trained/pi05:rw'"
  fi

  # Checkpoints are sometimes copied by root between training nodes, while
  # wb2--wb5 deliberately run containers as uid 1001.  Normalize ownership
  # only inside the exact selected run, then prove that the real container
  # user can both read the checkpoint and write future run metadata.
  probe_script="set -eu; test -r '${checkpoint}/training_state/training_step.json'; probe=\$(mktemp '${container_run}/.resume-write-probe.XXXXXX'); rm -f \"\${probe}\""
  printf -v probe_q '%q' "${probe_script}"
  ssh_node "${node}" "set -eu
    test -d '${host_checkpoint}'
    chown -R '${container_user}' '${host_run}'
    docker run --rm --entrypoint bash --user '${container_user}' -v '${host_data}:/data:rw' ${model_mount} '${image}' -lc ${probe_q}"
  echo "${node}: resume I/O preflight OK (${container_user}, ${checkpoint})"
}

ensure_wandb_uploader() {
  local node="$1" code="$2" proxy_args="$3" name existing
  node_profile "${node}"
  ssh_node "${node}" "test -f '${host_source}/${code#/workspace/source/}/src/lerobot/common/wandb_sync.py'" || return 0
  name="${CLUSTER_CONTAINER_NAME}-wandb-backfill"
  existing="$(ssh_node "${node}" "docker inspect '${name}' --format '{{.State.Status}}' 2>/dev/null || true")"
  [[ "${existing}" != running ]] || return 0
  if [[ -n "${existing}" ]]; then
    ssh_node "${node}" "docker start '${name}' >/dev/null"
    return
  fi
  ssh_node "${node}" "docker run -d --name '${name}' --restart unless-stopped --network host --user '${container_user}' ${proxy_args} -v '${host_model_data}/models/trained/pi05:/data/models/trained/pi05:rw' -v '${host_data}/lerobot/home:/data/lerobot/home:rw' -v '${host_source}:/workspace/source:ro' -w '${code}' -e PYTHONPATH='${code}/src' -e HOME=/data/lerobot/home -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES=void --entrypoint /lerobot/.venv/bin/python '${image}' -m lerobot.common.wandb_sync --watch-root /data/models/trained/pi05 >/dev/null"
}

run_task_container() {
  local node="$1" task="$2" mode="$3" gpu="$4" port="$5" checkpoint="${6:-}"
  local name code command_q existing model_mount proxy_args=""
  node_profile "${node}"
  ensure_runtime_home "${node}"
  name="$(task_container_name "${node}" "${task}")"
  code="${7:-$(container_code_dir)}"
  model_mount=""
  if [[ "${host_model_data}" != "${host_data}" ]]; then
    model_mount="-v '${host_model_data}/models/trained/pi05:/data/models/trained/pi05:rw'"
  fi
  existing="$(ssh_node "${node}" "docker inspect '${name}' --format '{{.State.Status}}' 2>/dev/null || true")"
  if [[ "${existing}" == running ]]; then
    ensure_wandb_proxy "${node}"
    echo "${node}/${task}: already running in ${name}"
    return
  fi
  [[ -z "${existing}" ]] || {
    echo "${node}/${task}: existing stopped container ${name}; use resume-plan after preserving its logs" >&2
    return 1
  }
  ensure_wandb_proxy "${node}"
  if [[ "${CLUSTER_WANDB_PROXY_ENABLED}" == true ]]; then
    # The reverse forward is remote-host loopback only, never a public proxy.
    # Host networking lets the training container reach that private listener.
    proxy_args="--network host -e HTTP_PROXY=http://127.0.0.1:${CLUSTER_WANDB_PROXY_REMOTE_PORT} -e HTTPS_PROXY=http://127.0.0.1:${CLUSTER_WANDB_PROXY_REMOTE_PORT} -e http_proxy=http://127.0.0.1:${CLUSTER_WANDB_PROXY_REMOTE_PORT} -e https_proxy=http://127.0.0.1:${CLUSTER_WANDB_PROXY_REMOTE_PORT} -e NO_PROXY=127.0.0.1,localhost -e no_proxy=127.0.0.1,localhost"
  fi
  if [[ "${mode}" == resume || "${mode}" == fork ]]; then
    prepare_resume_io "${node}" "${checkpoint}"
  fi
  if [[ "${mode}" == start ]]; then
    printf -v command_q '%q ' env "ENV_FILE=${code}/${training_env_rel}" "TRAINING_JOBS_FILE=${code}/${training_jobs_rel}" bash "${code}/training_plan/launch.sh" start "${task}" "${gpu}" "${port}"
  elif [[ "${mode}" == fork ]]; then
    printf -v command_q '%q ' env "ENV_FILE=${code}/${training_env_rel}" "TRAINING_JOBS_FILE=${code}/${training_jobs_rel}" bash "${code}/training_plan/launch.sh" fork "${task}" "${gpu}" "${checkpoint}" "${port}"
  else
    printf -v command_q '%q ' env "ENV_FILE=${code}/${training_env_rel}" "TRAINING_JOBS_FILE=${code}/${training_jobs_rel}" bash "${code}/training_plan/launch.sh" resume "${task}" "${gpu}" "${checkpoint}" "${port}"
  fi
  ssh_node "${node}" "mkdir -p '${host_model_data}/models/trained/pi05'; docker run -d --name '${name}' ${proxy_args} --user '${container_user}' --gpus all --ipc=host --shm-size=64g --stop-timeout=120 -v '${host_data}:/data:rw' -v '${host_hf_cache}:/data/lerobot/cache/huggingface:rw' ${model_mount} -v '${host_source}:/workspace/source:rw' -w '${code}' -e NVIDIA_DISABLE_REQUIRE=1 -e NVIDIA_REQUIRE_CUDA= -e LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64 -e PYTHONPATH='${code}/src' -e UV_PROJECT_ENVIRONMENT=/lerobot/.venv -e VIRTUAL_ENV=/lerobot/.venv -e LEROBOT_RUNTIME_BIN=/lerobot/.venv/bin -e LEROBOT_TRAIN_FOREGROUND=true -e PATH=/lerobot/.venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -e HF_HOME=/data/lerobot/cache/huggingface -e HF_HUB_OFFLINE=1 -e HOME=/data/lerobot/home -e TZ=Asia/Shanghai '${image}' ${command_q} >/dev/null"
  ensure_wandb_uploader "${node}" "${code}" "${proxy_args/--network host/}" || echo "W&B backfill container unavailable; local records are retained." >&2
  echo "${node}/${task}: started ${name} (${mode})"
}

run_task_dry_run() {
  local node="$1" task="$2" mode="$3" gpu="$4" port="$5" checkpoint="${6:-}" target_steps dataset_family
  local code command_q output dry_name model_mount timeout_seconds
  timeout_seconds="${CLUSTER_DRY_RUN_TIMEOUT_SECONDS:-300}"
  [[ "${timeout_seconds}" =~ ^[1-9][0-9]*$ ]] || {
    echo "CLUSTER_DRY_RUN_TIMEOUT_SECONDS must be a positive integer" >&2
    return 2
  }
  node_profile "${node}"
  code="$(container_code_dir)"
  dry_name="${CLUSTER_CONTAINER_NAME}-dry-run-${task}"
  model_mount=""
  if [[ "${host_model_data}" != "${host_data}" ]]; then
    model_mount="-v '${host_model_data}/models/trained/pi05:/data/models/trained/pi05:ro'"
  fi
  if [[ "${mode}" == resume || "${mode}" == fork ]]; then
    prepare_resume_io "${node}" "${checkpoint}"
  fi
  if [[ "${mode}" == start ]]; then
    target_steps="$(task_target_steps "${task}")"
    printf -v command_q '%q ' env "ENV_FILE=${code}/${training_env_rel}" "TRAINING_JOBS_FILE=${code}/${training_jobs_rel}" bash "${code}/training_plan/launch.sh" dry-run "${task}" "${gpu}" "${port}"
  elif [[ "${mode}" == fork ]]; then
    printf -v command_q '%q ' env "ENV_FILE=${code}/${training_env_rel}" "TRAINING_JOBS_FILE=${code}/${training_jobs_rel}" bash "${code}/training_plan/launch.sh" fork-dry-run "${task}" "${gpu}" "${checkpoint}" "${port}"
  else
    printf -v command_q '%q ' env "ENV_FILE=${code}/${training_env_rel}" "TRAINING_JOBS_FILE=${code}/${training_jobs_rel}" bash "${code}/training_plan/launch.sh" resume-dry-run "${task}" "${gpu}" "${checkpoint}" "${port}"
  fi
  command_q="/lerobot/.venv/bin/python -c 'import lerobot.scripts.lerobot_train' && ${command_q}"
  # Mizar's frontend does not relay stdout from foreground docker run. Launch a
  # CPU-only short-lived container and read its logs after it exits instead.
  output="$(ssh_node "${node}" "set -e
    docker rm -f '${dry_name}' >/dev/null 2>&1 || true
    docker run -d --name '${dry_name}' --entrypoint bash --user '${container_user}' -v '${host_data}:/data:ro' -v '${host_hf_cache}:/data/lerobot/cache/huggingface:rw' ${model_mount} -v '${host_source}:/workspace/source:rw' -w '${code}' -e PYTHONPATH='${code}/src' -e UV_PROJECT_ENVIRONMENT=/lerobot/.venv -e VIRTUAL_ENV=/lerobot/.venv -e LEROBOT_RUNTIME_BIN=/lerobot/.venv/bin -e PATH=/lerobot/.venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -e HF_HOME=/data/lerobot/cache/huggingface -e HF_HUB_OFFLINE=1 -e HOME=/tmp -e TZ=Asia/Shanghai '${image}' -lc ${command_q@Q} >/dev/null
    deadline=\$((SECONDS + ${timeout_seconds}))
    while (( SECONDS < deadline )); do
      state=\$(docker inspect '${dry_name}' --format '{{.State.Status}}')
      test \"\${state}\" != running && break
      sleep 1
    done
    state=\$(docker inspect '${dry_name}' --format '{{.State.Status}}')
    test \"\${state}\" != running || {
      docker logs '${dry_name}' >&2 2>&1 || true
      docker rm -f '${dry_name}' >/dev/null
      echo 'dry-run container timed out after ${timeout_seconds}s' >&2
      exit 1
    }
    exit_code=\$(docker inspect '${dry_name}' --format '{{.State.ExitCode}}')
    docker logs '${dry_name}' 2>&1
    docker rm '${dry_name}' >/dev/null
    test \"\${exit_code}\" = 0")"
  if [[ "${mode}" == start ]]; then
    [[ "${output}" == *"--policy.action_predict_task_complete=true"* ]] || {
      echo "${node}/${task}: dry-run omitted task-complete output" >&2; return 1;
    }
    [[ "${output}" == *"--policy.action_predict_task_blocked=false"* ]] || {
      echo "${node}/${task}: dry-run changed task-blocked output" >&2; return 1;
    }
    [[ "${output}" == *"--steps=${target_steps}"* ]] || {
      echo "${node}/${task}: start dry-run has wrong training horizon" >&2; return 1;
    }
  elif [[ "${mode}" == resume ]]; then
    [[ "${output}" == *"--resume=true"* && "${output}" == *"--wandb.resume_training_run=true"* ]] || {
      echo "${node}/${task}: resume dry-run did not preserve the original run" >&2; return 1;
    }
    target_steps="$(task_target_steps "${task}")"
    [[ "${output}" == *"--steps=${target_steps}"* ]] || {
      echo "${node}/${task}: resume dry-run has wrong training horizon" >&2; return 1;
    }
    [[ "${output}" == *"--policy.policy_base_artifact_id=${BASE_POLICY_ARTIFACT_ID}"* \
      && "${output}" == *"--policy.policy_base_sha256=${BASE_POLICY_SHA256}"* \
      && "${output}" == *"--policy.policy_tokenizer_artifact_id=${POLICY_TOKENIZER_ARTIFACT_ID}"* \
      && "${output}" == *"--policy.policy_tokenizer_sha256=${POLICY_TOKENIZER_SHA256}"* ]] || {
      echo "${node}/${task}: resume dry-run omitted locked policy artifacts" >&2; return 1;
    }
    if [[ "$(task_memory_mode "${task}")" != standard ]]; then
      [[ "${output}" == *"--policy.mem_vit_artifact_id=${MEM_VIT_ARTIFACT_ID}"* \
        && "${output}" == *"--policy.mem_vit_sha256=${MEM_VIT_SHA256}"* \
        && "${output}" == *"--policy.mem_vit_base_weights_embedded=false"* \
        && "${output}" == *"--policy.mem_vit_embedded_tensor_count=0"* ]] || {
        echo "${node}/${task}: resume dry-run omitted portable MEM artifact contract" >&2; return 1;
      }
    fi
  else
    [[ "${output}" == *"--resume=true"* && "${output}" == *"--wandb.resume_training_run=false"* ]] || {
      echo "${node}/${task}: fork dry-run did not create a new W&B run" >&2; return 1;
    }
    dataset_family="$(task_dataset_family "${task}")"
    [[ "${output}" == *"--dataset.repo_id=local/b2_z1_vla_${dataset_family}_training"* ]] || {
      echo "${node}/${task}: fork dry-run retained the source checkpoint dataset identity" >&2; return 1;
    }
    target_steps="$(task_target_steps "${task}")"
    [[ "${output}" == *"--steps=${target_steps}"* ]] || {
      echo "${node}/${task}: fork dry-run has wrong training horizon" >&2; return 1;
    }
  fi
  echo "${node}/${task}: ${mode} dry-run OK"
}

find_running_task() {
  local node="$1" task="$2" name
  name="$(task_container_name "${node}" "${task}")"
  ssh_node "${node}" "test \"\$(docker inspect '${name}' --format '{{.State.Status}}' 2>/dev/null)\" = running && echo '${name}'" || true
}

latest_run_dir() {
  local node="$1" task="$2" configured
  node_profile "${node}"
  configured="$(task_run_dir_name "${task}")"
  if [[ -n "${configured}" ]]; then
    ssh_node "${node}" "test -d '${host_model_data}/models/trained/pi05/${configured}' && printf '%s\n' '${host_model_data}/models/trained/pi05/${configured}'"
    return
  fi
  ssh_node "${node}" "find '${host_model_data}/models/trained/pi05' -mindepth 1 -maxdepth 1 -type d -name '*training_job_${task}_arm_mode_complete' -printf '%T@ %p\\n' | sort -nr | head -1 | cut -d' ' -f2-"
}

latest_complete_checkpoint() {
  local node="$1" run_dir="$2"
  ssh_node "${node}" "find '${run_dir}/checkpoints' -mindepth 1 -maxdepth 1 -type d -name '[0-9]*' -printf '%f\\n' 2>/dev/null | sort -n | while read s; do c='${run_dir}/checkpoints/'\"\$s\"; test -s \"\$c/pretrained_model/train_config.json\" && test -s \"\$c/pretrained_model/config.json\" && { test -s \"\$c/pretrained_model/model.safetensors\" || test -s \"\$c/pretrained_model/adapter_model.safetensors\"; } && test -s \"\$c/training_state/optimizer_state.safetensors\" && test -s \"\$c/training_state/optimizer_param_groups.json\" && test -s \"\$c/training_state/rng_state.safetensors\" && test -s \"\$c/training_state/scheduler_state.json\" && test -s \"\$c/training_state/training_step.json\" && echo \"\$s\"; done | tail -1"
}

remove_incomplete_checkpoint_dirs() {
  local node="$1" run_dir="$2" complete_step="$3"
  ssh_node "${node}" "find '${run_dir}/checkpoints' -mindepth 1 -maxdepth 1 -type d -name '[0-9]*' -printf '%f\n' 2>/dev/null | sort -n | while read s; do
    test \"\${s#0}\" -gt \"$((10#${complete_step}))\" 2>/dev/null || continue
    c='${run_dir}/checkpoints/'\"\$s\"
    if test -s \"\$c/pretrained_model/train_config.json\" && test -s \"\$c/pretrained_model/config.json\" && { test -s \"\$c/pretrained_model/model.safetensors\" || test -s \"\$c/pretrained_model/adapter_model.safetensors\"; } && test -s \"\$c/training_state/optimizer_state.safetensors\" && test -s \"\$c/training_state/optimizer_param_groups.json\" && test -s \"\$c/training_state/rng_state.safetensors\" && test -s \"\$c/training_state/scheduler_state.json\" && test -s \"\$c/training_state/training_step.json\"; then
      echo \"Refusing to remove complete checkpoint newer than resume point: \$c\" >&2
      exit 1
    fi
    rm -rf -- \"\$c\"
    echo \"${node}: removed incomplete checkpoint \$c\"
  done"
}

start_task() {
  local node="$1" task="$2" gpu port
  read -r gpu port < <(task_resources "${task}")
  if [[ -n "$(find_running_task "${node}" "${task}")" ]]; then
    ensure_wandb_proxy "${node}"
    echo "${node}/${task}: already running"
    return
  fi
  run_task_container "${node}" "${task}" start "${gpu}" "${port}"
}

resume_task() {
  local node="$1" task="$2" requested_checkpoint="${3:-}" runtime_code="${4:-}" gpu port run_dir step checkpoint name target_steps
  read -r gpu port < <(task_resources "${task}")
  if [[ -n "$(find_running_task "${node}" "${task}")" ]]; then
    ensure_wandb_proxy "${node}"
    echo "${node}/${task}: already running"
    return
  fi
  if [[ -n "${requested_checkpoint}" ]]; then
    [[ "${requested_checkpoint}" == /data/models/trained/pi05/*/checkpoints/[0-9]* ]] || {
      echo "${node}/${task}: invalid explicit checkpoint: ${requested_checkpoint}" >&2
      return 2
    }
    checkpoint="${requested_checkpoint}"
    step="${checkpoint##*/}"
    node_profile "${node}"
    run_dir="${host_model_data}/${checkpoint#/data/}"
    run_dir="${run_dir%/checkpoints/*}"
    ssh_node "${node}" "test -d '${run_dir}/checkpoints/${step}'" || {
      echo "${node}/${task}: explicit checkpoint is missing on ${node}: ${checkpoint}" >&2
      return 1
    }
  else
    run_dir="$(latest_run_dir "${node}" "${task}")"
    [[ -n "${run_dir}" ]] || { echo "${node}/${task}: no run directory" >&2; return 1; }
    step="$(latest_complete_checkpoint "${node}" "${run_dir}")"
    [[ -n "${step}" ]] || { echo "${node}/${task}: no complete checkpoint" >&2; return 1; }
    checkpoint="/data/models/trained/pi05/$(basename "${run_dir}")/checkpoints/${step}"
  fi
  target_steps="$(task_target_steps "${task}")"
  if (( 10#${step} >= target_steps )); then
    echo "${node}/${task}: complete at ${step}"
    return
  fi
  remove_incomplete_checkpoint_dirs "${node}" "${run_dir}" "${step}"
  name="$(task_container_name "${node}" "${task}")"
  ssh_node "${node}" "mkdir -p '${host_data}/lerobot/logs'; if test -n \"\$(docker inspect '${name}' --format '{{.State.Status}}' 2>/dev/null)\"; then docker logs '${name}' >'${host_data}/lerobot/logs/${name}.$(date +%Y%m%d_%H%M%S).container.log' 2>&1 || true; docker rm '${name}' >/dev/null; fi"
  echo "${node}/${task}: resuming ${checkpoint} in the original W&B run"
  run_task_container "${node}" "${task}" resume "${gpu}" "${port}" "${checkpoint}" "${runtime_code}"
}

proxy_resume_task() {
  local task="$1" node name code run_dir step command_json gpu port container_run original_job current_job
  node="$(task_node "${task}")"
  node_profile "${node}"
  [[ "${CLUSTER_WANDB_PROXY_ENABLED}" == true ]] || { echo 'Proxy disabled' >&2; return 2; }
  name="$(task_container_name "${node}" "${task}")"
  if ssh_node "${node}" "test \"\$(docker inspect '${name}' --format '{{.State.Status}}')\" = running && test \"\$(docker inspect '${name}' --format '{{.HostConfig.NetworkMode}}')\" = host && docker inspect '${name}' --format '{{range .Config.Env}}{{println .}}{{end}}' | grep -qx 'HTTPS_PROXY=http://127.0.0.1:${CLUSTER_WANDB_PROXY_REMOTE_PORT}'"; then
    ensure_wandb_proxy "${node}"
    echo "${node}/${task}: proxy already configured; training was not interrupted"
    return
  fi
  # Capture the original immutable source identity, not today's changing workspace.
  command_json="$(ssh_node "${node}" "docker inspect '${name}' --format '{{json .Config.Cmd}}'")"
  read -r gpu port < <(task_resources "${task}")
  code="$(python3 -c 'import json,sys; from pathlib import PurePosixPath as P
c=json.loads(sys.argv[1]); task=sys.argv[2]; jobs=sys.argv[3]
assert len(c)>=7 and c[0]=="env" and c[2]=="bash" and c[5]==task, "Not a standard training container"
assert c[6]==sys.argv[4] and c[-1]==sys.argv[5], "Original GPU/port assignment differs"
p=P(c[3]); assert p.name=="launch.sh" and p.parent.name=="training_plan"
root=p.parent.parent; assert str(root).startswith("/workspace/source/lerobot_main_")
assert c[1]==f"TRAINING_JOBS_FILE={root}/{jobs}", "Original plan differs"
print(root)' "${command_json}" "${task}" "${training_jobs_rel}" "${gpu}" "${port}")"
  current_job="$(python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["jobs"][sys.argv[2]], sort_keys=True))' "${training_jobs_file}" "${task}")"
  original_job="$(ssh_node "${node}" "python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))[\"jobs\"][sys.argv[2]], sort_keys=True))' '${host_source}/${code#/workspace/source/}/${training_jobs_rel}' '${task}'")"
  [[ "${current_job}" == "${original_job}" ]] || { echo 'Plan changed; refusing transport-only restart' >&2; return 1; }
  # Bind recovery to this container's actual run, not the newest similarly named run.
  container_run="$(ssh_node "${node}" "docker logs '${name}' 2>/dev/null | sed -n 's/^Output:[[:space:]]*//p' | tail -1")"
  [[ "${container_run}" == /data/models/trained/pi05/*training_job_${task}_arm_mode_complete ]] || {
    echo 'Cannot identify original container output; not stopping' >&2; return 1;
  }
  run_dir="${host_model_data}/${container_run#/data/}"
  step="$(latest_complete_checkpoint "${node}" "${run_dir}")"
  [[ -n "${step}" ]] || { echo 'No complete recovery checkpoint; not stopping' >&2; return 1; }
  ensure_wandb_proxy "${node}"
  echo "${node}/${task}: transport-only restart; preserve ${code}; latest recovery step ${step}"
  ssh_node "${node}" "docker stop --time 120 '${name}' >/dev/null"
  # Re-scan after stop: a checkpoint may have completed during preflight.
  step="$(latest_complete_checkpoint "${node}" "${run_dir}")"
  [[ -n "${step}" ]] || { echo 'Recovery checkpoint vanished; refusing automatic restart' >&2; return 1; }
  resume_task "${node}" "${task}" "${container_run}/checkpoints/${step}" "${code}"
}

node_needs_resume() {
  local node="$1" task
  local -a task_list
  mapfile -t task_list < <(node_tasks "${node}")
  for task in "${task_list[@]}"; do
    if [[ -z "$(find_running_task "${node}" "${task}")" ]]; then
      return 0
    fi
  done
  return 1
}

plan_action() {
  local action="$1" selected="${2:-all}" node task
  local -a task_list
  if [[ "${action}" == start ]]; then
    while IFS= read -r node; do prepare_node "${node}"; done < <(selected_plan_nodes "${selected}")
  else
    # A resume happens while sibling tasks may still occupy every GPU. Reuse the
    # environment proven by the initial prepare; never inject a CUDA probe into
    # those running jobs.
    while IFS= read -r node; do
      if node_needs_resume "${node}"; then
        sync_code "${node}"
        check_node "${node}"
      fi
    done < <(selected_plan_nodes "${selected}")
  fi
  while IFS= read -r node; do
    mapfile -t task_list < <(node_tasks "${node}")
    for task in "${task_list[@]}"; do
      "${action}_task" "${node}" "${task}"
    done
  done < <(selected_plan_nodes "${selected}")
}

dry_run_plan() {
  local mode="$1" selected="${2:-all}" node task gpu port run_dir step checkpoint
  local -a task_list
  while IFS= read -r node; do
    mapfile -t task_list < <(node_tasks "${node}")
    for task in "${task_list[@]}"; do
      read -r gpu port < <(task_resources "${task}")
      checkpoint=""
      if [[ "${mode}" == resume ]]; then
        run_dir="$(latest_run_dir "${node}" "${task}")"
        [[ -n "${run_dir}" ]] || { echo "${node}/${task}: no run directory" >&2; return 1; }
        step="$(latest_complete_checkpoint "${node}" "${run_dir}")"
        [[ -n "${step}" ]] || { echo "${node}/${task}: no complete checkpoint" >&2; return 1; }
        checkpoint="/data/models/trained/pi05/$(basename "${run_dir}")/checkpoints/${step}"
      fi
      run_task_dry_run "${node}" "${task}" "${mode}" "${gpu}" "${port}" "${checkpoint}"
    done
  done < <(selected_plan_nodes "${selected}")
}

start_one_task() {
  local task="$1" node
  node="$(task_node "${task}")" || { echo "Unknown task: ${task}" >&2; return 2; }
  sync_code "${node}"
  check_node "${node}"
  start_task "${node}" "${task}"
}

dry_run_one_task() {
  local task="$1" mode="${2:-start}" requested_checkpoint="${3:-}" node gpu port run_dir step checkpoint=""
  node="$(task_node "${task}")" || { echo "Unknown task: ${task}" >&2; return 2; }
  ensure_runtime_home "${node}"
  sync_code "${node}"
  check_node "${node}"
  read -r gpu port < <(task_resources "${task}")
  if [[ "${mode}" == resume ]]; then
    if [[ -n "${requested_checkpoint}" ]]; then
      checkpoint="${requested_checkpoint}"
    else
      run_dir="$(latest_run_dir "${node}" "${task}")"
      [[ -n "${run_dir}" ]] || { echo "${node}/${task}: no run directory" >&2; return 1; }
      step="$(latest_complete_checkpoint "${node}" "${run_dir}")"
      [[ -n "${step}" ]] || { echo "${node}/${task}: no complete checkpoint" >&2; return 1; }
      checkpoint="/data/models/trained/pi05/$(basename "${run_dir}")/checkpoints/${step}"
    fi
  fi
  run_task_dry_run "${node}" "${task}" "${mode}" "${gpu}" "${port}" "${checkpoint}"
}

resume_one_task() {
  local task="$1" checkpoint="${2:-}" node
  node="$(task_node "${task}")" || { echo "Unknown task: ${task}" >&2; return 2; }
  ensure_runtime_home "${node}"
  sync_code "${node}"
  check_node "${node}"
  resume_task "${node}" "${task}" "${checkpoint}"
}

fork_one_task() {
  local task="$1" checkpoint="$2" node gpu port
  node="$(task_node "${task}")" || { echo "Unknown task: ${task}" >&2; return 2; }
  ensure_runtime_home "${node}"
  sync_code "${node}"
  check_node "${node}"
  read -r gpu port < <(task_resources "${task}")
  run_task_container "${node}" "${task}" fork "${gpu}" "${port}" "${checkpoint}"
}

fork_dry_run_one_task() {
  local task="$1" checkpoint="$2" node gpu port
  node="$(task_node "${task}")" || { echo "Unknown task: ${task}" >&2; return 2; }
  ensure_runtime_home "${node}"
  sync_code "${node}"
  check_node "${node}"
  read -r gpu port < <(task_resources "${task}")
  run_task_dry_run "${node}" "${task}" fork "${gpu}" "${port}" "${checkpoint}"
}

status() {
  local node task running run_dir step logged_step free errors name container_log active_log
  local -a task_list
  while IFS= read -r node; do
    node_profile "${node}"
    free="$(ssh_node "${node}" "df -BG '${host_data}' | tail -1 | awk '{print \$4}'")"
    mapfile -t task_list < <(node_tasks "${node}")
    for task in "${task_list[@]}"; do
      running=no
      [[ -n "$(find_running_task "${node}" "${task}")" ]] && running=yes
      run_dir="$(latest_run_dir "${node}" "${task}")"
      step=none
      logged_step=none
      errors=0
      [[ -z "${run_dir}" ]] || step="$(latest_complete_checkpoint "${node}" "${run_dir}")"
      if [[ -n "${run_dir}" ]]; then
        name="$(task_container_name "${node}" "${task}")"
        container_log="$(ssh_node "${node}" "docker logs '${name}' 2>/dev/null | sed -n 's/^Log:[[:space:]]*//p' | tail -1" || true)"
        if [[ "${container_log}" == /workspace/source/* ]]; then
          active_log="${host_source}${container_log#/workspace/source}"
        else
          active_log="$(ssh_node "${node}" "run=\$(basename '${run_dir}'); find '${host_source}' -path '*/logs/'\"\$run\"'*.log' -type f -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-")"
        fi
        if [[ -n "${active_log}" ]]; then
          read -r logged_step errors < <(ssh_node "${node}" "if test -f '${active_log}'; then step=\$(grep -o 'step:[0-9K.]*' '${active_log}' | tail -1 | cut -d: -f2); err=\$(grep -Eci 'Traceback|No space left|SafetensorError|CUDA out of memory|NCCL.*error' '${active_log}' || true); echo \"\${step:-none} \${err:-0}\"; else echo 'none 0'; fi")
        fi
      fi
      printf '%s|%s|running=%s|step=%s|checkpoint=%s|errors=%s|free=%s\n' "${node}" "${task}" "${running}" "${logged_step}" "${step:-none}" "${errors}" "${free}"
    done
  done < <(plan_nodes)
}

validate_plan_resources

case "${1:-}" in
  proxy-up) ensure_wandb_proxy "${2:?NODE is required}" true ;;
  proxy-resume-task) proxy_resume_task "${2:?TASK_ID is required}" ;;
  describe) describe ;;
  check)
    while IFS= read -r node; do check_node "${node}"; done < <(select_nodes "${2:-all}")
    ;;
  sync-code)
    while IFS= read -r node; do sync_code "${node}"; done < <(select_nodes "${2:-all}")
    ;;
  prepare)
    while IFS= read -r node; do prepare_node "${node}"; done < <(select_nodes "${2:-all}")
    ;;
  dry-run-plan) dry_run_plan start "${2:-all}" ;;
  dry-run-task) dry_run_one_task "${2:?TASK_ID is required}" start ;;
  resume-dry-run-plan) dry_run_plan resume ;;
  resume-dry-run-task) dry_run_one_task "${2:?TASK_ID is required}" resume "${3:-}" ;;
  fork-dry-run-task) fork_dry_run_one_task "${2:?TASK_ID is required}" "${3:?CHECKPOINT is required}" ;;
  start-plan) plan_action start "${2:-all}" ;;
  start-task) start_one_task "${2:?TASK_ID is required}" ;;
  resume-plan) plan_action resume ;;
  resume-task) resume_one_task "${2:?TASK_ID is required}" "${3:-}" ;;
  fork-task) fork_one_task "${2:?TASK_ID is required}" "${3:?CHECKPOINT is required}" ;;
  status) status ;;
  archive-f-checkpoints) exec bash "${plan_dir}/storage_guard.sh" archive ;;
  *) usage >&2; exit 2 ;;
esac
