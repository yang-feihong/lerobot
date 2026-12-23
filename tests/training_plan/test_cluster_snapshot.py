"""Host-side preflight must ship both domain and task identity contracts."""

import subprocess
from pathlib import Path


def test_snapshot_contains_domain_contract_and_resolves_outside_container(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    source = (repo / "training_plan/cluster.sh").read_text()
    function = source.split("snapshot_file_list() {", 1)[1].split("\n}\n", 1)[0]
    result = subprocess.run(
        ["bash", "-c", 'repo_root="$1"; training_jobs_rel=training_plan/training_jobs.json; '
         "snapshot_file_list() {" + function + "\n}\nsnapshot_file_list", "test", str(repo)],
        check=True, capture_output=True,
    )
    paths = result.stdout.decode().split("\0")
    assert "src/lerobot/data_domains.py" in paths
    assert "src/lerobot/semantic_tasks.py" in paths
    assert "src/lerobot/common/distributed_preprocessing.py" in paths
    launcher=(repo/'train_vla_pi05.sh').read_text()
    assert 'from lerobot.utils.command_reference import configure_command_reference' in launcher
    assert 'from lerobot.scripts.pi05_sampling import prepare_flow_noise' in launcher
    for path in (
        "src/lerobot/policies/pi05/ee_reference_contract.py",
        "src/lerobot/policies/pi05/legacy_command_checkpoints.json",
        "src/lerobot/policies/pi05/command_memory.py",
        "src/lerobot/utils/command_reference.py",
        "src/lerobot/datasets/state_history_sampling.py",
        "src/lerobot/scripts/pi05_sampling.py",
    ):
        assert path in paths
    for name in paths:
        if not name or not (name.startswith("training_plan/") or name in {
            "src/lerobot/data_domains.py", "src/lerobot/semantic_tasks.py"
        }):
            continue
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((repo / name).read_bytes())
    subprocess.run(
        ["python3", "-S", str(tmp_path / "training_plan/resolve_dataset.py"),
         "--task", "staff1_stage2_full_mem", "--request-only"],
        check=True, capture_output=True,
    )


def test_task_environment_is_shipped_and_used_by_all_remote_launch_modes():
    repo = Path(__file__).resolve().parents[2]
    source = (repo / "training_plan/cluster.sh").read_text()
    function = source.split("snapshot_file_list() {", 1)[1].split("\n}\n", 1)[0]
    result = subprocess.run(
        ["bash", "-c", 'repo_root="$1"; training_jobs_rel=training_plan/training_jobs.json; '
         'training_env_rel=training_plan/push_stage2_1019_200k.env; '
         "snapshot_file_list() {" + function + "\n}\nsnapshot_file_list", "test", str(repo)],
        check=True, capture_output=True,
    )
    assert "training_plan/push_stage2_1019_200k.env" in result.stdout.decode().split("\0")
    launches = [line for line in source.splitlines()
                if "printf -v command_q" in line and 'bash "${code}/training_plan/launch.sh"' in line]
    assert len(launches) == 6
    assert all('"ENV_FILE=${code}/${training_env_rel}"' in line for line in launches)
