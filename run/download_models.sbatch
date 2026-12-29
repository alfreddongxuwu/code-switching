#!/bin/bash -l
# Submit from the repository root. Pass local scheduling options to sbatch.
#SBATCH --job-name=cs_download
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/download_%j.out
#SBATCH --error=logs/download_%j.err

set -euo pipefail
umask 077
project_dir="${CS_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
[[ $(pwd -P) == "$project_dir" ]] || exit 2
python3 - <<'PY'
from pathlib import Path
root = Path.cwd()
assert root.resolve(strict=True) == root
for name in ['ollama_models', 'logs', '.runtime', 'outputs']:
    path = root / name
    path.resolve().relative_to(root)
    assert not path.is_symlink(), path
PY

: "${OLLAMA_IMG:?Set OLLAMA_IMG to the local Ollama container image}"
export OLLAMA_MODELS="$project_dir/ollama_models"
runtime_dir="$project_dir/.runtime/download_${SLURM_JOB_ID}"
runtime_home="$runtime_dir/home"
export APPTAINER_CACHEDIR="$runtime_dir/cache"
export APPTAINER_TMPDIR="$runtime_dir/tmp"
mkdir -p "$OLLAMA_MODELS" "$runtime_home" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
port=$(python3 - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    print(sock.getsockname()[1])
PY
)

server_pid=
cleanup() {
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

apptainer exec --cleanenv --home "$runtime_home" \
    --bind "$project_dir:$project_dir" \
    --env "OLLAMA_MODELS=$OLLAMA_MODELS,OLLAMA_HOST=127.0.0.1:$port" \
    "$OLLAMA_IMG" ollama serve > "$project_dir/logs/ollama_download_${SLURM_JOB_ID}.log" 2>&1 &
server_pid=$!
python3 -u scripts/download_ollama_models.py --port "$port"
