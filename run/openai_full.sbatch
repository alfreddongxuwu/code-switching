#!/bin/bash -l
# Submit from the repository root. Pass local scheduling options to sbatch.
#SBATCH --job-name=cs_gpt_full
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --output=logs/openai_full_%j.out
#SBATCH --error=logs/openai_full_%j.err

set -euo pipefail
umask 077
project_dir="${CS_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
[[ $(pwd -P) == "$project_dir" ]] || exit 2
python3 -u scripts/run_full_openai.py
