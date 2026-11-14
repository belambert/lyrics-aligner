#!/bin/bash
# Run one alignment on the GPU through Slurm; arguments go to `lyrics-aligner align`.
#SBATCH --job-name=align
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x-%j.log
source ~/.profile  # for HF_TOKEN; before strict mode, which it trips
set -euo pipefail
exec uv run lyrics-aligner align "$@"
