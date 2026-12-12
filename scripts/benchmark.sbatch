#!/bin/bash
# Run one benchmark on the GPU through Slurm; arguments go to `lyrics-aligner benchmark`.
#SBATCH --job-name=benchmark
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x-%j.log
source ~/.profile  # for HF_TOKEN; before strict mode, which it trips
set -euo pipefail
exec uv run lyrics-aligner benchmark "$@"
