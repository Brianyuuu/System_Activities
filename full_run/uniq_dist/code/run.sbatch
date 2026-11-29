#!/bin/bash
#SBATCH --job-name=uniq-dist
#SBATCH --account=mtranc-wharton
#SBATCH --partition=genoa-std-mem
#SBATCH --qos=wharton-genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=45056M
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=/vast/projects/mtranc/wharton/uniq_dist_20261123/logs/%x_%j.out
set -eo pipefail
source /etc/profile
W=/vast/projects/mtranc/wharton/uniq_dist_20261123
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
module load anaconda3/2023.09-0
python -u $W/code/s0_hits.py
module purge 2>/dev/null || true
env PYTHONPATH=/vast/projects/mtranc/wharton/gemini_pairs/_pipeline/python_lib OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -u $W/code/s1_vectors.py
source /etc/profile; module load anaconda3/2023.09-0
python -u $W/code/s2_dist.py
