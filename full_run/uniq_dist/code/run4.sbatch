#!/bin/bash
#SBATCH --job-name=uniq-top10-np30
#SBATCH --account=mtranc-wharton
#SBATCH --partition=genoa-std-mem
#SBATCH --qos=wharton-genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=45056M
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/vast/projects/mtranc/wharton/uniq_dist_20261123/logs/%x_%j.out
set -eo pipefail
source /etc/profile
module load anaconda3/2023.09-0
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
python -u /vast/projects/mtranc/wharton/uniq_dist_20261123/code/s4_top10_np30.py
