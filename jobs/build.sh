#!/bin/bash
# build the 20-silhouette stimulus set on ada (cpu job, downloads coco pieces from the node).
#   ada-connect submit --push jobs/build.sh
#SBATCH --job-name=arcim-build
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --exclude=gnode042,gnode053
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.out

set -euo pipefail
source /home2/arun0786/envs/research/bin/activate
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
export PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname), $(date)"
python scripts/build_stimuli.py --root data --n-sil 5 --n-extra-sil 15
(cd data/stimuli && md5sum *.png manifest.jsonl) > data/stimuli_md5.txt
(cd data/assets && md5sum masks/*.png parts/*.png) > data/assets_md5.txt
du -sh data/*
echo "done $(date)"
