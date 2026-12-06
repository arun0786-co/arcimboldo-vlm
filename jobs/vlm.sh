#!/bin/bash
# vlm shards on a 2080 ti. arguments go to scripts/vlm_run.py, e.g.
#   ada-connect submit --push jobs/vlm.sh --mode choice --budgets 64,256,1024 --shard 0/4 --out outputs/vlm2/qwen3/choice_0.jsonl
# several runs in one job (fewer slots under the per-user submit limit): separate them with ::
#SBATCH --job-name=arcim-vlm
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH --exclude=gnode042,gnode053,gnode066
#SBATCH -c 6
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.out

set -uo pipefail
source /home2/arun0786/envs/research/bin/activate
export HF_HOME=/home2/arun0786/.cache/huggingface
# the token stored in HF_HOME has expired; with it public downloads fail with 401.
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
export PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /ssd_scratch /scratch /tmp 2>/dev/null | tail -n +2
python -c "import torch, transformers; torch.zeros(1).cuda(); print('torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name())" || exit 3
rc=0
run=()
for a in "$@" ::; do
    if [ "$a" = "::" ]; then
        if [ ${#run[@]} -gt 0 ]; then
            echo "run: ${run[*]}"
            python scripts/vlm_run.py "${run[@]}" || rc=$?
        fi
        run=()
    else
        run+=("$a")
    fi
done
echo "exit $rc, done $(date)"
exit $rc
