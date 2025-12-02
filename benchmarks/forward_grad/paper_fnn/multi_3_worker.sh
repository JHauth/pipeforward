#!/bin/bash

#SBATCH --job-name=fnn-multi-benchmark
#SBATCH --partition=normal
#SBATCH --time=40:00
#SBATCH --mail-type=ALL
#SBATCH --output="job-output-multi-3-worker-fnn"
#SBATCH --error="job-error-multi-3-worker-fnn"
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:full:3
#SBATCH --nodes=1
#SBATCH --ntasks=3


export VENVDIR=./.venv            
export PYDIR=./src          

# Set up modules.
module purge                     
module load compiler/gnu/13    
module load devel/cuda/12.4

source ${VENVDIR}/bin/activate
pip install -e .

export MASTER_PORT=29500
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)

srun python ./benchmarks/forward_grad/paper_fnn/multi.py --lr 2e-4 --scheduler 8e-5
# srun python ./benchmarks/forward_grad/paper_fnn/multi.py --lr 2e-4 --scheduler 3e-5
