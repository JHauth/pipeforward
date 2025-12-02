#!/bin/bash

#SBATCH --job-name=resnet152-3-worker-multi-benchmark
#SBATCH --partition=normal
#SBATCH --time=90:00
#SBATCH --mail-type=ALL
#SBATCH --output="job-output-3-worker-multi-resnet152"
#SBATCH --error="job-error-3-worker-multi-resnet152"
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
module load mpi/openmpi/4.1
module load devel/cuda/12.4

source ${VENVDIR}/bin/activate
pip install -e .

export MASTER_PORT=29500
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)

srun python ./benchmarks/forward_grad/resnet152_fashionmnist/multi.py --lr 2e-6
