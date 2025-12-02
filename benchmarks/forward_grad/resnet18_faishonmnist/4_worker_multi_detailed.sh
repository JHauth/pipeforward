#!/bin/bash

#SBATCH --job-name=resnet18-faishonmnist-4-multi-benchmark-detailed
#SBATCH --partition=normal
#SBATCH --time=10:00
#SBATCH --mail-type=ALL
#SBATCH --output="job-output-faishonmnist-4-multi-resnet18-detailed"
#SBATCH --error="job-error-faishonmnist-4-multi-resnet18-detailed"
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:full:4
#SBATCH --nodes=1
#SBATCH --ntasks=4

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

srun python ./benchmarks/forward_grad/resnet18_faishonmnist/multi.py --lr 5e-6 --wd 0.9 --momentum 5e-4 --detailed
