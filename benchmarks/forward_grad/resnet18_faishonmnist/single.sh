#!/bin/bash

#SBATCH --job-name=resnet18-faishonmnist-single-benchmark
#SBATCH --partition=normal
#SBATCH --time=90:00
#SBATCH --mail-type=ALL
#SBATCH --output="job-output--faishonmnistsingle-resnet18"
#SBATCH --error="job-error-faishonmnist-single-resnet18"
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:full:1
#SBATCH --nodes=1
#SBATCH --ntasks=1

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

srun python ./benchmarks/forward_grad/resnet18_faishonmnist/single.py --lr 5e-6 --wd 0.9 --momentum 5e-4
