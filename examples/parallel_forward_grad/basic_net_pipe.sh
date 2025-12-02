#!/bin/bash

#SBATCH --job-name=resnet18-basic-net-pipe
#SBATCH --partition=normal
#SBATCH --time=30:00
#SBATCH --mail-type=ALL
#SBATCH --output="job-output-basic-net-pipe"
#SBATCH --error="job-error-basic-net-pipe"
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

srun python ./examples/parallel_forward_grad/basic_net_pipe.py
