#!/bin/bash

#SBATCH --job-name=test_gpu
#SBATCH --partition=normal
#SBATCH --gres=gpu:1g.5gb:1 # number of requested GPUs (GPU nodes shared between multiple jobs)
#SBATCH --time=5:00 # wall-clock time limit
#SBATCH --nodes=1
#SBATCH --mail-type=ALL
#SBATCH --output="job-output-print"
#SBATCH --error="job-error-print"

export VENVDIR=./.venv            
export PYDIR=./src          

# Set up modules.
module purge                     
module load compiler/gnu/13    
module load mpi/openmpi/4.1
module load devel/cuda/12.4

source ${VENVDIR}/bin/activate
pip install -e .

python -u ./benchmarks/forward_grad/resnet152/print_model.py
