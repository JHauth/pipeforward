# Forward Pipeline
Framework to run arbitrary forward-only learning methods. 
Implemented with PyTorch.

## Setup
Create virtual environment  
`python -m venv .venv`  
Activate virtual environment  
`source .venv/bin/activate`  
Install requirements  
`pip install -r requirements.txt`  
Add pipeforward module  
`pip install -e .`

## Examples and Benchmarks
To run any example or benchmark slurm job be sure to call the .sh file from the root directory, otherwise references will not work properly.
Example:  
`sbatch examples/basic_net_pipe.sh`