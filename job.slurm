#!/bin/bash
#SBATCH --job-name="hgpartition"
#SBATCH --output="partitioner.out"
#SBATCH --partition=gpuA40x4
#SBATCH --mem=1G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint="scratch"
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --account=bche-delta-gpu
#SBATCH -t 00:05:00

module reset
module load cuda

echo -e "job $SLURM_JOBID is starting on `hostname`\n\n"
srun ./build/partitioner benchmarks/Titan23_benchmark/directrf.hgr >> partitioner.out
# srun ./build/partitioner benchmarks/Titan23_benchmark/sparcT1_chip2.hgr >> partitioner.out
