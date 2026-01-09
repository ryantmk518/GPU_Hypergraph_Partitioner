#!/bin/bash
srun --partition=gpuA40x4 --mem=4G --nodes=1 --ntasks-per-node=1 --cpus-per-task=1 --gpus-per-node=1 --constraint="scratch" --gpu-bind=closest --account=bche-delta-gpu -t 01:00:00 --pty bash
