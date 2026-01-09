#pragma once
#include "graph/graph.hpp"
__global__ void mergeSingletons(const GpuGraph g);
__global__ void calcSupernodeWeights(const GpuGraph g);
