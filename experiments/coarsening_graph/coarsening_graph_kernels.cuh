#pragma once
#include "graph/graph.hpp"

__global__ void supernodeSizeClamp (const GpuGraph g);
__global__ void normalizeSupernodes(const GpuGraph g, const NodeIdx coarseCsrSize);
__global__ void addNodesToCsr(const GpuGraph g);
__global__ void addNodesToCsrNonShared(const GpuGraph g);
