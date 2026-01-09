#pragma once
#include "graph/graph.hpp"

__global__ void calcEdgeDegForAdj(const GpuGraph g);
__global__ void calcEdgeIdForAdj(const GpuGraph g);
__global__ void calcEdgeIdForAdjNonDeterm(const GpuGraph g);

__global__ void createNodeCsr(const GpuGraph g);
__global__ void nodeEdgeMatching(const GpuGraph g);
