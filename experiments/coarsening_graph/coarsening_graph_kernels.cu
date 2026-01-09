#include "coarsening_graph/coarsening_graph_kernels.cuh"
#define BLKCSRSIZE 32


__global__ void supernodeSizeClamp (const GpuGraph g) {

  size_t tx = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;

  // We want to clamp the supernode sizes array, to the max value 1
  // since the supernodes are related to edge indices, we will then do
  // an exclusive scan to see which edges are not forming supernodes.
  // This exclusive scan will then allow us to normalize edge values.
  for (size_t edgeIdx = tx; edgeIdx < g.numEdges; edgeIdx += thrInKer) {
    g.supernodeSizes[edgeIdx] = g.supernodeSizes[edgeIdx] > 1 ? 0 : 1;
  }
}

// The idea is that a edge did not form a supernode if it's size 0,
// mark that as "non-super", and use that as an offset index to create the actual
// supernode indices.
__global__ void normalizeSupernodes(const GpuGraph g, const NodeIdx coarseCsrSize) {
  size_t tx = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;
  for (size_t adjIdx = tx; adjIdx < coarseCsrSize; adjIdx += thrInKer) {
    HyperedgeIdx supernode = g.coarseCsr[adjIdx];
    g.coarseCsr[adjIdx] = g.coarseCsr[adjIdx] - g.supernodeSizes[supernode];
  }

  return;
}

__global__ void addNodesToCsr(const GpuGraph g) {
  // If edge is not deleted, and it is determined that it is the first edge for that supernode,
  // we add it to the local block CSR, and then after all the threads are done we transfer
  // the results to the global CSR. We do not care about the order of the adjList entries, as
  // They will be sorted by edge index later anyways.
  __shared__ NodeIdx blkCsr[BLKCSRSIZE];
  __shared__ NodeIdx blkCsrEdge[BLKCSRSIZE];
  __shared__ uint32_t blkCsrPtr;
  __shared__ uint32_t oldGlbPtr;
  size_t tx = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;

  if (threadIdx.x == 0)
    blkCsrPtr = 0;
  __syncthreads();

  for (size_t adjIdx = tx; adjIdx < g.adjListSize; adjIdx += thrInKer) {
    // Edge deleted is the same as saying the size of the supernode associated
    // with that edge == the edge size, i.e. all nodes in the edge are part of the edge's
    // supernode.
    HyperedgeIdx edgeIdx = g.adjToEdge[adjIdx];
    HyperedgeIdx edgeSize = g.edgeStarts[edgeIdx+1] - g.edgeStarts[edgeIdx];
    bool edgeDeleted = (g.supernodeSizes[edgeIdx] == edgeSize);
    if (!edgeDeleted) {
      // Perform linear search to make sure this is the first instance of a supernode
      bool firstEdge = true;
      NodeIdx node = g.nodeList[adjIdx];
      NodeIdx supernode = g.nodeMatchedEdge[node];
      for (NodeIdx neighNodeIdx = g.edgeStarts[edgeIdx]; neighNodeIdx < adjIdx; neighNodeIdx++) {
        NodeIdx neighNode = g.nodeList[neighNodeIdx];
        if (supernode == g.nodeMatchedEdge[neighNode]) {
          firstEdge = false;
          break;
        }
      }
      // Add to either shared or global queue depending on fullness
      if (firstEdge) {
        uint32_t oldCsrPtr;
        if (firstEdge && blkCsrPtr < BLKCSRSIZE && (oldCsrPtr = atomicAdd(&blkCsrPtr, 1)) < BLKCSRSIZE) {
          blkCsr[oldCsrPtr] = supernode;
          blkCsrEdge[oldCsrPtr] = edgeIdx;
        }
        else {
          oldCsrPtr = atomicAdd(g.coarseCsrPtr, 1);
          g.coarseCsr[oldCsrPtr] = supernode;
          g.coarseCsrEdge[oldCsrPtr] = edgeIdx;
        }
      }
    }
  }

  // Add the blkCsr to the global CSR
  __syncthreads();
  if (threadIdx.x == 0)
    oldGlbPtr = atomicAdd(g.coarseCsrPtr, blkCsrPtr < BLKCSRSIZE ? blkCsrPtr : BLKCSRSIZE);
  for (uint32_t i = threadIdx.x; i < blkCsrPtr; i+= blockDim.x) {
    g.coarseCsr[oldGlbPtr+i] = blkCsr[i];
    g.coarseCsrEdge[oldGlbPtr+i] = blkCsrEdge[i];
  }

  return;
}

__global__ void addNodesToCsrNonShared(const GpuGraph g) {
  size_t tx = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;
  for (size_t adjIdx = tx; adjIdx < g.adjListSize; adjIdx += thrInKer) {
    // Edge deleted is the same as saying the size of the supernode associated
    // with that edge == the edge size, i.e. all nodes in the edge are part of the edge's
    // supernode.
    HyperedgeIdx edgeIdx = g.adjToEdge[adjIdx];
    HyperedgeIdx edgeSize = g.edgeStarts[edgeIdx+1] - g.edgeStarts[edgeIdx];
    // Perform linear search to make sure this is the first instance of a supernode
    bool firstEdge = true;
    NodeIdx node = g.nodeList[adjIdx];
    NodeIdx supernode = g.nodeMatchedEdge[node];
    for (NodeIdx neighNodeIdx = g.edgeStarts[edgeIdx]; neighNodeIdx < adjIdx; neighNodeIdx++) {
      NodeIdx neighNode = g.nodeList[neighNodeIdx];
      if (supernode == g.nodeMatchedEdge[neighNode]) {
        firstEdge = false;
        break;
      }
    }
    // Add node if first supernode instance in not deleted edge.
    if (firstEdge && (g.supernodeSizes[edgeIdx] != edgeSize)) {
      g.coarseCsr[adjIdx] = supernode;
      g.coarseCsrEdge[adjIdx] = edgeIdx;
    }
    else {
      g.coarseCsr[adjIdx] = MAX_EDGE_IDX;
      g.coarseCsrEdge[adjIdx] = MAX_EDGE_IDX;
    }
  }
}
