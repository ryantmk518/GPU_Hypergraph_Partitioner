#include "coarsening_supernode/coarsening_supernode_kernels.cuh"
// Since the supernode indicies are associated with the edge indices,
// we are going to re-use the nodeMatchedEdge array as a nodeToSupernode
// array.
__global__ void calcSupernodeWeights(const GpuGraph g) {
  size_t tx = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;
  for (size_t nodeIdx = tx; nodeIdx < g.numNodes; nodeIdx += thrInKer) {
    NodeIdx supernode = g.nodeMatchedEdge[nodeIdx];
    atomicAdd(g.supernodeSizes+supernode, 1);
  }
  return;
}

__global__ void mergeSingletons(const GpuGraph g) {
  size_t tx = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;
  for (size_t adjIdx = tx; adjIdx < g.adjListSize; adjIdx += thrInKer) {
    HyperedgeIdx edgeIdx = g.nodeMatchedEdge[g.nodeList[adjIdx]];
    NodeIdx supernodeSize = g.supernodeSizes[edgeIdx];
    // See if there's another node we can merge with, we guarantee that there's no other singletons
    // in this edge, as otherwise we would have merged into a single node already.
    if (supernodeSize == 1) {
      NodeIdx minSupernodeSize = MAX_NODE_IDX;
      NodeIdx minSupernodeIdx = edgeIdx;
      for (size_t neighAdjIdx = g.edgeStarts[edgeIdx]; neighAdjIdx < g.edgeStarts[edgeIdx+1]; neighAdjIdx++) {
        NodeIdx neighSupernode = g.nodeMatchedEdge[g.nodeList[neighAdjIdx]];
        if (adjIdx != neighAdjIdx && g.supernodeSizes[neighSupernode] < minSupernodeSize) {
          minSupernodeSize = g.supernodeSizes[neighSupernode];
          minSupernodeIdx = neighSupernode;
        }
      }
      NodeIdx nodeIdx = g.nodeList[adjIdx];
      // If we found a candidate then merge into that candidate
      if (minSupernodeSize != MAX_NODE_IDX) {
        // Mark this supernode as empty now
        g.supernodeSizes[g.nodeMatchedEdge[nodeIdx]] = 0;
        g.nodeMatchedEdge[nodeIdx] = minSupernodeIdx;
      }
    }
  }
  return;
}
