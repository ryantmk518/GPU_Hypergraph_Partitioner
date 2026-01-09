#include "hypergraph.h"

__device__ __inline__ unsigned int hash (edge_idx_t edge) {
  unsigned long int seed = val * 1103515245 + 12345;
  return ((edge_idx_t)(seed / 65536) % 32768);
}

__global__ void nodeEdgeMatching(node_t *const nodes, const size_t numEdges, const size_t numNodes,            // Node list, Edge/Node Counts
                                 const edge_start_idx_t *const edgeStarts, const node_idx_t *const nodeList) { // hGraph CSR

  uint32_t tx       = blockDim.x * blockIdx.x + threadIdx.x;
  uint32_t thrInKer = gridDim.x * blockDim.x;

  // Initialize node data structures
  for (uint64_t nodeIdx = tx; nodeIdx < numNodes; nodeIdx += thrInKer) {
    nodes[nodeIdx].edge     = MAXINT;
    nodes[nodeIdx].parent   = MAXINT;
    nodes[nodeIdx].priority = MAXINT;
    nodes[nodeIdx].rand     = MAXINT;
    nodes[nodeIdx].matched  = 0;
  }

  __sync_threads();

  // Assign first priority
  for (edge_idx_t edgeIdx = tx; edgeIdx < numEdges; edgeIdx += thrInKer) {
    node_idx_t *edgeNodeList  = edgeNodeLists+edgeNodeStarts[edgeIdx];
    size_t edgeSize           = edgeNodeStarts[edgeIdx+1] - edgeNodeStarts[edgeIdx];
    unsigned int edgePriority = edgeSize;

    edge_t *edge   = edges[edgeIdx];

    for (node_idx_t nodeIdx = 0; nodeIdx < edge_size; nodeIdx++) {
      node_t *node = nodes[edgeNodeList[nodeIdx]];
      atomicMin(&(node->priority), edgeSize);
    }
  }

  __sync_threads();

  // Assign second priority
  for (edge_idx_t edgeIdx = tx; edgeIdx < numEdges; edgeIdx += thrInKer) {
    node_idx_t *edgeNodeList = edgeNodeLists+edgeNodeStarts[edgeIdx];
    edge_t *edge             = edges[edgeIdx];
    size_t edgeSize           = edgeNodeStarts[edgeIdx+1] - edgeNodeStarts[edgeIdx];
    unsigned int edgePriority = edgeSize;
    unsigned int edgeRand    = hash(edgeIdx);

    for (node_idx_t nodeIdx = 0; nodeIdx < edge_size; nodeIdx++) {
      node_t *node       = nodes[edgeNodeList[nodeIdx]];
      if (edgePriority <= node->priority) {
        atomicMin(&(node->rand), edgeRand);
      }
    }
  }

  __sync_threads();

  // Node to hyperedge mapping
  for (edge_idx_t edgeIdx = tx; edgeIdx < numEdges; edgeIdx += thrInKer) {
    node_idx_t *edgeNodeList = edgeNodeLists+edgeNodeStarts[edgeIdx];
    edge_t *edge             = edges[edgeIdx];
    size_t edgeSize          = edgeNodeStarts[edgeIdx+1] - edgeNodeStarts[edgeIdx];
    unsigned int edgeRand    = hash(edgeIdx);

    for (node_idx_t nodeIdx = 0; nodeIdx < edgeSize; nodeIdx++) {
      node_t *node       = nodes[edgeNodeList[nodeIdx]];
      if (edgeRand == node->rand) {
        atomicMin(&(node->edgeIdx), edgeIdx);
      }
    }
  }

  __sync_threads();

  return;
}
