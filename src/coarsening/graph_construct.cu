#include "coarsening/graph_construct.cuh"

__global__ void calcEdgeDeleted(HyperedgeIdx numEdges, NodeIdx *edgeStarts, uint32_t *edgeNoMatch, uint32_t *edgeNoMatchScan, NodeIdx *supernodeWeights, uint32_t *edgeDeleted) {
  uint32_t tx       = blockDim.x * blockIdx.x + threadIdx.x;
  uint32_t thrInKer = gridDim.x * blockDim.x;

  for (uint64_t edgeIdx = tx; edgeIdx < numEdges; edgeIdx += thrInKer) {
    HyperedgeIdx supernode = edgeIdx - edgeNoMatchScan[edgeIdx];
    HyperedgeIdx edgeSize = edgeStarts[edgeIdx+1] - edgeStarts[edgeIdx];
    edgeDeleted[edgeIdx] = (!edgeNoMatch[edgeIdx] && supernodeWeights[supernode] == edgeSize) ? 1 : 0;
  }
  return;
}

__global__ void findFirstSupernode(HyperedgeIdx *adjIdxToEdgeIdx, NodeIdx *nodeToSupernode, HyperedgeIdx *edgeStarts, NodeIdx *nodeList, HyperedgeIdx numEdges,
                                   uint32_t *candSupernodes, uint32_t *edgeDeleted) { // Candidate supernode if first instance of supernode in edge

  size_t tx = blockIdx.x * blockDim.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;

  for (NodeIdx adjIdx = tx; adjIdx < edgeStarts[numEdges]; adjIdx += thrInKer) {
    // The thread is associated with an adjListIdx, and searches its edge from the beginning of the edge to just before its entry
    // to make sure it's the first entry with that supernode in the edge
    HyperedgeIdx edge = adjIdxToEdgeIdx[adjIdx];
    NodeIdx node = nodeList[adjIdx];
    NodeIdx edgeNodeStart = edgeStarts[edge];
    NodeIdx edgeNodeEnd = adjIdx;

    uint8_t firstNodeInEdge = !edgeDeleted[edge];
    // Make sure this node is the first node to have this supernode in this non-deleted edge
    for (NodeIdx nodeListIdx = edgeNodeStart; nodeListIdx < edgeNodeEnd; nodeListIdx++) {
      NodeIdx otherNode = nodeList[nodeListIdx];
      if (nodeToSupernode[otherNode] == nodeToSupernode[node]) {
        firstNodeInEdge = 0;
        break;
      }
    }
    candSupernodes[adjIdx] = firstNodeInEdge;
  }
  return;
}


__global__ void createCoarseCsr(NodeIdx *edgeStarts, NodeIdx *nodeList, HyperedgeIdx *adjToEdge,                     // Fine Graph
                                uint32_t *candSupernodes, NodeIdx *candSupernodesScan, NodeIdx *nodeToSupernode,     // Coase graph node information
                                HyperedgeIdx numEdges, HyperedgeIdx *edgeDeletedScan, uint32_t *edgeDeleted,         // Coarse graph edge information
                                NodeIdx *coarseEdgeStarts, NodeIdx *coarseNodeList, HyperedgeIdx *coarseAdjToEdge) { // Coarse graph CSR

  size_t tx = blockIdx.x * blockDim.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;

  // Cooperatively load old CSR into new CSR after converting from candidate nodes to supernode
  for (NodeIdx adjIdx = tx; adjIdx < edgeStarts[numEdges]; adjIdx += thrInKer) {
    if (candSupernodes[adjIdx]) {
      coarseNodeList[candSupernodesScan[adjIdx]-1] = nodeToSupernode[nodeList[adjIdx]];
      coarseAdjToEdge[candSupernodesScan[adjIdx]-1] = adjToEdge[adjIdx];
    }
  }

  // Candidate super nodes indicate at start of edge how many candidate nodes before it, equivalent to the starting idx of this edge.
  // Thus, if this edge is not deleted, we set the edge idx to that value, we use the deleted edge scan value to offset the edge csr.
  for (HyperedgeIdx edgeIdx = tx; edgeIdx < numEdges; edgeIdx += thrInKer)
    if (!edgeDeleted[edgeIdx] || edgeIdx == numEdges)
      coarseEdgeStarts[edgeIdx - edgeDeletedScan[edgeIdx]] = candSupernodesScan[edgeStarts[edgeIdx]] - 1;

  if (tx == 0)
    coarseEdgeStarts[numEdges - edgeDeletedScan[numEdges-1]] = candSupernodesScan[edgeStarts[numEdges]-1];

  return;
}
