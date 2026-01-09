#include "supernode_list.cuh"

// We need edgeNoMatch to start as 1, since memcpy is byte copying rather than uint32_t copies this is required.
__global__ void loadEdgeNoMatch(HyperedgeIdx numEdges, uint32_t *edgeNoMatch) {
  size_t tx       = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = gridDim.x * blockDim.x;
  for (HyperedgeIdx edge = tx; edge < numEdges; edge += thrInKer) {
    edgeNoMatch[edge] = 1;
  }
  return;
}

// Start out with all the edgeNoMatch being 1, if we find that any node in the adjList associated with this edge
// is matched with this edge, then the edge has a match and and we set edgeNoMatch to 0
__global__ void calcEdgeNoMatch(HyperedgeIdx numEdges, HyperedgeIdx *nodeMatchedEdge, NodeIdx *edgeStarts, NodeIdx *nodeList, HyperedgeIdx *adjToEdge, uint32_t *edgeNoMatch) {
  size_t tx       = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = gridDim.x * blockDim.x;

  for (size_t adjListIdx = tx; adjListIdx < edgeStarts[numEdges]; adjListIdx += thrInKer) {
    HyperedgeIdx edge = adjToEdge[adjListIdx];
    if (nodeMatchedEdge[nodeList[adjListIdx]] == edge)
      edgeNoMatch[edge] = 0;
  }
  return;
}

// Supernode indices are their edge numbers, minus the number of edges preceding them that have no supernodes.
// That way there is no gap in supernode indices if a edge is not associated with a supenode (0 nodes matched with it)
// This is done so that the nodes range from 1 to numCoarsenedNodes
__global__ void mapNodeToSupernode(HyperedgeIdx numNodes, HyperedgeIdx *nodeMatchedEdge, uint32_t *edgeNoMatchScan,
                                   NodeIdx *nodeWeights, NodeIdx *nodeToSupernode, NodeIdx *supernodeWeights) {
  size_t tx       = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = gridDim.x * blockDim.x;

  for (size_t node = tx; node < numNodes; node += thrInKer) {
    HyperedgeIdx edge = nodeMatchedEdge[node];
    NodeIdx supernode     = edge - edgeNoMatchScan[edge];
    nodeToSupernode[node] = supernode;
    atomicAdd(supernodeWeights+supernode, nodeWeights[node]);
  }

  return;
}
