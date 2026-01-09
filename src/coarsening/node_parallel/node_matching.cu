#include "coarsening/node_parallel/node_matching.cuh"

__global__ void nodeEdgeMatching(HyperedgeIdx *nodeMatchedEdge, NodeIdx *edgeStarts, NodeIdx *nodeList,
                                 HyperedgeIdx *nodeStarts, HyperedgeIdx *edgeList, NodeIdx numNodes) {
  // This algorithm parallelizes through the nodes.
  // Each node (thread) looks at associated hyperedges, and finds edge with smallest degree
  // this edge is the one that will be associated with the node, and nodes from the same hyperedge
  // will form a single supernode.
  size_t tx = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;
  for (size_t nodeIdx = tx; nodeIdx < numNodes; nodeIdx += thrInKer) {
    HyperedgeIdx minEdge    = 0;
    HyperedgeIdx minEdgeDeg = MAX_EDGE_IDX;
    // Iterate through hyperedges associated with this node
    for (HyperedgeIdx nodeEdgeIdx = nodeStarts[nodeIdx]; nodeEdgeIdx < nodeStarts[nodeIdx+1]; nodeEdgeIdx++) {
      // Calcuate degree (size) of hyperedge
      HyperedgeIdx edgeIdx = edgeList[nodeEdgeIdx];
      HyperedgeIdx edgeDeg = edgeStarts[edgeIdx+1] - edgeStarts[edgeIdx];
      // Update min if smaller degree (higher priority) hyperedge
      if (edgeDeg < minEdgeDeg) {
        minEdge    = edgeIdx;
        minEdgeDeg = edgeDeg;
      }
    }
    // Associate the node with the hyperedge of the smallest degree
    nodeMatchedEdge[nodeIdx] = minEdge;
  }

  return;
}
