#include "coarsening_matching/coarsening_matching_kernels.cuh"

//-------------------
// Node List Parallel
//-------------------
// This algorithm creates the nodeStarts CSR array.
// If the node index of the next entry is different, this is the end of the node.
// The end of this node is the start of the next node -1.
// Thus you write into the next node entry of this adjIdx - 1.
__global__ void createNodeCsr(const GpuGraph g) {
  size_t tx = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;
  for (size_t adjIdx = tx; adjIdx < g.adjListSize-1; adjIdx += thrInKer) {
    if (g.sortedNodeList[adjIdx] != g.sortedNodeList[adjIdx+1])
      g.nodeStarts[g.sortedNodeList[adjIdx]+1] = adjIdx+1;
  }
  // Load the first and last entry of the start list indices
  if (tx == 0)
    g.nodeStarts[0] = 0;
  if (tx == 1)
    g.nodeStarts[g.numNodes] = g.adjListSize;

  return;
}

// This algorithm parallelizes through the nodes.
// Each node (thread) looks at associated hyperedges, and finds edge with smallest degree
// this edge is the one that will be associated with the node, and nodes from the same hyperedge
// will form a single supernode.
__global__ void nodeEdgeMatching(const GpuGraph g) {
  size_t tx = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;
  for (size_t nodeIdx = tx; nodeIdx < g.numNodes; nodeIdx += thrInKer) {
    HyperedgeIdx minEdge    = 0;
    HyperedgeIdx minEdgeDeg = MAX_EDGE_IDX;
    // Iterate through hyperedges associated with this node
    for (HyperedgeIdx nodeEdgeIdx = g.nodeStarts[nodeIdx]; nodeEdgeIdx < g.nodeStarts[nodeIdx+1]; nodeEdgeIdx++) {
      // Calcuate degree (size) of hyperedge
      HyperedgeIdx edgeIdx = g.edgeList[nodeEdgeIdx];
      HyperedgeIdx edgeDeg = g.edgeStarts[edgeIdx+1] - g.edgeStarts[edgeIdx];
      // Update min if smaller degree (higher priority) hyperedge
      if (edgeDeg < minEdgeDeg) {
        minEdge    = edgeIdx;
        minEdgeDeg = edgeDeg;
      }
    }
    // Associate the node with the hyperedge of the smallest degree
    g.nodeMatchedEdge[nodeIdx] = minEdge;
  }
  return;
}

//------------------------
// Adjacency List Parallel
//------------------------

// Goes through the adjList, and the edge associated with that adjList entry atomicMins
// its degree with the node indexed list of matched degrees.
// Thus at the end, we will have a map from nodeIdx to minimum degree edge size
__global__ void calcEdgeDegForAdj(const GpuGraph g) {
  size_t tx = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;
  for (size_t adjListIdx = tx; adjListIdx < g.edgeStarts[g.numEdges]; adjListIdx += thrInKer) {
    HyperedgeIdx edgeIdx = g.adjToEdge[adjListIdx];
    HyperedgeIdx edgeSize = g.edgeStarts[edgeIdx+1] - g.edgeStarts[edgeIdx];
    NodeIdx nodeIdx = g.nodeList[adjListIdx];
    atomicMin(g.nodeEdgeMinDeg+nodeIdx, edgeSize);
  }
}

// This is used to convert degree edge size into actual edge idx.
// Ties are broken by the edge idx (smaller is better)
__global__ void calcEdgeIdForAdj(const GpuGraph g) {
  size_t tx = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;
  for (size_t adjListIdx = tx; adjListIdx < g.edgeStarts[g.numEdges]; adjListIdx += thrInKer) {
    HyperedgeIdx edgeIdx = g.adjToEdge[adjListIdx];
    HyperedgeIdx edgeSize = g.edgeStarts[edgeIdx+1] - g.edgeStarts[edgeIdx];
    NodeIdx nodeIdx = g.nodeList[adjListIdx];
    if (g.nodeEdgeMinDeg[nodeIdx] == edgeSize)
      atomicMin(g.nodeMatchedEdge+nodeIdx, edgeIdx);
  }
}
__global__ void calcEdgeIdForAdjNonDeterm(const GpuGraph g) {
  size_t tx = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;
  for (size_t adjListIdx = tx; adjListIdx < g.edgeStarts[g.numEdges]; adjListIdx += thrInKer) {
    HyperedgeIdx edgeIdx = g.adjToEdge[adjListIdx];
    HyperedgeIdx edgeSize = g.edgeStarts[edgeIdx+1] - g.edgeStarts[edgeIdx];
    NodeIdx nodeIdx = g.nodeList[adjListIdx];
    if (g.nodeEdgeMinDeg[nodeIdx] == edgeSize)
      g.nodeMatchedEdge[nodeIdx] = edgeIdx;
  }
}
