#include "coarsening/matching.cuh"

// Goes through the adjList, and the edge associated with that adjList entry atomicMins
// its degree with the node indexed list of matched degrees.
// Thus at the end, we will have a map from nodeIdx to minimum degree edge size
__global__ void calcEdgeDegForAdj(HyperedgeIdx numEdges, HyperedgeIdx *adjToEdge, NodeIdx *edgeStarts, NodeIdx *nodeList, HyperedgeIdx *nodeEdgeMinDeg) {
  size_t tx = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;
  for (size_t adjListIdx = tx; adjListIdx < edgeStarts[numEdges]; adjListIdx += thrInKer) {
    HyperedgeIdx edgeIdx = adjToEdge[adjListIdx];
    HyperedgeIdx edgeSize = edgeStarts[edgeIdx+1] - edgeStarts[edgeIdx];
    NodeIdx nodeIdx = nodeList[adjListIdx];
    atomicMin(nodeEdgeMinDeg+nodeIdx, edgeSize);
  }
}

// This is used to convert degree edge size into actual edge idx.
// Ties are broken by the edge idx (smaller is better)
__global__ void calcEdgeIdForAdj(HyperedgeIdx numEdges, HyperedgeIdx *adjToEdge, NodeIdx *edgeStarts, NodeIdx *nodeList, HyperedgeIdx *nodeEdgeMinDeg, HyperedgeIdx *nodeMatchedEdge) {
  size_t tx = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = blockDim.x * gridDim.x;
  for (size_t adjListIdx = tx; adjListIdx < edgeStarts[numEdges]; adjListIdx += thrInKer) {
    HyperedgeIdx edgeIdx = adjToEdge[adjListIdx];
    HyperedgeIdx edgeSize = edgeStarts[edgeIdx+1] - edgeStarts[edgeIdx];
    NodeIdx nodeIdx = nodeList[adjListIdx];
    if (nodeEdgeMinDeg[nodeIdx] == edgeSize)
      atomicMin(nodeMatchedEdge+nodeIdx, edgeIdx);
  }
}
