#include "coarsening_supernode.cuh"

void runCoarsenOnce(unsigned int blockSize, unsigned int numBlocks, std::string graphName) {
  Graph inputGraph(graphName);

  HyperedgeIdx numEdges = inputGraph.num_hyperedges;
  NodeIdx numNodes = inputGraph.num_nodes;
  size_t adjListSize = inputGraph.hyperedge_to_nodes_col_idx.size();

  NodeIdx *edgeStarts;
  NodeIdx *nodeList;
  NodeIdx *nodeWeights;
  HyperedgeIdx *adjToEdge;
  HyperedgeIdx *nodeMatchedEdge;
  HyperedgeIdx *nodeEdgeMinDeg;
  uint32_t *edgeNoMatch;
  HyperedgeIdx *edgeNoMatchScan;
  NodeIdx *supernodeWeights;
  NodeIdx *nodeToSupernode;
  uint32_t *candSupernodes;
  uint32_t *candSupernodesScan;
  uint32_t *edgeDeleted;
  uint32_t *edgeDeletedScan;
  NodeIdx *coarseEdgeStarts;
  NodeIdx *coarseNodeList;
  HyperedgeIdx *coarseAdjToEdge;

  // Allocate and load graph from the input graph
  alloc_graph(numEdges, numNodes, adjListSize,
              &edgeStarts, &nodeList, &nodeWeights, &adjToEdge);
  alloc_coarsener(numEdges, numNodes, adjListSize,
                  &nodeMatchedEdge, &nodeEdgeMinDeg, &edgeNoMatch, &edgeNoMatchScan,
                  &supernodeWeights, &nodeToSupernode, &candSupernodes, &candSupernodesScan,
                  &edgeDeleted, &edgeDeletedScan, &coarseEdgeStarts, &coarseNodeList, &coarseAdjToEdge);

  load_graph_from_graph(&inputGraph, numEdges, adjListSize, edgeStarts, nodeList, nodeWeights, adjToEdge);

  // Add top level graph pointers to the list of pointers
  HyperedgeIdx coarseNumEdges;
  NodeIdx coarseNumNodes;
  size_t coarseAdjListSize;

  // This also updates numNodes, and numEdges to be the coarse version
  coarsenOnce(numEdges, numNodes, adjListSize,
              edgeStarts, nodeList, nodeWeights, adjToEdge,
              nodeMatchedEdge, nodeEdgeMinDeg, edgeNoMatch, edgeNoMatchScan,
              supernodeWeights, nodeToSupernode, candSupernodes, candSupernodesScan,
              edgeDeleted, edgeDeletedScan, coarseEdgeStarts, coarseNodeList, coarseAdjToEdge,
              &coarseNumEdges, &coarseNumNodes, &coarseAdjListSize);

  // Update the current graph in use with the coarser graph
  numNodes    = coarseNumNodes;
  numEdges    = coarseNumEdges;
  adjListSize = coarseAdjListSize;

  // Print HGR Format
  std::cout << numEdges << ' ' << numNodes << std::endl;

  NodeIdx h_coarseEdgeStarts[numEdges+1];
  NodeIdx h_coarseNodeList[adjListSize];
  THROW_IF_ERROR(cudaMemcpy(h_coarseEdgeStarts, coarseEdgeStarts, sizeof(HyperedgeIdx)*(numEdges+1), cudaMemcpyDeviceToHost));
  THROW_IF_ERROR(cudaMemcpy(h_coarseNodeList, coarseNodeList, sizeof(HyperedgeIdx)*adjListSize, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < numEdges; i++) {
    for (size_t j = h_coarseEdgeStarts[i]; j < h_coarseEdgeStarts[i+1]-1; j++) {
      std::cout << h_coarseNodeList[j] << ' ';
    }
    std::cout << h_coarseNodeList[h_coarseEdgeStarts[i+1]-1] << std::endl;
  }

  // Cleanup from test
  free_coarsener(nodeMatchedEdge, nodeEdgeMinDeg, edgeNoMatch, edgeNoMatchScan,
                 candSupernodesScan, candSupernodesScan,
                 edgeDeleted, edgeDeletedScan);
  free_graph(edgeStarts, nodeList, nodeWeights, adjToEdge, nodeToSupernode);

  return;
}


// TEST_CASE("Supernode hMetis", "[Supernode hMetis]") {
  // SECTION("Multiple Block") { hmetisCase(1, 1); }
  // SECTION("Single Block")   { hmetisCase(32, 128); }
// }

int main(int argc, char** argv) {
  if (argc == 2) {
    std::string graphName(argv[1]);
    runCoarsenOnce(32, 128, graphName);
  }
  else {
    std::cout << "Usage: ./build/test_coarsening_supernode [graph]" << std::endl;
  }
}
