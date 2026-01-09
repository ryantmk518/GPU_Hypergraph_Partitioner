#include "coarsening_matching.cuh"

void verifyAnswer(Graph *graph, HyperedgeIdx *d_nodeMatchedEdge, size_t numNodes) {
  HyperedgeIdx nodeMatchedEdge[numNodes];

  cudaMemcpy(nodeMatchedEdge, d_nodeMatchedEdge, sizeof(NodeIdx)*numNodes, cudaMemcpyDeviceToHost);

  INFO("Verifying nodes are associated with lowest degree edge");
  for (NodeIdx nodeIdx = 0; nodeIdx < numNodes; nodeIdx++) {
    // Get the minimum degree of this node
    NodeIdx minEdgeDeg = MAX_EDGE_IDX;
    for(HyperedgeIdx edgeIdx = graph->node_to_hyperedges_row_ptr[nodeIdx]; edgeIdx < graph->node_to_hyperedges_row_ptr[nodeIdx+1]; edgeIdx++) {
      HyperedgeIdx edge = graph->node_to_hyperedges_col_idx[edgeIdx];
      NodeIdx edgeSize = graph->hyperedge_to_nodes_row_ptr[edge+1] - graph->hyperedge_to_nodes_row_ptr[edge];

      if (edgeSize < minEdgeDeg) {
        minEdgeDeg = edgeSize;
      }
    }
    HyperedgeIdx actMinEdge = nodeMatchedEdge[nodeIdx];
    NodeIdx actMinEdgeDeg =  graph->hyperedge_to_nodes_row_ptr[actMinEdge+1] - graph->hyperedge_to_nodes_row_ptr[actMinEdge];
    REQUIRE( minEdgeDeg == actMinEdgeDeg );
  }
  return;
}

// We have a hardcoded answer key for hMetis, so we will use it
// void verifyHmetisAnswer(graph_t* graph, node_t *d_nodes, size_t numNodes) {
// return;
// }

void randomCase() {
return;
}

void hmetisCase(unsigned int blockSize) {
  Graph hmetisGraph("tests/hmetis.hgr");

  HyperedgeIdx *nodeMatchedEdge;
  HyperedgeIdx *adjToEdge;
  NodeIdx *matchAdjList;
  uint32_t *nodeMerged;
  NodeIdx *edgeSupernode;
  NodeIdx *nodeToSupernode;
  NodeIdx *supernodeWeights;

  HyperedgeIdx *edgeStarts;
  NodeIdx *nodeList;
  NodeIdx *nodeWeights;
  NodeIdx *nodeStarts;
  HyperedgeIdx *edgeList;

  allocate_gpu_graph(&hmetisGraph, &nodeMatchedEdge, &adjToEdge, &matchAdjList, &nodeMerged, &edgeSupernode, &nodeToSupernode, &supernodeWeights,
                     &edgeStarts, &nodeList, &nodeWeights, &nodeStarts, &edgeList);

  // Run CUDA Kernel
  timer_start("Matching Kernel");
  NodeIdx numNodes = hmetisGraph.num_nodes;
  size_t numBlocks  = (numNodes + blockSize - 1) / blockSize;
  nodeEdgeMatching<<<blockSize, numBlocks>>>(nodeMatchedEdge, edgeStarts, nodeList, nodeStarts, edgeList, numNodes);
  timer_stop(); // matching kernel

  // Check outputs
  verifyAnswer(&hmetisGraph, nodeMatchedEdge, numNodes);

  // Cleanup
  free_gpu_graph(nodeMatchedEdge, adjToEdge, matchAdjList, nodeMerged, edgeSupernode, nodeToSupernode, supernodeWeights,
                 edgeStarts, nodeList, nodeWeights, nodeStarts, edgeList);

  return;
}

TEST_CASE("hMetis", "[hMetis]") {
  SECTION("Multiple Block") { hmetisCase(1); }
  SECTION("Single Block")   { hmetisCase(32); }
}
