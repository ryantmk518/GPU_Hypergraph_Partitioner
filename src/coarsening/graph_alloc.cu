#include "coarsening/graph_alloc.cuh"

void multiLevelGraphs::addNewGraph(NodeIdx numNodes, HyperedgeIdx numEdges, size_t adjListSize,
                                   NodeIdx *edgeStarts, NodeIdx *nodeList,
                                   NodeIdx *nodeWeights, HyperedgeIdx *adjToEdge) {
  graphNumNodes.push_back(numNodes);
  graphNumEdges.push_back(numEdges);
  graphAdjListSize.push_back(adjListSize);
  graphEdgeStarts.push_back(edgeStarts);
  graphNodeList.push_back(nodeList);
  graphNodeWeights.push_back(nodeWeights);
  graphAdjToEdge.push_back(adjToEdge);
  return;
}

void multiLevelGraphs::addNewMapping(NodeIdx *nodeToSupernode) {
  graphNodeToSupernode.push_back(nodeToSupernode);
  return;
}

void multiLevelGraphs::freeGraphs() {
  for (int i = 0; i < graphEdgeStarts.size(); i++) {
    THROW_IF_ERROR(cudaFree(graphEdgeStarts[i]));
    THROW_IF_ERROR(cudaFree(graphNodeList[i]));
    THROW_IF_ERROR(cudaFree(graphNodeWeights[i]));
    THROW_IF_ERROR(cudaFree(graphAdjToEdge[i]));
  }
  for (int i = 0; i < graphNodeToSupernode.size(); i++) {
    THROW_IF_ERROR(cudaFree(graphNodeToSupernode[i]));
  }
}

void alloc_graph(HyperedgeIdx numEdges, NodeIdx numNodes, size_t adjListSize,                                 // Graph Sizes
                 NodeIdx **edgeStarts, NodeIdx **nodeList, NodeIdx **nodeWeights, HyperedgeIdx **adjToEdge) { // Graph CSR
  // Graph CSR
  THROW_IF_ERROR(cudaMalloc((void **) edgeStarts,         sizeof(HyperedgeIdx)*(numEdges+1)));
  THROW_IF_ERROR(cudaMalloc((void **) nodeList,           sizeof(NodeIdx)*adjListSize));
  THROW_IF_ERROR(cudaMalloc((void **) nodeWeights,        sizeof(NodeIdx)*adjListSize));
  THROW_IF_ERROR(cudaMalloc((void **) adjToEdge,          sizeof(HyperedgeIdx)*adjListSize));
}

void alloc_coarsener(HyperedgeIdx numEdges, NodeIdx numNodes, size_t adjListSize,                                                       // Graph Sizes
                     HyperedgeIdx **nodeMatchedEdge, HyperedgeIdx **nodeEdgeMinDeg, uint32_t **edgeNoMatch, uint32_t **edgeNoMatchScan, // Matching
                     NodeIdx **supernodeWeights, NodeIdx **nodeToSupernode, uint32_t **candSupernodes, uint32_t **candSupernodesScan,   // Supernodes
                     uint32_t **edgeDeleted, uint32_t **edgeDeletedScan,                                                                // Construct
                     NodeIdx **coarseEdgeStarts, NodeIdx **coarseNodeList, NodeIdx **coarseAdjToEdge) {                                 // Coarse CSR

  // Matching data structures
  THROW_IF_ERROR(cudaMalloc((void **) nodeMatchedEdge,    sizeof(HyperedgeIdx)*numNodes));
  THROW_IF_ERROR(cudaMalloc((void **) nodeEdgeMinDeg,     sizeof(HyperedgeIdx)*numNodes));
  THROW_IF_ERROR(cudaMalloc((void **) edgeNoMatch,        sizeof(uint32_t)*numEdges));
  THROW_IF_ERROR(cudaMalloc((void **) edgeNoMatchScan,    sizeof(uint32_t)*numEdges));
  // Supernode data structures
  THROW_IF_ERROR(cudaMalloc((void **) supernodeWeights,   sizeof(NodeIdx)*numNodes));
  THROW_IF_ERROR(cudaMalloc((void **) nodeToSupernode,    sizeof(NodeIdx)*numNodes));
  THROW_IF_ERROR(cudaMalloc((void **) candSupernodes,     sizeof(uint32_t)*adjListSize));
  THROW_IF_ERROR(cudaMalloc((void **) candSupernodesScan, sizeof(uint32_t)*adjListSize));
  // Graph construction data structures
  THROW_IF_ERROR(cudaMalloc((void **) edgeDeleted,        sizeof(uint32_t)*numEdges));
  THROW_IF_ERROR(cudaMalloc((void **) edgeDeletedScan,    sizeof(uint32_t)*numEdges));
  THROW_IF_ERROR(cudaMalloc((void **) coarseEdgeStarts,   sizeof(NodeIdx)*(numEdges+1)));
  THROW_IF_ERROR(cudaMalloc((void **) coarseNodeList,     sizeof(NodeIdx)*adjListSize));
  THROW_IF_ERROR(cudaMalloc((void **) coarseAdjToEdge,    sizeof(HyperedgeIdx)*adjListSize));

  // Matching data structure init
  THROW_IF_ERROR(cudaMemset(*nodeMatchedEdge,  MAX_EDGE_IDX, sizeof(NodeIdx)*numNodes));
  THROW_IF_ERROR(cudaMemset(*nodeEdgeMinDeg,   MAX_EDGE_IDX, sizeof(NodeIdx)*numNodes));
  // Supernode data structure inits
  THROW_IF_ERROR(cudaMemset(*supernodeWeights, 0,            sizeof(NodeIdx)*numNodes));
}

void free_graph(NodeIdx *edgeStarts, NodeIdx *nodeList, NodeIdx *nodeWeights, HyperedgeIdx *adjToEdge, NodeIdx *nodeToSupernode) {
  THROW_IF_ERROR(cudaFree(edgeStarts));
  THROW_IF_ERROR(cudaFree(nodeList));
  THROW_IF_ERROR(cudaFree(nodeWeights));
  THROW_IF_ERROR(cudaFree(adjToEdge));
  THROW_IF_ERROR(cudaFree(nodeToSupernode));
}

void free_coarsener(NodeIdx *nodeMatchedEdge, HyperedgeIdx *nodeEdgeMinDeg, uint32_t *edgeNoMatch, uint32_t *edgeNoMatchScan,
                    NodeIdx *candSupernodes, NodeIdx *candSupernodesScan,
                    HyperedgeIdx *edgeDeleted, HyperedgeIdx *edgeDeletedScan) {

  THROW_IF_ERROR(cudaFree(nodeMatchedEdge));
  THROW_IF_ERROR(cudaFree(nodeEdgeMinDeg));
  THROW_IF_ERROR(cudaFree(edgeNoMatch));
  THROW_IF_ERROR(cudaFree(edgeNoMatchScan));
  THROW_IF_ERROR(cudaFree(edgeDeleted));
  THROW_IF_ERROR(cudaFree(edgeDeletedScan));
  return;
}

void load_graph_from_graph(Graph *graph, HyperedgeIdx numEdges, size_t adjListSize,
                           NodeIdx *edgeStarts, NodeIdx *nodeList, NodeIdx *nodeWeights, HyperedgeIdx *adjToEdge) {
  // Graph CSR
  THROW_IF_ERROR(cudaMemcpy(edgeStarts,  graph->hyperedge_to_nodes_row_ptr.data(), sizeof(HyperedgeIdx)*(numEdges+1), cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(nodeList,    graph->hyperedge_to_nodes_col_idx.data(), sizeof(NodeIdx)*adjListSize,      cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(nodeWeights, graph->node_weights.data(),               sizeof(NodeIdx)*adjListSize,      cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(adjToEdge,   graph->adj_list_to_edge.data(),           sizeof(HyperedgeIdx)*adjListSize, cudaMemcpyHostToDevice));
}
