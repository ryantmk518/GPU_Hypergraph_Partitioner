#include "coarsening/graph_utils.cuh"

void allocate_gpu_graph(Graph *graph, HyperedgeIdx **nodeMatchedEdge, HyperedgeIdx **adjToEdge, NodeIdx **matchAdjList, uint32_t **nodeMerged,
                        NodeIdx **edgeSupernode, NodeIdx **nodeToSupernode, NodeIdx **supernodeWeights,
                        HyperedgeIdx **edgeStarts, NodeIdx **nodeList, NodeIdx **nodeWeights,
                        NodeIdx **nodeStarts, HyperedgeIdx **edgeList) {

  // Just allocation i.e. for output arrays
  THROW_IF_ERROR(cudaMalloc((void **) nodeMatchedEdge,  sizeof(HyperedgeIdx)*graph->num_nodes));
  THROW_IF_ERROR(cudaMalloc((void **) matchAdjList,     sizeof(NodeIdx)*graph->hyperedge_to_nodes_col_idx.size()));
  THROW_IF_ERROR(cudaMalloc((void **) nodeToSupernode,  sizeof(NodeIdx)*graph->num_nodes));

  // Allocation + copy
  THROW_IF_ERROR(cudaMalloc((void **) nodeMerged,       sizeof(uint32_t)*graph->num_nodes));
  THROW_IF_ERROR(cudaMalloc((void **) edgeSupernode,    sizeof(NodeIdx)*graph->num_hyperedges));
  THROW_IF_ERROR(cudaMalloc((void **) supernodeWeights, sizeof(NodeIdx)*graph->num_nodes));
  THROW_IF_ERROR(cudaMalloc((void **) edgeStarts,      sizeof(HyperedgeIdx)*graph->hyperedge_to_nodes_row_ptr.size()));
  THROW_IF_ERROR(cudaMalloc((void **) nodeList,        sizeof(NodeIdx)*graph->hyperedge_to_nodes_col_idx.size()));
  THROW_IF_ERROR(cudaMalloc((void **) nodeWeights,     sizeof(NodeIdx)*graph->hyperedge_to_nodes_col_idx.size()));
  THROW_IF_ERROR(cudaMalloc((void **) nodeStarts,      sizeof(NodeIdx)*graph->node_to_hyperedges_row_ptr.size()));
  THROW_IF_ERROR(cudaMalloc((void **) edgeList,        sizeof(HyperedgeIdx)*graph->node_to_hyperedges_col_idx.size()));
  THROW_IF_ERROR(cudaMalloc((void **) adjToEdge,       sizeof(HyperedgeIdx)*graph->adj_list_to_edge.size()));
  THROW_IF_ERROR(cudaMemset(*nodeMerged,  0, sizeof(uint32_t)*graph->num_nodes));
  THROW_IF_ERROR(cudaMemset(*edgeSupernode,  MAX_NODE_IDX, sizeof(HyperedgeIdx)*graph->num_hyperedges));
  THROW_IF_ERROR(cudaMemset(*supernodeWeights,  0, sizeof(NodeIdx)*graph->num_nodes));
  THROW_IF_ERROR(cudaMemcpy(*edgeStarts,  graph->hyperedge_to_nodes_row_ptr.data(), sizeof(HyperedgeIdx)*graph->hyperedge_to_nodes_row_ptr.size(), cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(*nodeList,    graph->hyperedge_to_nodes_col_idx.data(), sizeof(NodeIdx)*graph->hyperedge_to_nodes_col_idx.size(),      cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(*nodeWeights, graph->node_weights.data(),               sizeof(NodeIdx)*graph->node_weights.size(),                    cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(*nodeStarts,  graph->node_to_hyperedges_row_ptr.data(), sizeof(NodeIdx)*graph->node_to_hyperedges_row_ptr.size(),      cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(*edgeList,    graph->node_to_hyperedges_col_idx.data(), sizeof(HyperedgeIdx)*graph->node_to_hyperedges_col_idx.size(), cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(*adjToEdge,   graph->adj_list_to_edge.data(),           sizeof(HyperedgeIdx)*graph->adj_list_to_edge.size(),           cudaMemcpyHostToDevice));
  return;
}

void free_gpu_graph(HyperedgeIdx *nodeMatchedEdge, HyperedgeIdx *adjToEdge, NodeIdx *matchAdjList, uint32_t *nodeMerged,
                    NodeIdx *edgeSupernode, NodeIdx *nodeToSupernode, NodeIdx *supernodeWeights,
                    HyperedgeIdx *edgeStarts, NodeIdx *nodeList, NodeIdx *nodeWeights,
                    NodeIdx *nodeStarts, HyperedgeIdx *edgeList) {

  THROW_IF_ERROR(cudaFree(nodeMatchedEdge));
  THROW_IF_ERROR(cudaFree(adjToEdge));
  THROW_IF_ERROR(cudaFree(matchAdjList));
  THROW_IF_ERROR(cudaFree(nodeMerged));
  THROW_IF_ERROR(cudaFree(edgeSupernode));
  THROW_IF_ERROR(cudaFree(nodeToSupernode));
  THROW_IF_ERROR(cudaFree(supernodeWeights));

  THROW_IF_ERROR(cudaFree(edgeStarts));
  THROW_IF_ERROR(cudaFree(nodeList));
  THROW_IF_ERROR(cudaFree(nodeWeights));
  THROW_IF_ERROR(cudaFree(nodeStarts));
  THROW_IF_ERROR(cudaFree(edgeList));
}
