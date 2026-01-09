#include "coarsening_matching/coarsening_matching_exp.cuh"
#include "coarsening_matching/coarsening_matching_kernels.cuh"

#define NUMBLOCKS 1
#define BLOCKSIZE 32

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cout << "Usage: ./coarsening_matching_exp [benchmark graph hgr]" << std::endl;
    return 1;
  }

  std::string graphName(argv[1]);
  Graph inputGraph(graphName);

  runNodeParallel(inputGraph);
  runAdjParallel(inputGraph);

  return 0;
}

void printNodeMatchedEdge(const GpuGraph& g) {
  HyperedgeIdx h_nodeMatchedEdge[g.numNodes];
  THROW_IF_ERROR(cudaMemcpy(h_nodeMatchedEdge, g.nodeMatchedEdge, sizeof(HyperedgeIdx)*g.numNodes, cudaMemcpyDeviceToHost));
  for (int i = 0; i < g.numNodes-1; i++) {
    std::cout << h_nodeMatchedEdge[i] << ' ';
  }
  std::cout << h_nodeMatchedEdge[g.numNodes-1] << std::endl;
}

void runNodeParallel(const Graph& inputGraph) {
  GpuGraph g;
  g.numEdges = inputGraph.num_hyperedges;
  g.numNodes = inputGraph.num_nodes;
  g.adjListSize = inputGraph.adj_list_to_edge.size();

  // Allocate GPU Graph from Graph
  timer_start("Node parallel GPU allocations and copies from CPU");
  THROW_IF_ERROR(cudaMalloc((void **) &(g.edgeStarts),      sizeof(NodeIdx)*(g.numEdges+1)));
  THROW_IF_ERROR(cudaMalloc((void **) &(g.nodeList),        sizeof(NodeIdx)*g.adjListSize));
  THROW_IF_ERROR(cudaMalloc((void **) &(g.sortedNodeList),  sizeof(NodeIdx)*g.adjListSize));
  THROW_IF_ERROR(cudaMalloc((void **) &(g.nodeStarts),      sizeof(HyperedgeIdx)*(g.numNodes+1)));
  THROW_IF_ERROR(cudaMalloc((void **) &(g.edgeList),        sizeof(HyperedgeIdx)*g.adjListSize));
  THROW_IF_ERROR(cudaMalloc((void **) &(g.adjToEdge),       sizeof(HyperedgeIdx)*g.adjListSize));
  THROW_IF_ERROR(cudaMalloc((void **) &(g.nodeMatchedEdge), sizeof(HyperedgeIdx)*g.numNodes));

  THROW_IF_ERROR(cudaMemcpy(g.edgeStarts, inputGraph.hyperedge_to_nodes_row_ptr.data(), sizeof(HyperedgeIdx)*(g.numEdges+1), cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(g.nodeList,   inputGraph.hyperedge_to_nodes_col_idx.data(), sizeof(NodeIdx)*g.adjListSize,       cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(g.sortedNodeList,  inputGraph.hyperedge_to_nodes_col_idx.data(), sizeof(NodeIdx)*g.adjListSize,       cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(g.nodeList,   inputGraph.hyperedge_to_nodes_col_idx.data(), sizeof(NodeIdx)*g.adjListSize,       cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(g.adjToEdge,  inputGraph.adj_list_to_edge.data(),           sizeof(NodeIdx)*g.adjListSize,       cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(g.edgeList,   inputGraph.adj_list_to_edge.data(),           sizeof(NodeIdx)*g.adjListSize,       cudaMemcpyHostToDevice));
  timer_stop(); // matching kernel

  timer_start("Node Parallel Matching Kernel");
  // We need to create node based CSR from edge based CSR.
  // Therefore we sort by key, where the key is the edge node list
  // and the value is the hyperedge associated with that node.
  // Thus we have a list of nodes, and their hypedges, meaning we have
  // the edgeList. Look at the sorted nodeList, if the next element is different,
  // That is the end of the node, and that index should be written to nodeStarts.
  thrust::sort_by_key(thrust::device, g.sortedNodeList, g.sortedNodeList+g.adjListSize, g.edgeList);
  createNodeCsr<<<NUMBLOCKS, BLOCKSIZE>>>(g);
  nodeEdgeMatching<<<NUMBLOCKS, BLOCKSIZE>>>(g);
  timer_stop(); // matching kernel

  // printNodeMatchedEdge(g);

  // Free Graph
  THROW_IF_ERROR(cudaFree(g.edgeStarts));
  THROW_IF_ERROR(cudaFree(g.nodeList));
  THROW_IF_ERROR(cudaFree(g.sortedNodeList));
  THROW_IF_ERROR(cudaFree(g.nodeStarts));
  THROW_IF_ERROR(cudaFree(g.edgeList));
  THROW_IF_ERROR(cudaFree(g.adjToEdge));
  THROW_IF_ERROR(cudaFree(g.nodeMatchedEdge));
  return;
}

void runAdjParallel(const Graph& inputGraph) {
  GpuGraph g;
  g.numEdges = inputGraph.num_hyperedges;
  g.numNodes = inputGraph.num_nodes;
  g.adjListSize = inputGraph.adj_list_to_edge.size();

  // Allocate GPU Graph from Graph
  timer_start("Node parallel GPU allocations and copies from CPU");
  THROW_IF_ERROR(cudaMalloc((void **) &(g.edgeStarts),      sizeof(NodeIdx)*(g.numEdges+1)));
  THROW_IF_ERROR(cudaMalloc((void **) &(g.nodeList),        sizeof(NodeIdx)*g.adjListSize));
  THROW_IF_ERROR(cudaMalloc((void **) &(g.adjToEdge),       sizeof(HyperedgeIdx)*g.adjListSize));
  THROW_IF_ERROR(cudaMalloc((void **) &(g.nodeMatchedEdge), sizeof(HyperedgeIdx)*g.numNodes));
  THROW_IF_ERROR(cudaMalloc((void **) &(g.nodeEdgeMinDeg),  sizeof(HyperedgeIdx)*g.numNodes));

  THROW_IF_ERROR(cudaMemset(g.nodeEdgeMinDeg,  0xFF,                                         sizeof(HyperedgeIdx)*g.numNodes));
  THROW_IF_ERROR(cudaMemset(g.nodeMatchedEdge, 0xFF,                                         sizeof(HyperedgeIdx)*g.numNodes));
  THROW_IF_ERROR(cudaMemcpy(g.edgeStarts,      inputGraph.hyperedge_to_nodes_row_ptr.data(), sizeof(HyperedgeIdx)*(g.numEdges+1), cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(g.nodeList,        inputGraph.hyperedge_to_nodes_col_idx.data(), sizeof(NodeIdx)*g.adjListSize,       cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(g.adjToEdge,       inputGraph.adj_list_to_edge.data(),           sizeof(NodeIdx)*g.adjListSize,       cudaMemcpyHostToDevice));
  timer_stop(); // allocation

  timer_start("Adjacency List Parallel Matching Kernel Deterministic");
  calcEdgeDegForAdj<<<NUMBLOCKS, BLOCKSIZE>>>(g);
  calcEdgeIdForAdj<<<NUMBLOCKS, BLOCKSIZE>>>(g);
  timer_stop(); // matching kernel

  // printNodeMatchedEdge(g);

  //---------------------
  // Nondeterministic test
  //---------------------

  THROW_IF_ERROR(cudaMemset(g.nodeEdgeMinDeg, 0xFF,                                         sizeof(HyperedgeIdx)*g.numNodes));
  THROW_IF_ERROR(cudaMemcpy(g.edgeStarts,     inputGraph.hyperedge_to_nodes_row_ptr.data(), sizeof(HyperedgeIdx)*(g.numEdges+1), cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(g.nodeList,       inputGraph.hyperedge_to_nodes_col_idx.data(), sizeof(NodeIdx)*g.adjListSize,       cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(g.adjToEdge,      inputGraph.adj_list_to_edge.data(),           sizeof(NodeIdx)*g.adjListSize,       cudaMemcpyHostToDevice));

  timer_start("Adjacency List Parallel Matching Kernel Non-Deterministic");
  calcEdgeDegForAdj<<<NUMBLOCKS, BLOCKSIZE>>>(g);
  calcEdgeIdForAdjNonDeterm<<<NUMBLOCKS, BLOCKSIZE>>>(g);
  timer_stop(); // matching kernel

  // printNodeMatchedEdge(g);

  // Free Graph
  THROW_IF_ERROR(cudaFree(g.edgeStarts));
  THROW_IF_ERROR(cudaFree(g.nodeList));
  THROW_IF_ERROR(cudaFree(g.adjToEdge));
  THROW_IF_ERROR(cudaFree(g.nodeMatchedEdge));
  THROW_IF_ERROR(cudaFree(g.nodeEdgeMinDeg));
  return;
}
