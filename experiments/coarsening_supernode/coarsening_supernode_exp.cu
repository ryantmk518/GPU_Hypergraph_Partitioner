#include "coarsening_supernode/coarsening_supernode_exp.cuh"
#include "coarsening_supernode/coarsening_supernode_kernels.cuh"
#include "coarsening_matching/coarsening_matching_kernels.cuh"

#define NUMBLOCKS 1
#define BLOCKSIZE 32
void printNodeToSupernode(const GpuGraph& g) {

  HyperedgeIdx h_nodeMatchedEdge[g.numNodes];
  THROW_IF_ERROR(cudaMemcpy(h_nodeMatchedEdge, g.nodeMatchedEdge, sizeof(HyperedgeIdx)*g.numNodes, cudaMemcpyDeviceToHost));
  for (int i = 0; i < g.numNodes-1; i++) {
    std::cout << h_nodeMatchedEdge[i] << ' ';
  }
  std::cout << h_nodeMatchedEdge[g.numNodes-1] << std::endl;
}

void printSupernodeSizes(const GpuGraph& g) {
  HyperedgeIdx h_supernodeSizes[g.numEdges];
  THROW_IF_ERROR(cudaMemcpy(h_supernodeSizes, g.supernodeSizes, sizeof(HyperedgeIdx)*g.numEdges, cudaMemcpyDeviceToHost));
  for (int i = 0; i < g.numEdges-1; i++) {
    std::cout << h_supernodeSizes[i] << ' ';
  }
  std::cout << h_supernodeSizes[g.numEdges-1] << std::endl;
}

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cout << "Usage: ./coarsening_matching_exp [benchmark graph hgr]" << std::endl;
    return 1;
  }

  std::string graphName(argv[1]);
  Graph inputGraph(graphName);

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
  THROW_IF_ERROR(cudaMalloc((void **) &(g.supernodeSizes),  sizeof(HyperedgeIdx)*g.numEdges));

  THROW_IF_ERROR(cudaMemset(g.supernodeSizes,  0,                                            sizeof(HyperedgeIdx)*g.numEdges));
  THROW_IF_ERROR(cudaMemset(g.nodeEdgeMinDeg,  0xFF,                                         sizeof(HyperedgeIdx)*g.numNodes));
  THROW_IF_ERROR(cudaMemcpy(g.edgeStarts,      inputGraph.hyperedge_to_nodes_row_ptr.data(), sizeof(HyperedgeIdx)*(g.numEdges+1), cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(g.nodeList,        inputGraph.hyperedge_to_nodes_col_idx.data(), sizeof(NodeIdx)*g.adjListSize,       cudaMemcpyHostToDevice));
  THROW_IF_ERROR(cudaMemcpy(g.adjToEdge,       inputGraph.adj_list_to_edge.data(),           sizeof(NodeIdx)*g.adjListSize,       cudaMemcpyHostToDevice));
  timer_stop(); // allocation

  timer_start("Adjacency List Parallel Matching Kernel Non-Deterministic");
  calcEdgeDegForAdj<<<NUMBLOCKS, BLOCKSIZE>>>(g);
  calcEdgeIdForAdjNonDeterm<<<NUMBLOCKS, BLOCKSIZE>>>(g);
  timer_stop(); // matching kernel

  timer_start("Singleton merginge and supernode weight calculation");
  calcSupernodeWeights<<<NUMBLOCKS, BLOCKSIZE>>>(g);
  mergeSingletons<<<NUMBLOCKS, BLOCKSIZE>>>(g);
  timer_stop(); // matching kernel

  printNodeToSupernode(g);
  printSupernodeSizes(g);

  THROW_IF_ERROR(cudaFree(g.edgeStarts));
  THROW_IF_ERROR(cudaFree(g.nodeList));
  THROW_IF_ERROR(cudaFree(g.adjToEdge));
  THROW_IF_ERROR(cudaFree(g.nodeMatchedEdge));
  THROW_IF_ERROR(cudaFree(g.nodeEdgeMinDeg));
  THROW_IF_ERROR(cudaFree(g.supernodeSizes));

  return 0;
}
