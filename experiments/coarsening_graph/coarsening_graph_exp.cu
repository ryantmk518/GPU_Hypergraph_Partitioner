#include "coarsening_graph/coarsening_graph_exp.cuh"
#include "coarsening_graph/coarsening_graph_kernels.cuh"
#include "coarsening_supernode/coarsening_supernode_kernels.cuh"
#include "coarsening_matching/coarsening_matching_kernels.cuh"

#define NUMBLOCKS 1
#define BLOCKSIZE 32

void printNewCsr(const GpuGraph &g, uint32_t h_coarseCsrPtr) {

  HyperedgeIdx h_coarseCsrEdge[h_coarseCsrPtr];
  THROW_IF_ERROR(cudaMemcpy( h_coarseCsrEdge, g.coarseCsrEdge, sizeof(HyperedgeIdx)*h_coarseCsrPtr, cudaMemcpyDeviceToHost));

  for (int i = 0; i < h_coarseCsrPtr-1; i++) {
    std::cout << h_coarseCsrEdge[i] << ' ';
  }
  std::cout << h_coarseCsrEdge[h_coarseCsrPtr-1] << std::endl;

  HyperedgeIdx h_coasreCsr[h_coarseCsrPtr];
  THROW_IF_ERROR(cudaMemcpy(h_coasreCsr, g.coarseCsr, sizeof(HyperedgeIdx)*h_coarseCsrPtr, cudaMemcpyDeviceToHost));
  for (uint32_t i = 0; i < h_coarseCsrPtr-1; i++) {
    std::cout << h_coasreCsr[i] << ' ';
  }
  std::cout << h_coasreCsr[h_coarseCsrPtr-1] << std::endl;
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

  timer_start("Singleton merging and supernode weight calculation");
  calcSupernodeWeights<<<NUMBLOCKS, BLOCKSIZE>>>(g);
  mergeSingletons<<<NUMBLOCKS, BLOCKSIZE>>>(g);
  timer_stop(); // supernode kernel

  // Calculate the size of the coarse CSR
  THROW_IF_ERROR(cudaMalloc((void **) &(g.coarseCsrStarts), sizeof(HyperedgeIdx)*(g.numEdges+1)));
  THROW_IF_ERROR(cudaMalloc((void **) &(g.coarseCsr),       sizeof(HyperedgeIdx)*g.adjListSize));
  THROW_IF_ERROR(cudaMalloc((void **) &(g.coarseCsrEdge),   sizeof(HyperedgeIdx)*g.adjListSize));
  THROW_IF_ERROR(cudaMalloc((void **) &(g.coarseCsrPtr),    sizeof(uint32_t)));

  timer_start("Graph construction from transformed edgelist with sorting");
  uint32_t h_coarseCsrPtr;
  addNodesToCsr<<<NUMBLOCKS, BLOCKSIZE>>>(g);
  THROW_IF_ERROR(cudaMemcpy(&h_coarseCsrPtr,  g.coarseCsrPtr,  sizeof(uint32_t), cudaMemcpyDeviceToHost));
  thrust::sort_by_key(thrust::device, g.coarseCsrEdge, g.coarseCsrEdge+h_coarseCsrPtr, g.coarseCsr);
  timer_stop(); // graph kernel

  timer_start("Graph construction from transformed edgelist with removing");
  THROW_IF_ERROR(cudaMemcpy(&h_coarseCsrPtr,  g.coarseCsrPtr,  sizeof(uint32_t), cudaMemcpyDeviceToHost));
  addNodesToCsrNonShared<<<NUMBLOCKS, BLOCKSIZE>>>(g);
  NodeIdx* endOfCsr     = thrust::remove(thrust::device, g.coarseCsr,     g.coarseCsr+g.adjListSize,     MAX_EDGE_IDX);
  NodeIdx* endOfCsrEdge = thrust::remove(thrust::device, g.coarseCsrEdge, g.coarseCsrEdge+g.adjListSize, MAX_EDGE_IDX);
  uint32_t coarseCsrSize = endOfCsr - g.coarseCsr;
  timer_stop(); // graph kernel

  timer_start("Graph Node Index Normalization");
  supernodeSizeClamp<<<NUMBLOCKS, BLOCKSIZE>>>(g);
  thrust::inclusive_scan(thrust::device, g.supernodeSizes, g.supernodeSizes+g.numEdges, g.supernodeSizes);
  normalizeSupernodes<<<NUMBLOCKS, BLOCKSIZE>>>(g, coarseCsrSize);
  timer_stop(); // graph kernel

  THROW_IF_ERROR(cudaFree(g.coarseCsr));
  THROW_IF_ERROR(cudaFree(g.edgeStarts));
  THROW_IF_ERROR(cudaFree(g.nodeList));
  THROW_IF_ERROR(cudaFree(g.adjToEdge));
  THROW_IF_ERROR(cudaFree(g.nodeMatchedEdge));
  THROW_IF_ERROR(cudaFree(g.nodeEdgeMinDeg));
  THROW_IF_ERROR(cudaFree(g.supernodeSizes));

  return 0;
}
