#include "coarsening/coarsening.cuh"
#define BLOCKSIZE 32
#define NUMBLOCKS 1

__global__ void calcParentPartMap(NodeIdx numNodes, NodeIdx *edgeStarts, NodeIdx *nodeList, NodeIdx *nodeToSupernode, uint8_t *oldPartMap, uint8_t *newPartMap) {
  size_t tx       = blockDim.x * blockIdx.x + threadIdx.x;
  size_t thrInKer = gridDim.x * blockDim.x;

  for (size_t nodeIdx = tx; nodeIdx < numNodes; nodeIdx += thrInKer) {
    NodeIdx superNode = nodeToSupernode[nodeIdx];
    newPartMap[nodeIdx] = oldPartMap[superNode];
  }
}

uint8_t* uncoarsen(uint8_t *part_map, uint32_t coarsenDepth, multiLevelGraphs coarsening_results) {
  if (coarsenDepth == 0)
    return nullptr;

  uint8_t *oldPartMap;
  uint8_t *newPartMap;
  uint8_t *h_newPartMap;
  NodeIdx *edgeStarts = coarsening_results.graphEdgeStarts[coarsenDepth - 1];
  NodeIdx *nodeList = coarsening_results.graphNodeList[coarsenDepth - 1];
  NodeIdx *nodeToSupernode = coarsening_results.graphNodeList[coarsenDepth - 1];
  NodeIdx numNodes = coarsening_results.graphNumNodes[coarsenDepth - 1];
  NodeIdx oldNumNodes = coarsening_results.graphNumNodes[coarsenDepth];

  THROW_IF_ERROR(cudaMalloc((void **) &newPartMap, sizeof(uint8_t)*numNodes));
  THROW_IF_ERROR(cudaMalloc((void **) &oldPartMap, sizeof(uint8_t)*oldNumNodes));
  THROW_IF_ERROR(cudaMemcpy(oldPartMap, part_map, sizeof(uint8_t)*oldNumNodes, cudaMemcpyHostToDevice));

  calcParentPartMap<<<NUMBLOCKS, BLOCKSIZE>>>(numNodes, edgeStarts, nodeList, nodeToSupernode, oldPartMap, newPartMap);

  h_newPartMap = (uint8_t *) malloc(sizeof(uint8_t)*numNodes);
  THROW_IF_ERROR(cudaMemcpy(h_newPartMap, newPartMap, sizeof(uint8_t)*numNodes, cudaMemcpyDeviceToHost));
  return h_newPartMap;
}

void coarsenGraph(Graph *inputGraph, Graph *outputGraph, multiLevelGraphs &allGraphs, NodeIdx targetNumNodes) {
  allGraphs = node_coarsen(inputGraph, targetNumNodes);

  size_t coarseDepth = allGraphs.graphEdgeStarts.size();
  size_t adjListSize = allGraphs.graphAdjListSize[coarseDepth-1];
  size_t numEdges = allGraphs.graphNumEdges[coarseDepth-1];
  size_t numNodes = allGraphs.graphNumNodes[coarseDepth-1];

  NodeIdx h_finalEdgeStarts[numEdges+1];
  NodeIdx h_finalNodeList[adjListSize];

  THROW_IF_ERROR(cudaMemcpy(h_finalEdgeStarts, allGraphs.graphEdgeStarts[coarseDepth-1], sizeof(NodeIdx)*(numEdges+1), cudaMemcpyDeviceToHost));
  THROW_IF_ERROR(cudaMemcpy(h_finalNodeList, allGraphs.graphNodeList[coarseDepth-1], sizeof(NodeIdx)*adjListSize, cudaMemcpyDeviceToHost));

  outputGraph->hyperedge_to_nodes_row_ptr.assign(h_finalEdgeStarts, h_finalEdgeStarts+numEdges+1);
  outputGraph->hyperedge_to_nodes_col_idx.assign(h_finalNodeList, h_finalNodeList+adjListSize);
  outputGraph->num_nodes = numNodes;
  outputGraph->num_hyperedges = numEdges;
}

multiLevelGraphs node_coarsen(Graph *inputGraph, NodeIdx targetNumNodes) {

  multiLevelGraphs outputGraphs;

  HyperedgeIdx numEdges = inputGraph->num_hyperedges;
  NodeIdx numNodes = inputGraph->num_nodes;
  size_t adjListSize = inputGraph->hyperedge_to_nodes_col_idx.size();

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
  HyperedgeIdx *coarseAdjToEdge;;

  // Allocate and load graph from the input graph
  alloc_graph(numEdges, numNodes, adjListSize,
              &edgeStarts, &nodeList, &nodeWeights, &adjToEdge);
  alloc_coarsener(numEdges, numNodes, adjListSize,
                  &nodeMatchedEdge, &nodeEdgeMinDeg, &edgeNoMatch, &edgeNoMatchScan,
                  &supernodeWeights, &nodeToSupernode, &candSupernodes, &candSupernodesScan,
                  &edgeDeleted, &edgeDeletedScan, &coarseEdgeStarts, &coarseNodeList, &coarseAdjToEdge);

  load_graph_from_graph(inputGraph, numEdges, adjListSize, edgeStarts, nodeList, nodeWeights, adjToEdge);

  // Add this graph as the top level graph in the multiLevelGraphs
  outputGraphs.addNewGraph(numNodes, numEdges, adjListSize, edgeStarts, nodeList, nodeWeights, adjToEdge);

  // Add top level graph pointers to the list of pointers
  while (numNodes > targetNumNodes) {
    HyperedgeIdx coarseNumEdges = 0;
    NodeIdx coarseNumNodes = 0;
    size_t coarseAdjListSize = 0;

    // This also updates numNodes, and numEdges to be the coarse version
    coarsenOnce(numEdges, numNodes, adjListSize,
                edgeStarts, nodeList, nodeWeights, adjToEdge,
                nodeMatchedEdge, nodeEdgeMinDeg, edgeNoMatch, edgeNoMatchScan,
                supernodeWeights, nodeToSupernode, candSupernodes, candSupernodesScan,
                edgeDeleted, edgeDeletedScan, coarseEdgeStarts, coarseNodeList, coarseAdjToEdge,
                &coarseNumEdges, &coarseNumNodes, &coarseAdjListSize);

    // Free intermediate arrays no longer in use
    free_coarsener(nodeMatchedEdge, nodeEdgeMinDeg, edgeNoMatch, edgeNoMatchScan,
                   candSupernodesScan, candSupernodesScan,
                   edgeDeleted, edgeDeletedScan);

    // Update the current graph in use with the coarser graph
    edgeStarts  = coarseEdgeStarts;
    nodeList    = coarseNodeList;
    adjToEdge   = coarseAdjToEdge;
    nodeWeights = supernodeWeights;

    numNodes    = coarseNumNodes;
    numEdges    = coarseNumEdges;
    adjListSize = coarseAdjListSize;

    // Add the coarsened graph to the multiLevelGraphs and mapping to the previous layer
    outputGraphs.addNewMapping(nodeToSupernode);
    outputGraphs.addNewGraph(numNodes, numEdges, adjListSize, edgeStarts, nodeList, nodeWeights, adjToEdge);

    // Allocate if we're not done yet with new graph sizes
    std::cout << numNodes << std::endl;
    if (numNodes > targetNumNodes) {
      alloc_coarsener(numEdges, numNodes, adjListSize,
                      &nodeMatchedEdge, &nodeEdgeMinDeg, &edgeNoMatch, &edgeNoMatchScan,
                      &supernodeWeights, &nodeToSupernode, &candSupernodes, &candSupernodesScan,
                      &edgeDeleted, &edgeDeletedScan, &coarseEdgeStarts, &coarseNodeList, &coarseAdjToEdge);
    }
  }

  return outputGraphs;
}

void coarsenOnce(HyperedgeIdx numEdges, NodeIdx numNodes, size_t adjListSize,
                 NodeIdx *edgeStarts, NodeIdx *nodeList, NodeIdx *nodeWeights, HyperedgeIdx* adjToEdge,
                 HyperedgeIdx *nodeMatchedEdge, HyperedgeIdx *nodeEdgeMinDeg, uint32_t *edgeNoMatch, uint32_t *edgeNoMatchScan,
                 NodeIdx *supernodeWeights, NodeIdx *nodeToSupernode, uint32_t *candSupernodes, uint32_t *candSupernodesScan,
                 uint32_t *edgeDeleted, uint32_t *edgeDeletedScan,
                 NodeIdx *coarseEdgeStarts, NodeIdx *coarseNodeList, NodeIdx *coarseAdjToEdge,
                 HyperedgeIdx *coarseNumEdges, NodeIdx *coarseNumNodes, size_t *coarseAdjListSize) {


  timer_start("Matching Kernel");
  calcEdgeDegForAdj<<<NUMBLOCKS, BLOCKSIZE>>>(numEdges, adjToEdge, edgeStarts, nodeList, nodeEdgeMinDeg);
  calcEdgeIdForAdj<<<NUMBLOCKS, BLOCKSIZE>>>(numEdges, adjToEdge, edgeStarts, nodeList, nodeEdgeMinDeg, nodeMatchedEdge);
  timer_stop(); // matching kernel

  timer_start("Supernodes Kernel");
  loadEdgeNoMatch<<<NUMBLOCKS, BLOCKSIZE>>>(numEdges, edgeNoMatch);
  calcEdgeNoMatch<<<NUMBLOCKS, BLOCKSIZE>>>(numEdges, nodeMatchedEdge, edgeStarts, nodeList, adjToEdge, edgeNoMatch);
  thrust::inclusive_scan(thrust::device, edgeNoMatch, edgeNoMatch+numEdges, edgeNoMatchScan);
  mapNodeToSupernode<<<NUMBLOCKS, BLOCKSIZE>>>(numNodes, nodeMatchedEdge, edgeNoMatchScan, nodeWeights, nodeToSupernode, supernodeWeights);
  timer_stop(); // matching kernel

  timer_start("Construction Kernel");
  calcEdgeDeleted<<<NUMBLOCKS, BLOCKSIZE>>>(numEdges, edgeStarts, edgeNoMatch, edgeNoMatchScan, supernodeWeights, edgeDeleted);
  thrust::inclusive_scan(thrust::device, edgeDeleted, edgeDeleted+numEdges, edgeDeletedScan);
  findFirstSupernode<<<NUMBLOCKS, BLOCKSIZE>>>(adjToEdge, nodeToSupernode, edgeStarts, nodeList, numEdges, candSupernodes, edgeDeleted);
  thrust::inclusive_scan(thrust::device, candSupernodes, candSupernodes+adjListSize, candSupernodesScan);
  createCoarseCsr<<<NUMBLOCKS, BLOCKSIZE>>>(edgeStarts, nodeList, adjToEdge, candSupernodes, candSupernodesScan, nodeToSupernode, numEdges, edgeDeletedScan, edgeDeleted, coarseEdgeStarts, coarseNodeList, coarseAdjToEdge);
  timer_stop(); // construction kernel

  // Calculate new graph sizes
  HyperedgeIdx numDeletedEdges;
  HyperedgeIdx numNotSupernode;
  THROW_IF_ERROR(cudaMemcpy(&numDeletedEdges, edgeDeletedScan+numEdges-1, sizeof(HyperedgeIdx), cudaMemcpyDeviceToHost));
  THROW_IF_ERROR(cudaMemcpy(&numNotSupernode, edgeNoMatchScan+numEdges-1, sizeof(HyperedgeIdx), cudaMemcpyDeviceToHost));
  *coarseNumEdges = numEdges - numDeletedEdges;
  *coarseNumNodes = numEdges - numNotSupernode;
  THROW_IF_ERROR(cudaMemcpy(coarseAdjListSize, coarseEdgeStarts+(*coarseNumEdges), sizeof(NodeIdx), cudaMemcpyDeviceToHost));

  return;
}
