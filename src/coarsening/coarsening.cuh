#include <chrono>

#include "graph/graph.hpp"

#include <thrust/scan.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>

#include "coarsening/graph_alloc.cuh"
#include "coarsening/matching.cuh"
#include "coarsening/supernode_list.cuh"
#include "coarsening/graph_construct.cuh"

void coarsenGraph(Graph *inputGraph, Graph *outputGraph, multiLevelGraphs &allGraphs, NodeIdx targetNumNodes);
multiLevelGraphs node_coarsen(Graph *inputGraph, NodeIdx targetNumNodes);
void coarsenOnce(HyperedgeIdx numEdges, NodeIdx numNodes, size_t adjListSize,
                 NodeIdx *edgeStarts, NodeIdx *nodeList, NodeIdx *nodeWeights, HyperedgeIdx* adjToEdge,
                 HyperedgeIdx *nodeMatchedEdge, HyperedgeIdx *nodeEdgeMinDeg, uint32_t *edgeNoMatch, uint32_t *edgeNoMatchScan,
                 NodeIdx *supernodeWeights, NodeIdx *nodeToSupernode, uint32_t *candSupernodes, uint32_t *candSupernodesScan,
                 uint32_t *edgeDeleted, uint32_t *edgeDeletedScan,
                 NodeIdx *coarseEdgeStarts, NodeIdx *coarseNodeList, NodeIdx *coarseAdjToEdge,
                 HyperedgeIdx *coarseNumEdges, NodeIdx *coarseNumNodes, size_t *coarseAdjListSize);
