#pragma once
#include "graph/graph.hpp"

__global__ void loadEdgeNoMatch(HyperedgeIdx numEdges, uint32_t *edgeNoMatch);
__global__ void calcEdgeNoMatch(HyperedgeIdx numNodes, HyperedgeIdx *nodeMatchedEdge, NodeIdx *edgeStarts, NodeIdx *nodeList, HyperedgeIdx *adjToEdge, uint32_t *edgeNoMatch);
__global__ void mapNodeToSupernode(HyperedgeIdx numNodes, HyperedgeIdx *nodeMatchedEdge, uint32_t *edgeNoMatch,
                                   NodeIdx *nodeWeights, NodeIdx *nodeToSupernode, NodeIdx *supernodeWeights);
