#pragma once

#include "graph/graph.hpp"

__global__ void nodeEdgeMatching(HyperedgeIdx *nodeMatchedEdge, NodeIdx *edgeStarts, NodeIdx *nodeList,
                                 HyperedgeIdx *nodeStarts, HyperedgeIdx *edgeList, NodeIdx numNodes);

