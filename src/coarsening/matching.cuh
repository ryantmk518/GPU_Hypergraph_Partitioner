#pragma once
#include "graph/graph.hpp"

__global__ void calcEdgeDegForAdj(HyperedgeIdx numEdges, HyperedgeIdx *adjToEdge, NodeIdx *edgeStarts, NodeIdx *nodeList, HyperedgeIdx *nodeEdgeMinDeg);
__global__ void calcEdgeIdForAdj(HyperedgeIdx numEdges, HyperedgeIdx *adjToEdge, NodeIdx *edgeStarts, NodeIdx *nodeList, HyperedgeIdx *nodeEdgeMinDeg, HyperedgeIdx *nodeMatchedEdge);
