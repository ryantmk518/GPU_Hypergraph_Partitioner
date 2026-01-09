#pragma once
#include "graph/graph.hpp"

__global__ void calcEdgeDeleted(HyperedgeIdx numEdges, NodeIdx *edgeStarts, uint32_t *edgeNoMatch, uint32_t *edgeNoMatchScan, NodeIdx *supernodeWeights, uint32_t *edgeDeleted);
__global__ void findFirstSupernode(HyperedgeIdx *adjIdxToEdgeIdx, NodeIdx *nodeToSupernode, HyperedgeIdx *edgeStarts, NodeIdx *nodeList, HyperedgeIdx numEdges, uint32_t *candSupernodes, uint32_t *edgeDeleted);
__global__ void createCoarseCsr(NodeIdx *edgeStarts, NodeIdx *nodeList, HyperedgeIdx *adjToEdge, uint32_t *candSupernodes, NodeIdx *candSupernodesScan, NodeIdx *nodeToSupernode,
                                HyperedgeIdx numEdges, HyperedgeIdx *edgeDeletedScan, uint32_t *edgeDeleted,
                                NodeIdx *coarseEdgeStarts, NodeIdx *coarseNodeList, HyperedgeIdx *coarseAdjToEdge);

