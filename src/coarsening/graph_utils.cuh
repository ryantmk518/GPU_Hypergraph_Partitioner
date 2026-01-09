#pragma once

#include "graph/graph.hpp"
#include <catch2/catch_test_macros.hpp>
#include "common/fmt.hpp"
#include "common/utils.hpp"

void allocate_gpu_graph(Graph *graph, HyperedgeIdx **nodeMatchedEdge, HyperedgeIdx **adjToEdge, NodeIdx **matchAdjList, uint32_t **nodeMerged,
                        NodeIdx **edgeSupernode, NodeIdx **nodeToSupernode, NodeIdx **supernodeWeights,
                        HyperedgeIdx **edgeStarts, NodeIdx **nodeList, NodeIdx **nodeWeights,
                        NodeIdx **nodeStarts, HyperedgeIdx **edgeList);
void free_gpu_graph(HyperedgeIdx *nodeMatchedEdge, HyperedgeIdx *adjToEdge, NodeIdx *matchAdjList, uint32_t *nodeMerged,
                    NodeIdx *edgeSupernode, NodeIdx *nodeToSupernode, NodeIdx *supernodeWeights,
                    HyperedgeIdx *edgeStarts, NodeIdx *nodeList, NodeIdx *nodeWeights,
                    NodeIdx *nodeStarts, HyperedgeIdx *edgeList);
