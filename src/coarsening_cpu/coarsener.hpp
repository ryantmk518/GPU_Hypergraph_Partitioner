#pragma once
#include "graph/graph.hpp"

std::vector<uint8_t> uncoarsenGraph(Graph &coarseGraph, Graph &fineGraph, std::vector<uint8_t> nodeToPart, int &imbalance);
Graph coarsenOnceCpu(Graph *inputGraph);
std::vector<Graph> coarsenGraph(Graph *inputGraph, NodeIdx targetNumNodes);
