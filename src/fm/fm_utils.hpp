#pragma once

#include "graph/graph.hpp"

int compute_cut (const Graph& g, const std::vector<uint8_t>& partition);
void print_partition_stats(const Graph & g, const std::vector<uint8_t> & partition);