#pragma once
#include "graph/graph.hpp"
// Initial Partitioning functions

enum class InitPartitionType {
    RANDOM,
    BFS,
    GHG,
    BIPART
};

void generate_initial_partition(const Graph & g, std::vector<uint8_t>& partition, InitPartitionType partType, uint32_t seed = 12345);