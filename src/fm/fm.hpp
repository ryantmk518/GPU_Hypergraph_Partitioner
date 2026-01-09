#pragma once
#include "graph/graph.hpp"
#include "initpart/initpart.cuh"
#include "fm/fm_utils.hpp"
#include "fm/fm.hpp"

#define NUM_PARTITIONS 2
#define GAIN_INVALID 0xF0000000

void refine(const Graph& g, std::vector<uint8_t>& partition);
void rebalance(const Graph& g, std::vector<uint8_t>& partition, int desired_imbalance);
std::vector<int> compute_gains(const Graph& g, const std::vector<uint8_t>& partition);

