#pragma once
#include "graph/graph.hpp"
#include "graph/gpu_graph.cuh"
#include "fm/fm_utils.hpp"

void refine_gpu(
    const GPUGraph& g_d, 
    uint8_t* partition_d, 
    int* gains_d, 
    int* l_0_gain_d,
    NodeIdx* l_0_node_d,
    int* l_1_gain_d,
    NodeIdx* l_1_node_d
);

__global__ void compute_gains_gpu(
    const HyperedgeIdx num_hyperedges, 
    const __restrict__ HyperedgeIdx* const hyperedge_to_nodes_row_ptr, 
    const __restrict__ NodeIdx* const hyperedge_to_nodes_col_idx, 
    int* gains, 
    const __restrict__ uint8_t* const partition
);

__global__ void compute_gains_gpu_node_parallel (
    const HyperedgeIdx num_hyperedges,
    const NodeIdx num_nodes,

    const __restrict__ HyperedgeIdx* const hyperedge_to_nodes_row_ptr,
    const __restrict__ NodeIdx* const hyperedge_to_nodes_col_idx,
    const __restrict__ NodeIdx* const node_to_hyperedges_row_ptr,
    const __restrict__ HyperedgeIdx* const node_to_hyperedges_col_idx,
    int* gains,
    const __restrict__ uint8_t* const partition
);


void gpu_compute_gains(const GPUGraph& g_d, uint8_t* partition_d, int* gains_d);

void setup_refine_gpu(
    NodeIdx num_nodes, 
    int** gains_d, 
    int** l_0_gain_d, 
    NodeIdx** l_0_node_d,
    int** l_1_gain_d,
    NodeIdx** l_1_node_d
);

void teardown_refine_gpu(int* gains_d, int* l_0_gain_d, NodeIdx* l_0_node_d, int* l_1_gain_d, NodeIdx* l_1_node_d);