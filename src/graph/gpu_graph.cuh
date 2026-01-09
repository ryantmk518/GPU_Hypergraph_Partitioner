#pragma once
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stdout, "CUDA error %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            abort(); \
        } \
    } while (0)

#include "graph.hpp"

// all pointers refer to GPU memory (see cpu_graph_to_gpu_graph() function)
class GPUGraph {
public:
    // builder function
    void cpu_graph_to_gpu_graph(const Graph& g);

    Graph gpu_graph_to_cpu_graph();

    void free_gpu_graph();

    HyperedgeIdx num_hyperedges;
    NodeIdx num_nodes;

    HyperedgeIdx* hyperedge_to_nodes_row_ptr_d;
    NodeIdx* hyperedge_to_nodes_col_idx_d;

    NodeIdx* node_to_hyperedges_row_ptr_d;
    HyperedgeIdx* node_to_hyperedges_col_idx_d;

    // TODO: add Josh's stuff
};

