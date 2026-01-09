#include "gpu_graph.cuh"

void GPUGraph::cpu_graph_to_gpu_graph(const Graph& g) {
    size_t num_bytes;

    this->num_hyperedges = g.num_hyperedges;
    this->num_nodes = g.num_nodes;

    num_bytes = sizeof(HyperedgeIdx)*g.hyperedge_to_nodes_row_ptr.size();
    CUDA_CHECK(cudaMalloc((void**)&this->hyperedge_to_nodes_row_ptr_d, num_bytes));
    CUDA_CHECK(cudaMemcpy(this->hyperedge_to_nodes_row_ptr_d, g.hyperedge_to_nodes_row_ptr.data(), num_bytes, cudaMemcpyHostToDevice));

    num_bytes = sizeof(NodeIdx)*g.hyperedge_to_nodes_col_idx.size();
    CUDA_CHECK(cudaMalloc((void**)&this->hyperedge_to_nodes_col_idx_d, num_bytes));
    CUDA_CHECK(cudaMemcpy(this->hyperedge_to_nodes_col_idx_d, g.hyperedge_to_nodes_col_idx.data(), num_bytes, cudaMemcpyHostToDevice));

    num_bytes = sizeof(NodeIdx)*g.node_to_hyperedges_row_ptr.size();
    CUDA_CHECK(cudaMalloc((void**)&this->node_to_hyperedges_row_ptr_d, num_bytes));
    CUDA_CHECK(cudaMemcpy(this->node_to_hyperedges_row_ptr_d, g.node_to_hyperedges_row_ptr.data(), num_bytes, cudaMemcpyHostToDevice));

    num_bytes = sizeof(HyperedgeIdx)*g.node_to_hyperedges_col_idx.size();
    CUDA_CHECK(cudaMalloc((void**)&this->node_to_hyperedges_col_idx_d, num_bytes));
    CUDA_CHECK(cudaMemcpy(this->node_to_hyperedges_col_idx_d, g.node_to_hyperedges_col_idx.data(), num_bytes, cudaMemcpyHostToDevice));
    // TODO: add Josh's stuff
}

// Does not free the gpu graph; simply copies the gpu graph to the cpu for debugging purposes
Graph GPUGraph::gpu_graph_to_cpu_graph() {
    Graph g;
    size_t num_elems;
    size_t num_bytes;
    g.num_hyperedges = this->num_hyperedges;
    g.num_nodes = this->num_nodes;

    num_elems = num_hyperedges + 1;
    num_bytes = num_elems * sizeof(HyperedgeIdx);
    g.hyperedge_to_nodes_row_ptr = std::vector<HyperedgeIdx>(num_elems);
    CUDA_CHECK(cudaMemcpy(g.hyperedge_to_nodes_row_ptr.data(), this->hyperedge_to_nodes_row_ptr_d, num_bytes, cudaMemcpyDeviceToHost));

    num_elems = g.hyperedge_to_nodes_row_ptr[g.hyperedge_to_nodes_row_ptr.size()-1];
    num_bytes = num_elems * sizeof(NodeIdx);
    g.hyperedge_to_nodes_col_idx = std::vector<NodeIdx>(num_elems);
    CUDA_CHECK(cudaMemcpy(g.hyperedge_to_nodes_col_idx.data(), this->hyperedge_to_nodes_col_idx_d, num_bytes, cudaMemcpyDeviceToHost));

    num_elems = num_nodes + 1;
    num_bytes = num_elems * sizeof(NodeIdx);
    g.node_to_hyperedges_row_ptr = std::vector<NodeIdx>(num_elems);
    CUDA_CHECK(cudaMemcpy(g.node_to_hyperedges_row_ptr.data(), this->node_to_hyperedges_row_ptr_d, num_bytes, cudaMemcpyDeviceToHost));

    num_elems = g.node_to_hyperedges_row_ptr[g.node_to_hyperedges_row_ptr.size()-1];
    num_bytes = num_elems * sizeof(HyperedgeIdx);
    g.node_to_hyperedges_col_idx = std::vector<HyperedgeIdx>(num_elems);
    CUDA_CHECK(cudaMemcpy(g.node_to_hyperedges_col_idx.data(), this->node_to_hyperedges_col_idx_d, num_bytes, cudaMemcpyDeviceToHost));

    // TODO: add Josh's stuff

    return g;
}

void GPUGraph::free_gpu_graph() {
    cudaFree(this->hyperedge_to_nodes_row_ptr_d);
    cudaFree(this->hyperedge_to_nodes_col_idx_d);
    cudaFree(this->node_to_hyperedges_row_ptr_d);
    cudaFree(this->node_to_hyperedges_col_idx_d);
}