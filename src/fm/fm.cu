#include "fm/fm.cuh"
#include <thrust/sort.h>
#include "graph/gpu_graph.cuh"

#define FM_CU_DEBUG

#define COMPUTE_GAINS_COARSENING 4
#define COMPUTE_GAINS_BLOCK_SIZE 256

#define LVEC_PUSHING_BLOCK_SIZE 256
#define LVEC_PUSHING_COARSENING 8

#define PARTITION_SWAPPING_BLOCK_SIZE 256
#define PARTITION_SWAPPING_COARSENING 16

__device__ int l_0_size_d;
__device__ int l_1_size_d;


__global__ void partition_swapping(
    int l_min,
    NodeIdx* l_0_node,
    NodeIdx* l_1_node,
    uint8_t* partition
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= l_min) return;
    partition[l_0_node[tid]] = !partition[l_0_node[tid]];
    partition[l_1_node[tid]] = !partition[l_1_node[tid]];
}


__global__ void l_vec_pushing(
    NodeIdx num_nodes,
    int* gains,
    uint8_t* partition,
    int* l_0_gain,
    NodeIdx* l_0_node,
    int* l_1_gain,
    NodeIdx* l_1_node
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int start_n = tid * LVEC_PUSHING_COARSENING;
    if (start_n >= num_nodes) return;

    
    for (int i = 0; i < LVEC_PUSHING_COARSENING; ++i) {
        int n = start_n + i;
        if (n >= num_nodes) break;
        int my_gain = gains[n];
        uint8_t my_partition = partition[n];
        if (my_gain >= 0) {
            if (my_partition == 0) {
                int pos = atomicAdd(&l_0_size_d, 1);
                l_0_gain[pos] = my_gain;
                l_0_node[pos] = n;
            } else {
                int pos = atomicAdd(&l_1_size_d, 1);
                l_1_gain[pos] = my_gain;
                l_1_node[pos] = n;
            }
        }
    }
}


// assume gains is already initialized to 0
__global__ void compute_gains_gpu(
    const HyperedgeIdx num_hyperedges, 
    const __restrict__ HyperedgeIdx* const hyperedge_to_nodes_row_ptr, 
    const __restrict__ NodeIdx* const hyperedge_to_nodes_col_idx, 
    int* gains, 
    const __restrict__ uint8_t* const partition
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int start_h = tid * COMPUTE_GAINS_COARSENING;
    if (start_h >= num_hyperedges) return;

    #pragma unroll
    for (int i = 0; i < COMPUTE_GAINS_COARSENING; ++i) {
        int h = start_h + i;
        if (h >= num_hyperedges) break;

        int n0 = 0;
        int n1 = 0;
        NodeIdx n_start = hyperedge_to_nodes_row_ptr[h];
        NodeIdx n_end = hyperedge_to_nodes_row_ptr[h+1];
        // if this hyperedge has only one single node return
        if (n_end - n_start == 1) {
            continue;
        }
        for (NodeIdx n = n_start; n < n_end; ++n) {
            NodeIdx node = hyperedge_to_nodes_col_idx[n];
            if (partition[node] == 0) {
                ++n0;
            }
            else if (partition[node] == 1) {
                ++n1;
            }
            #ifdef FM_CU_DEBUG
            else {
                printf("ERROR: partition[%u] = %d", node, partition[node]);
            }
            #endif

            if (n0 > 1 && n1 > 1) {
                break;
            }
        }

        for (NodeIdx n = n_start; n < n_end; ++n) {
            NodeIdx node = hyperedge_to_nodes_col_idx[n];
            uint8_t i = partition[node];
            int n_i;
            if (i == 0) {
                n_i = n0;
            }
            else {
                n_i = n1;
            }

            if (n_i == 1) {
                atomicAdd(&gains[node], 1);
            }
            else if (n_i == n_end - n_start) {
                atomicAdd(&gains[node], -1);
            }
            else {
                // gain of this node is unchanged
            }
        }
    }
}

void setup_refine_gpu(
    NodeIdx num_nodes, 
    int** gains_d, 
    int** l_0_gain_d, 
    NodeIdx** l_0_node_d,
    int** l_1_gain_d,
    NodeIdx** l_1_node_d
) {
    CUDA_CHECK(cudaMalloc((void**)gains_d, sizeof(int) * num_nodes));
    CUDA_CHECK(cudaMalloc((void**)l_0_gain_d, num_nodes * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)l_0_node_d, num_nodes * sizeof(NodeIdx)));
    CUDA_CHECK(cudaMalloc((void**)l_1_gain_d, num_nodes * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)l_1_node_d, num_nodes * sizeof(NodeIdx)));
}

void teardown_refine_gpu(int* gains_d, int* l_0_gain_d, NodeIdx* l_0_node_d, int* l_1_gain_d, NodeIdx* l_1_node_d) {
    CUDA_CHECK(cudaFree(gains_d));
    CUDA_CHECK(cudaFree(l_0_gain_d));
    CUDA_CHECK(cudaFree(l_0_node_d));
    CUDA_CHECK(cudaFree(l_1_gain_d));
    CUDA_CHECK(cudaFree(l_1_node_d));
}


#define NUM_ITERS 2
void refine_gpu(
    const GPUGraph& g_d, 
    uint8_t* partition_d, 
    int* gains_d, 
    int* l_0_gain_d,
    NodeIdx* l_0_node_d,
    int* l_1_gain_d,
    NodeIdx* l_1_node_d
    ) {
    std::chrono::_V2::system_clock::time_point start;
    std::chrono::_V2::system_clock::time_point end;
    std::chrono::duration<double, std::milli> duration;

    for (int iter = 0; iter < NUM_ITERS; ++iter) {
        CUDA_CHECK(cudaMemset(gains_d, 0, sizeof(int) * g_d.num_nodes));
        int l_0_size = 0;
        int l_1_size = 0;
        cudaMemcpyToSymbol(l_0_size_d, &l_0_size, sizeof(int));
        cudaMemcpyToSymbol(l_1_size_d, &l_1_size, sizeof(int));

        // launch compute gains kernel
        start = std::chrono::high_resolution_clock::now();
        int num_threads = (g_d.num_hyperedges + COMPUTE_GAINS_COARSENING - 1) / COMPUTE_GAINS_COARSENING;
        dim3 DimBlockGains(COMPUTE_GAINS_BLOCK_SIZE, 1, 1);
        dim3 DimGridGains((num_threads + COMPUTE_GAINS_BLOCK_SIZE - 1) / COMPUTE_GAINS_BLOCK_SIZE, 1, 1);
        compute_gains_gpu<<<DimGridGains, DimBlockGains>>>(
            g_d.num_hyperedges, 
            g_d.hyperedge_to_nodes_row_ptr_d, 
            g_d.hyperedge_to_nodes_col_idx_d,
            gains_d,
            partition_d
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
        end = std::chrono::high_resolution_clock::now();
        duration = end - start;
        std::cout << "gains computation took " << duration.count() << " milliseconds" << std::endl;

        // launch lvec pushing kernel
        start = std::chrono::high_resolution_clock::now();
        num_threads = (g_d.num_nodes + LVEC_PUSHING_COARSENING - 1) / LVEC_PUSHING_COARSENING;
        dim3 DimBlockLvec(LVEC_PUSHING_BLOCK_SIZE, 1, 1);
        dim3 DimGridLvec((num_threads + LVEC_PUSHING_BLOCK_SIZE) / LVEC_PUSHING_BLOCK_SIZE, 1, 1);
        l_vec_pushing<<<DimGridLvec, DimBlockLvec>>>(
            g_d.num_nodes,
            gains_d,
            partition_d, 
            l_0_gain_d,
            l_0_node_d,
            l_1_gain_d,
            l_1_node_d
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
        end = std::chrono::high_resolution_clock::now();
        duration = end - start;
        std::cout << "lvec pushing took " << duration.count() << " milliseconds" << std::endl;


        CUDA_CHECK(cudaMemcpyFromSymbol(&l_0_size, l_0_size_d, sizeof(int)));
        CUDA_CHECK(cudaMemcpyFromSymbol(&l_1_size, l_1_size_d, sizeof(int)));
        int l_min = std::min(l_0_size, l_1_size);
        std::cout << "lmin = " << l_min << std::endl;

        if (l_min == 0) {
            continue;
        }

        start = std::chrono::high_resolution_clock::now();
        thrust::sort_by_key(thrust::device, l_0_gain_d, l_0_gain_d + l_min, l_0_node_d, thrust::greater<int>());
        thrust::sort_by_key(thrust::device, l_1_gain_d, l_1_gain_d + l_min, l_1_node_d, thrust::greater<int>());
        end = std::chrono::high_resolution_clock::now();
        duration = end - start;
        std::cout << "sorting took " << duration.count() << " milliseconds" << std::endl;

        // launch partition swapping
        start = std::chrono::high_resolution_clock::now();
        num_threads = (l_min + PARTITION_SWAPPING_COARSENING - 1) / PARTITION_SWAPPING_COARSENING;
        dim3 DimBlockPart(PARTITION_SWAPPING_BLOCK_SIZE, 1, 1);
        dim3 DimGridPart((num_threads + PARTITION_SWAPPING_BLOCK_SIZE - 1) / PARTITION_SWAPPING_BLOCK_SIZE, 1, 1);
        partition_swapping<<<DimGridPart, DimBlockPart>>>(
            l_min,
            l_0_node_d,
            l_1_node_d,
            partition_d
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
        end = std::chrono::high_resolution_clock::now();
        duration = end - start;
        std::cout << "partition swapping took " << duration.count() << " milliseconds" << std::endl;
    }
}


void gpu_compute_gains(const GPUGraph& g_d, uint8_t* partition_d, int* gains_d) {
    int num_threads = (g_d.num_hyperedges + COMPUTE_GAINS_COARSENING - 1) / COMPUTE_GAINS_COARSENING;
    dim3 DimBlock(COMPUTE_GAINS_BLOCK_SIZE, 1, 1);
    dim3 DimGrid((num_threads + COMPUTE_GAINS_BLOCK_SIZE - 1) / COMPUTE_GAINS_BLOCK_SIZE, 1, 1);
    compute_gains_gpu<<<DimGrid, DimBlock>>>(
        g_d.num_hyperedges, 
        g_d.hyperedge_to_nodes_row_ptr_d, 
        g_d.hyperedge_to_nodes_col_idx_d,
        gains_d,
        partition_d
    );
    CUDA_CHECK(cudaDeviceSynchronize());
}