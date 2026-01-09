#include "initpart/initpart.cuh"
#include "graph/graph.hpp"
#include "fm/fm.hpp"
#include <vector>
#include <queue>
#include <iostream>

#include <numeric>      // std::iota
#include <algorithm>    // std::sort, std::stable_sort
#include <cmath>

std::vector<NodeIdx> sort_indexes(const std::vector<int> &v) {

  // initialize original index locations
  std::vector<NodeIdx> idx(v.size());
  std::iota(idx.begin(), idx.end(), 0);

  // sort indexes based on comparing values in v
  // using std::stable_sort instead of std::sort
  // to avoid unnecessary index re-orderings
  // when v contains elements of equal values 
  stable_sort(idx.begin(), idx.end(),
       [&v](size_t i1, size_t i2) {
            if(v[i1] == v[i2]) return i1 < i1;
            return v[i1] > v[i2];
        });

  return idx;
}

void generate_bfs_partition_cpu(const Graph & g, std::vector<uint8_t> & partition, uint32_t seed) {
    // Setup PRNG
    std::mt19937 gen(seed);

    if(g.num_nodes < 2) {
        // Print warning?
    }

    // Default all nodes to partition 0
    std::fill(partition.begin(), partition.end(), 0);
    const NodeIdx half_node_count = g.num_nodes / 2;

    // Pick random root
    NodeIdx root1_idx = gen() % g.num_nodes;
    std::cout << "[initpart] BFS init part with half_node_count " << half_node_count << std::endl;
    std::cout << "[initpart] BFS init part starting at node " << root1_idx << std::endl;

    std::vector<bool> visited_hyperedge(g.num_hyperedges, false);

    std::queue<NodeIdx> q;
    q.push(root1_idx);
    partition[root1_idx] = 1;
    NodeIdx r1_size = 1;
    
    while(r1_size < half_node_count) {
        if(q.empty()) {
            // If empty, restart partitioning at first available spot after random seed
            for(size_t i = 0; i < partition.size(); ++i) {
                NodeIdx randomOffset = (i + root1_idx) % partition.size();
                if(partition[randomOffset] == 0) {
                    q.push(randomOffset);
                    partition[randomOffset] = 1;
                    ++r1_size;
                    break;
                }
            }
        }

        NodeIdx visitNode = q.front();
        q.pop();

        NodeIdx he_start = g.node_to_hyperedges_row_ptr[visitNode];
        NodeIdx he_end   = g.node_to_hyperedges_row_ptr[visitNode + 1];

        for (NodeIdx idx = he_start; idx < he_end; ++idx) {
            HyperedgeIdx he = g.node_to_hyperedges_col_idx[idx];

            if (visited_hyperedge[he]) continue;
            visited_hyperedge[he] = true;

            // Expand to nodes in this hyperedge
            HyperedgeIdx n_start = g.hyperedge_to_nodes_row_ptr[he];
            HyperedgeIdx n_end   = g.hyperedge_to_nodes_row_ptr[he + 1];

            for (HyperedgeIdx n_idx = n_start; n_idx < n_end; ++n_idx) {
                NodeIdx v = g.hyperedge_to_nodes_col_idx[n_idx];

                if (partition[v] == 0) {
                    partition[v] = 1;
                    ++r1_size;
                    q.push(v);

                    if(r1_size >= half_node_count) return;
                }
            }
        }
    }

    std::cout << "[initpart] BFS init part finished with r1_size " << r1_size << std::endl;
}

void generate_ghg_partition_cpu(const Graph & g, std::vector<uint8_t> & partition) {
    // Setup PRNG
    uint32_t seed = 12345;
    std::mt19937 gen(seed);

    if(g.num_nodes < 2) {
        // Print warning?
    }

    // Default all nodes to unpartitioned (partition 2)
    // Partition 3 is unpartitioned, but visited    
    std::fill(partition.begin(), partition.end(), 2);
    const NodeIdx half_node_count = g.num_nodes / 2;

    // Pick random root
    NodeIdx root0_idx = gen() % g.num_nodes;
    NodeIdx root1_idx;

    std::vector<bool> visited_hyperedge(g.num_hyperedges, false);

    // Set root1 to "furthest" from root0 using bfs
    std::queue<NodeIdx> q;
    q.push(root0_idx);
    while(!q.empty()) {
        if(q.empty()) {
            return;
        }

        root1_idx = q.front();
        q.pop();

        NodeIdx he_start = g.node_to_hyperedges_row_ptr[root1_idx];
        NodeIdx he_end   = g.node_to_hyperedges_row_ptr[root1_idx + 1];

        for (NodeIdx idx = he_start; idx < he_end; ++idx) {
            HyperedgeIdx he = g.node_to_hyperedges_col_idx[idx];

            if (visited_hyperedge[he]) continue;
            visited_hyperedge[he] = true;

            // Expand to nodes in this hyperedge
            HyperedgeIdx n_start = g.hyperedge_to_nodes_row_ptr[he];
            HyperedgeIdx n_end   = g.hyperedge_to_nodes_row_ptr[he + 1];

            for (HyperedgeIdx n_idx = n_start; n_idx < n_end; ++n_idx) {
                NodeIdx v = g.hyperedge_to_nodes_col_idx[n_idx];

                if (partition[v] == 2) {
                    partition[v] = 3;
                    q.push(v);
                }
            }
        }
    }

    std::queue<NodeIdx> q0;
    std::queue<NodeIdx> q1;

    q0.push(root0_idx);
    q1.push(root1_idx);

    partition[root0_idx] = 0;
    partition[root1_idx] = 1;

    NodeIdx r0_size = 1;
    NodeIdx r1_size = 1;

    bool r0_turn = true;

    std::fill(visited_hyperedge.begin(), visited_hyperedge.end(), false);

    while(!q0.empty() && !q1.empty()) {
        // TODO bmn4 - handle disjoint hypgergraphs, can't assume q will be non-empty

        NodeIdx visitNode;
        if(r0_turn) {
            if(q0.empty()) {
                r0_turn = false;
                continue;
            }
            visitNode = q0.front();
            q0.pop();
        } else {
            if(q1.empty()) {
                r0_turn = true;
                continue;
            }
            visitNode = q1.front();
            q1.pop();
        }

        NodeIdx he_start = g.node_to_hyperedges_row_ptr[visitNode];
        NodeIdx he_end   = g.node_to_hyperedges_row_ptr[visitNode + 1];

        for (NodeIdx idx = he_start; idx < he_end; ++idx) {
            HyperedgeIdx he = g.node_to_hyperedges_col_idx[idx];

            if (visited_hyperedge[he]) continue;
            visited_hyperedge[he] = true;

            // Expand to nodes in this hyperedge
            HyperedgeIdx n_start = g.hyperedge_to_nodes_row_ptr[he];
            HyperedgeIdx n_end   = g.hyperedge_to_nodes_row_ptr[he + 1];

            for (HyperedgeIdx n_idx = n_start; n_idx < n_end; ++n_idx) {
                NodeIdx v = g.hyperedge_to_nodes_col_idx[n_idx];

                if (partition[v] > 1) {
                    if(r0_turn) {
                        partition[v] = 0;
                        q0.push(v);
                        ++r0_size;
                        if(r0_size >= half_node_count) {
                            q0 = {};
                            idx = he_end;
                            break;
                        }
                    } else {
                        partition[v] = 1;
                        q1.push(v);
                        ++r1_size;
                        if(r1_size >= half_node_count) {
                            q1 = {};
                            idx = he_end;
                            break;
                        }
                    }

                }
            }
        }

        r0_turn = !r0_turn;
        std::cout << "sizes (" << half_node_count <<"): " << r0_size << "/" << r1_size << std::endl;
    }

    std::cout << "sizes: " << r0_size << "/" << r1_size << std::endl;

    NodeIdx fillVal = q0.empty() ? 1 : 0;

    for(size_t i = 0; i < partition.size(); ++i) {
        std::cout << "Node " << i << ": " << partition[i] << "/";
        if(partition[i] > 1) partition[i] = fillVal;
        std::cout << partition[i] << std::endl;
    }
}

void generate_bipart_partition_cpu(const Graph & g, std::vector<uint8_t> & partition) {
    // Default all nodes to partition 0
    std::fill(partition.begin(), partition.end(), 0);
    const NodeIdx half_node_count = g.num_nodes / 2;
    const NodeIdx sqrtn = std::sqrt(g.num_nodes);
    // const NodeIdx sqrtn = 1;
    NodeIdx part1_size = 0;

    std::vector<int> gains;
    std::vector<NodeIdx> gain_ranks;

    while (part1_size < half_node_count) {
        gains = compute_gains(g, partition);
        gain_ranks = sort_indexes(gains);

        std::cout << "Current Cut: " << compute_cut(g, partition) << std::endl;

        std::cout << "Gains:" << "\n";
        for(int i = 0; i < g.num_nodes; ++i) {
            std::cout << gains[i] << " ";
        }
        std::cout << std::endl;
        std::cout << "Gain Idx:" << "\n";
        for(int i = 0; i < g.num_nodes; ++i) {
            std::cout << gain_ranks[i] << " ";
        }
        std::cout << std::endl;
        std::cout << "Sorted gains:" << "\n";
        for(int i = 0; i < g.num_nodes; ++i) {
            if(partition[gain_ranks[i]] == 1) std::cout << "F";
            std::cout << gains[gain_ranks[i]] << " ";
        }
        std::cout << std::endl;

        NodeIdx iterationAdds = 0;

        for(NodeIdx i = 0; i < g.num_nodes && iterationAdds < sqrtn && part1_size < half_node_count; ++i) {
            const NodeIdx nodeIdx = gain_ranks[i];
            if(partition[nodeIdx] == 0) {
                std::cout << "Adding node " << nodeIdx << "(gain " << gains[nodeIdx] << ")" << std::endl;
                partition[nodeIdx] = 1;
                ++iterationAdds;
                ++part1_size;
            }            
        }
    }
}

void generate_random_partition_cpu(std::vector<uint8_t>& partition, uint32_t seed) {
    int num_nodes = partition.size();
    int half = num_nodes/2;
    std::fill(partition.begin(), partition.begin() + half, 0);
    std::fill(partition.begin() + half, partition.end(), 1);
    std::mt19937 gen(seed);
    std::shuffle(partition.begin(), partition.end(), gen);
}

void generate_initial_partition(const Graph & g, std::vector<uint8_t>& partition, InitPartitionType partType, uint32_t seed) {
    switch(partType) {
        case InitPartitionType::RANDOM:
            generate_random_partition_cpu(partition, seed);
            break;
        case InitPartitionType::BFS:
            generate_bfs_partition_cpu(g, partition, seed);
            break;
        case InitPartitionType::GHG:
            generate_ghg_partition_cpu(g, partition);
            break;
        case InitPartitionType::BIPART:
            generate_bipart_partition_cpu(g, partition);
            break;
    }
}