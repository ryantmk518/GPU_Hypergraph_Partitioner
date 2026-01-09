#include "fm/fm_utils.hpp"
#include "graph/graph.hpp"

int compute_cut (const Graph& g, const std::vector<uint8_t>& partition) {
    int cut = 0;
    for (HyperedgeIdx h = 0; h < g.num_hyperedges; ++h) {
        NodeIdx n_s = g.hyperedge_to_nodes_row_ptr[h];
        NodeIdx n_e = g.hyperedge_to_nodes_row_ptr[h+1];
        if (n_e <= n_s) continue;
        int og_part = partition[g.hyperedge_to_nodes_col_idx[n_s]];
        bool is_cut = false;
        for (NodeIdx n = n_s+1; n < n_e; ++n) {
            NodeIdx node = g.hyperedge_to_nodes_col_idx[n];
            if (partition[node] != og_part) {
                is_cut = true;
                break;
            }
        }
        if (is_cut) ++cut;
    }
    return cut;
}

void print_partition_stats(const Graph & g, const std::vector<uint8_t> & partition) {
    size_t part0_size = 0;
    size_t part1_size = 0;

    for (int i = 0; i < partition.size(); ++i) {
        // printf("final part = %u\n", partition[i]);
        if(partition[i] == 0) {
            ++part0_size;
        } else {
            ++part1_size;
        }
    }
    std::cout << "Hypergraph Node count: " << partition.size() << std::endl;
    std::cout << "Partition 0 size: " << part0_size << std::endl;
    std::cout << "Partition 1 size: " << part1_size << std::endl;
    int cut = compute_cut(g, partition);
    std::cout << "cut = " << cut << "\n";
}