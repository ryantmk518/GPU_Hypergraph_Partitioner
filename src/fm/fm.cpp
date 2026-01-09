#include "fm/fm.hpp"

#include <cstdint>
#include <limits>

std::vector<int> compute_gains(const Graph& g, const std::vector<uint8_t>& partition) {
    std::vector<int> gains(g.num_nodes, 0);
    for (NodeIdx n = 0; n < g.num_nodes; ++n) {
        gains[n] = 0;
    }

    for (HyperedgeIdx h = 0; h < g.num_hyperedges; ++h) {
        int n0 = 0;
        int n1 = 0;
        NodeIdx n_start = g.hyperedge_to_nodes_row_ptr[h];
        NodeIdx n_end = g.hyperedge_to_nodes_row_ptr[h+1];
        if (n_end - n_start == 1) {
            continue;
        }
        for (NodeIdx n = n_start; n < n_end; ++n) { // for node in hyperedge
            NodeIdx node = g.hyperedge_to_nodes_col_idx[n];
            if (partition[node] == 0) {
                ++n0;
            } 
            else if (partition[node] == 1) {
                ++n1;
            }
            else {
                printf("ERROR: partition[%u] = %d", node, partition[node]);
            }
            if (n0 > 1 && n1 > 1) {
                break;
            }
        }

        for (NodeIdx n = n_start; n < n_end; ++n) {
            NodeIdx node = g.hyperedge_to_nodes_col_idx[n];
            uint8_t i = partition[node];
            int n_i;
            if (i == 0) {
                n_i = n0;
            }
            else {
                n_i = n1;
            }

            if (n_i == 1) {
                ++gains[node];
            }
            else if (n_i == n_end - n_start) {
                --gains[node];
            }
            else {
                // gain of this node is unchanged
            }
        }
    }
    return gains;
}

// TODO: sort by key
void initial_partition(const Graph& g, std::vector<uint8_t>& partition) {
    for (int i = 0; i < g.num_nodes; ++i) {
        partition[i] = 1;
    }
    std::vector<int> l_0;
    std::vector<int> l_1;
    while (1) {
        l_0.clear();
        l_1.clear();
        for (NodeIdx n = 0; n < g.num_nodes; ++n) {
            if (partition[n] == 0) {
                l_0.push_back(n);
            }
            else if (partition[n] == 1) {
                l_1.push_back(n);
            }
            else {
                std::cout << "ERROR\n";
            }
        }
        printf("l_0.size = %d\n", l_0.size());
        printf("l_1.size = %d\n", l_1.size());

        if (l_0.size() >= l_1.size()) {
            break;
        }
        std::sort(l_0.begin(), l_0.end(), std::greater<int>());
        std::sort(l_1.begin(), l_1.end(), std::greater<int>());

        int sqrt_n = (int)std::sqrt(l_1.size());
        for (int i = 0; i < sqrt_n; ++i) {
            partition[l_1[i]] = !partition[l_1[i]];
        }
        compute_gains(g, partition);
    }
}

// TODO: sort by key
#define NUM_ITERS 2
void refine(const Graph& g, std::vector<uint8_t>& partition) {
    for (int iter = 0; iter < NUM_ITERS; ++iter) {
        std::vector<int> gains = compute_gains(g, partition);
        std::vector<std::pair<int, NodeIdx>> l_0;
        std::vector<std::pair<int, NodeIdx>> l_1;
        for (NodeIdx n = 0; n < g.num_nodes; ++n) {
            if (gains[n] >= 0) {
                if (partition[n] == 0) {
                    l_0.emplace_back(gains[n], n);
                }
                else if (partition[n] == 1) {
                    l_1.emplace_back(gains[n], n);
                }
                else {
                    std::cout << "ERROR\n";
                }
            }
        }

        auto cmp = [](const auto& a, const auto& b) {
            return a.first > b.first;
        };
        std::sort(l_0.begin(), l_0.end(), cmp);
        std::sort(l_1.begin(), l_1.end(), cmp);
        int l_min = std::min(l_0.size(), l_1.size());
        printf("l_min = %d\n", l_min);
        for (int i = 0; i < l_min; ++i) {
            partition[l_0[i].second] = !partition[l_0[i].second];
            partition[l_1[i].second] = !partition[l_1[i].second];
        }
    }
}

// desired_imbalance is the desired maximum difference between the two partitions
void rebalance(const Graph& g, std::vector<uint8_t>& partition, int desired_imbalance) {
    std::vector<int> gains = compute_gains(g, partition);

    int p0_size = 0;
    int p1_size = 0;
    for (int i = 0; i < g.num_nodes; ++i) {
        if (partition[i] == 0) {
            ++p0_size;
        }
        else if (partition[i] == 1) {
            ++p1_size;
        }
        else {
            printf("ERROR: partition[%d] = %d\n", i, partition[i]);
        }
    }

    std::cout << "made it here" << "\n";

    std::vector<std::pair<int, NodeIdx>> l_0;
    std::vector<std::pair<int, NodeIdx>> l_1;
    for (NodeIdx n = 0; n < g.num_nodes; ++n) {
        if (partition[n] == 0) {
            l_0.emplace_back(gains[n], n);
        }
        else if (partition[n] == 1) {
            l_1.emplace_back(gains[n], n);
        }
        else {
            std::cout << "ERROR\n";
        }
    }

    auto cmp = [](const auto& a, const auto& b) {
        return a.first > b.first;
    };
    std::sort(l_0.begin(), l_0.end(), cmp);
    std::sort(l_1.begin(), l_1.end(), cmp);

    std::cout << "made it here part 2 " << "\n";

    int current_imbalance = std::abs(p0_size - p1_size);
    std::cout << "desired imbalance = " << desired_imbalance << "\n";
    std::cout << "current_imbalance = " << current_imbalance << "\n";
    if (p0_size > p1_size) {
        for (int i = 0; i < (current_imbalance - desired_imbalance)/2; ++i) {
            partition[l_0[i].second] = !partition[l_0[i].second];
        }
    } else {
        for (int i = 0; i < (current_imbalance - desired_imbalance)/2; ++i) {
            partition[l_1[i].second] = !partition[l_1[i].second];
        }
    }
}
