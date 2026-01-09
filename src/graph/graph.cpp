#include "graph.hpp"

Graph::Graph(const std::string& file_name) {
    load_hyperedge_to_nodes_csr_from_file(file_name);
    transpose_hyperedge_csr_to_node_csr();
}

std::ostream& operator<<(std::ostream &out, Graph const& graph) {
  out << graph.num_hyperedges << ' ' << graph.num_nodes << '\n';
  for (HyperedgeIdx edgeIdx = 0; edgeIdx < graph.num_hyperedges; edgeIdx++) {
    HyperedgeIdx edgeStart = graph.hyperedge_to_nodes_row_ptr[edgeIdx];
    HyperedgeIdx edgeEnd = graph.hyperedge_to_nodes_row_ptr[edgeIdx+1];
    for (NodeIdx nodeIdx = edgeStart; nodeIdx < edgeEnd - 1; nodeIdx++)
      out << graph.hyperedge_to_nodes_col_idx[nodeIdx] << ' ';
    out << graph.hyperedge_to_nodes_col_idx[edgeEnd - 1] << '\n';
  }
  for (const auto& nodeWeight : graph.node_weights)
    out << nodeWeight << ' ';
  return out;
}

inline size_t Graph::convert_one_indexed_to_zero_indexed(size_t x) const {
    return x - 1;
}

inline size_t Graph::convert_zero_indexed_to_one_indexed(size_t x) const {
    return x + 1;
}

void Graph::load_hyperedge_to_nodes_csr_from_file(const std::string& file_name) {
    std::ifstream input_file(file_name);

    if (!input_file.is_open()) {
        std::cerr << "Error: unable to open file " << file_name << "\n";
    }

    std::string line;

    std::getline(input_file, line);
    std::istringstream iss(line);

    iss >> num_hyperedges;
    iss >> num_nodes;

    std::vector<NodeIdx> hyperedge_sizes;
    std::vector<NodeIdx> flat_nodes;
    hyperedge_sizes.reserve(num_hyperedges);

    size_t line_count = 0;
    while (std::getline(input_file, line)) {
        if (line.empty()) continue;

        std::istringstream iss(line);
        NodeIdx node;
        NodeIdx count = 0;
        while (iss >> node) {
            NodeIdx zero_indexed_node = convert_one_indexed_to_zero_indexed(node);
            if (zero_indexed_node < 0 || zero_indexed_node >= num_nodes) {
                std::cerr << "Improper node index: " << zero_indexed_node << "\n";
            }
            flat_nodes.push_back(zero_indexed_node);
            adj_list_to_edge.push_back(line_count);
            ++count;
        }
        hyperedge_sizes.push_back(count);
        ++line_count;
    }
    for (int i = 0; i < num_nodes; i++)
      node_weights.push_back(1);

    if (line_count != num_hyperedges) {
        std::cerr << "Warning: header says " << num_hyperedges << " hyperedges but the file has only " << line_count << " lines\n";
    }

    for (NodeIdx i = 0; i < num_nodes; i++)
      node_weights.push_back(1);

    hyperedge_to_nodes_row_ptr.resize(num_hyperedges + 1);
    hyperedge_to_nodes_row_ptr[0] = 0;
    for (HyperedgeIdx i = 0; i < num_hyperedges; ++i) {
        hyperedge_to_nodes_row_ptr[i+1] = hyperedge_to_nodes_row_ptr[i] + hyperedge_sizes[i];
    }
    hyperedge_to_nodes_col_idx = std::move(flat_nodes);
}

void Graph::transpose_hyperedge_csr_to_node_csr() {
    node_to_hyperedges_row_ptr.assign(num_nodes + 1, 0);

    for (NodeIdx n : hyperedge_to_nodes_col_idx) {
        ++node_to_hyperedges_row_ptr[n+1];
    }

    for (NodeIdx i = 1; i <= num_nodes; ++i) {
        node_to_hyperedges_row_ptr[i] += node_to_hyperedges_row_ptr[i - 1];
    }


    size_t nnz = hyperedge_to_nodes_col_idx.size();
    node_to_hyperedges_col_idx.resize(nnz);

    std::vector<uint32_t> offset = node_to_hyperedges_row_ptr;

    for (HyperedgeIdx e = 0; e < num_hyperedges; ++e) {
        for (size_t j = hyperedge_to_nodes_row_ptr[e]; j < hyperedge_to_nodes_row_ptr[e + 1]; ++j) {
            NodeIdx node = hyperedge_to_nodes_col_idx[j];
            size_t pos = offset[node]++;
            node_to_hyperedges_col_idx[pos] = e;
        }
    }
}

void Graph::build_node_neighbors_csr() {
    std::vector<std::unordered_set<NodeIdx>> temp_neighbors(num_nodes);

    for (HyperedgeIdx e = 0; e < num_hyperedges; ++e) {
        NodeIdx start = hyperedge_to_nodes_row_ptr[e];
        NodeIdx end = hyperedge_to_nodes_row_ptr[e+1];
        for (NodeIdx i = start; i < end; ++i) {
            NodeIdx u = hyperedge_to_nodes_col_idx[i];
            for (NodeIdx j = start; j < end; ++j) {
                NodeIdx v = hyperedge_to_nodes_col_idx[j];
                if (u != v) temp_neighbors[u].insert(v);
            }
        }
    }

    node_neighbors_row_ptr.resize(num_nodes + 1);
    node_neighbors_row_ptr[0] = 0;
    for (NodeIdx i = 0; i < num_nodes; ++i) {
        node_neighbors_row_ptr[i+1] = node_neighbors_row_ptr[i] + temp_neighbors[i].size();
    }

    node_neighbors_col_idx.resize(node_neighbors_row_ptr[num_nodes]);

    for (NodeIdx i = 0; i < num_nodes; ++i) {
        NodeIdx offset = node_neighbors_row_ptr[i];
        NodeIdx k = 0;
        for (NodeIdx neighbor : temp_neighbors[i]) {
            node_neighbors_col_idx[offset + k] = neighbor;
            ++k;
        }
    }
}

void Graph::print_info(bool use_zero_indexing) const {
    std::cout << "Num hyperedges = " << num_hyperedges << "\n";
    std::cout << "num nodes = " << num_nodes << "\n";

    std::cout << "\n";

    std::cout << "== HYPEREDGE -> NODES ==\n";
    for (HyperedgeIdx e = 0; e < num_hyperedges; ++e) {
        std::cout << "E " << (use_zero_indexing ? e : convert_zero_indexed_to_one_indexed(e)) << ": ";
        for (NodeIdx n = hyperedge_to_nodes_row_ptr[e]; n < hyperedge_to_nodes_row_ptr[e+1]; ++n) {
            NodeIdx node = hyperedge_to_nodes_col_idx[n];
            std::cout << (use_zero_indexing ? node : convert_zero_indexed_to_one_indexed(node)) << " ";
        }
        std::cout << "\n";
    }

    std::cout << "\n";

    std::cout << "== NODE -> HYPEREDGES ==\n";
    for (NodeIdx n = 0; n < num_nodes; ++n) {
        std::cout << "N " << (use_zero_indexing ? n : convert_zero_indexed_to_one_indexed(n)) << ": ";
        for (HyperedgeIdx e = node_to_hyperedges_row_ptr[n]; e < node_to_hyperedges_row_ptr[n+1]; ++e) {
            HyperedgeIdx edge = node_to_hyperedges_col_idx[e];
            std::cout << (use_zero_indexing ? edge : convert_zero_indexed_to_one_indexed(edge)) << " ";
        }
        std::cout << "\n";
    }
}

NodeIdx Graph::max_neighbors() const {
    NodeIdx max_neighbors = 0;

    for (NodeIdx n = 0; n < num_nodes; ++n) {
        std::unordered_set<NodeIdx> neighbors;

        for (HyperedgeIdx e_ptr = node_to_hyperedges_row_ptr[n]; e_ptr < node_to_hyperedges_row_ptr[n+1]; ++e_ptr) {
            HyperedgeIdx e = node_to_hyperedges_col_idx[e_ptr];

            for (size_t n_ptr = hyperedge_to_nodes_row_ptr[e]; n_ptr < hyperedge_to_nodes_row_ptr[e+1]; ++n_ptr) {
                NodeIdx neighbor = hyperedge_to_nodes_col_idx[n_ptr];
                if (neighbor != n) {
                    neighbors.insert(neighbor);
                }
            }
        }

        max_neighbors = std::max<NodeIdx>(max_neighbors, neighbors.size());
    }

    return max_neighbors;
}
