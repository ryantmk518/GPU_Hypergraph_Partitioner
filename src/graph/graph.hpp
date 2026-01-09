#pragma once

#include <vector>
#include <string>
#include <fstream>
#include <stdexcept>
#include <iostream>
#include <sstream>
#include <random>
#include <unordered_set>
#include <algorithm>
#include <span>

#define MAX_NODE_IDX 0xFFFFFFFF
#define MAX_EDGE_IDX 0xFFFFFFFF

using HyperedgeIdx = uint32_t;
using NodeIdx = uint32_t;

using GpuGraph = struct GpuGraph {
  // Sizes
  NodeIdx numNodes;
  HyperedgeIdx numEdges;
  size_t adjListSize;
  // Graph Data
  HyperedgeIdx* edgeStarts;
  NodeIdx* nodeList;
  NodeIdx* sortedNodeList;
  NodeIdx* nodeStarts;
  HyperedgeIdx* edgeList;
  HyperedgeIdx* adjToEdge;
  // Matching + Supernode Data
  HyperedgeIdx* nodeMatchedEdge; 
  HyperedgeIdx* nodeEdgeMinDeg;
  NodeIdx* supernodeSizes;

  // Coarse CSR data
  NodeIdx*  coarseCsr;
  NodeIdx*  coarseCsrStarts;
  NodeIdx*  coarseCsrEdge;
  uint32_t* coarseCsrPtr;
};

class Graph {
public:
    Graph() = default;
    explicit Graph(const std::string& file_name);

    inline size_t convert_one_indexed_to_zero_indexed(size_t x) const;

    inline size_t convert_zero_indexed_to_one_indexed(size_t x) const;

    void load_hyperedge_to_nodes_csr_from_file(const std::string& file_name);

    void transpose_hyperedge_csr_to_node_csr();

    void build_node_neighbors_csr();

    void print_info(bool use_zero_indexing = true) const;

    NodeIdx max_neighbors() const;

    HyperedgeIdx num_hyperedges = 0;
    NodeIdx num_nodes = 0;

    std::vector<HyperedgeIdx> adj_list_to_edge;

    std::vector<HyperedgeIdx> hyperedge_to_nodes_row_ptr;
    std::vector<NodeIdx> hyperedge_to_nodes_col_idx;

    std::vector<NodeIdx> node_to_hyperedges_row_ptr;
    std::vector<HyperedgeIdx> node_to_hyperedges_col_idx;

    std::vector<NodeIdx> node_neighbors_row_ptr;
    std::vector<NodeIdx> node_neighbors_col_idx;

    std::vector<NodeIdx> node_to_supernode;
    std::vector<NodeIdx> node_weights;
};

std::ostream& operator<<(std::ostream &out, Graph const& data);
