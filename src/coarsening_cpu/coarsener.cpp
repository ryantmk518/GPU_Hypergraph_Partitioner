#include "coarsening_cpu/coarsener.hpp"

std::vector<uint8_t> uncoarsenGraph(Graph &coarse_graph, Graph &fine_graph, std::vector<uint8_t> nodeToPart, int &imbalance) {
  std::vector<NodeIdx> &coarse_node_to_supernode = coarse_graph.node_to_supernode;
  std::vector<uint8_t> node_to_supernode;
  NodeIdx fine_graph_nodes = fine_graph.num_nodes;

  int part1 = 0;
  int part2 = 0;
  for (NodeIdx node_idx = 0; node_idx < fine_graph_nodes; node_idx++) {
    uint32_t childNodePart = nodeToPart[coarse_node_to_supernode[node_idx]];
    if (childNodePart == 0)
      part1++;
    else if (childNodePart == 1)
      part2++;
    else
      std::cout << "ILLEGAL PARTITION FOUND IN UNCOARSEN" << std::endl;
    node_to_supernode.push_back(childNodePart);
  }
  int size_diff = part1 - part2;
  imbalance = size_diff < 0 ? -1 * size_diff : size_diff;
  return node_to_supernode;
}

std::vector<Graph> coarsenGraph(Graph *inputGraph, NodeIdx targetNumNodes) {

  std::vector<Graph> coarsenedGraphs;
  coarsenedGraphs.push_back(*inputGraph);
  NodeIdx numNodes = inputGraph->num_nodes;

  while (numNodes > targetNumNodes) {
    std::cout << numNodes << std::endl;
    Graph coarseGraph = std::move(coarsenOnceCpu(&(coarsenedGraphs.back())));
    numNodes = coarseGraph.num_nodes;
    coarsenedGraphs.push_back(std::move(coarseGraph));
  }

  return coarsenedGraphs;
}

Graph coarsenOnceCpu(Graph *inputGraph) {
  std::vector<HyperedgeIdx> &edgeStarts = inputGraph->hyperedge_to_nodes_row_ptr;
  std::vector<NodeIdx> &nodeList = inputGraph->hyperedge_to_nodes_col_idx;
  std::vector<NodeIdx> &nodeWeights = inputGraph->node_weights;
  HyperedgeIdx numEdges = inputGraph->num_hyperedges;
  HyperedgeIdx numNodes = inputGraph->num_nodes;

  // Create a new vector of pairs (edgeIdx, edgeDegree)
  std::vector<std::pair<HyperedgeIdx, HyperedgeIdx>> edgeDegIdxPairs;
  for (HyperedgeIdx edgeIdx = 0; edgeIdx < numEdges; edgeIdx++) {
    NodeIdx edgeSize = edgeStarts[edgeIdx+1] - edgeStarts[edgeIdx];
    edgeDegIdxPairs.push_back(std::make_pair(edgeSize, edgeIdx));
  }

  // Sort by lowest degree edges first, edgeIdx for tie breaker
  std::sort(edgeDegIdxPairs.begin(), edgeDegIdxPairs.end());

  // Iterate through degree sorted edges, each edge claims all the unclaimed nodes in the edge if more than 1 to claim
  NodeIdx numSupernodes = 0;
  NodeIdx* nodeToSupernode  = (NodeIdx*) malloc(sizeof(NodeIdx)*numNodes);
  NodeIdx* supernodeWeights = (NodeIdx*) malloc(sizeof(NodeIdx)*numNodes);
  bool*    nodeClaimed      = (bool*)    malloc(sizeof(bool)*numNodes);

  if (nodeToSupernode == nullptr || supernodeWeights == nullptr || nodeClaimed == nullptr) {
    std::cout << "Malloc failed too bad so sad" << std::endl;
    return Graph();
  }

  std::fill_n(nodeClaimed, numNodes, false);
  for (const auto &edgeDegIdxPair : edgeDegIdxPairs) {
    NodeIdx edgeStart = edgeStarts[edgeDegIdxPair.second];
    NodeIdx edgeEnd = edgeStarts[edgeDegIdxPair.second+1];
    std::vector<NodeIdx> claimedNodes;

    // Check how many nodes this edge wants to claim
    for (NodeIdx nodeIdx = edgeStart; nodeIdx < edgeEnd; nodeIdx++) {
      NodeIdx node = nodeList[nodeIdx];
      if (!nodeClaimed[node]) {
        claimedNodes.push_back(node);
      }
    }

    // Only claim the nodes if there's more than one to claim
    if (claimedNodes.size() > 1) {
      NodeIdx claimedNodeWeight = 0;
      for (const auto &node : claimedNodes) {
        nodeToSupernode[node] = numSupernodes;
        nodeClaimed[node] = true;
        claimedNodeWeight += nodeWeights[node];
      }
      supernodeWeights[numSupernodes] = claimedNodeWeight;
      numSupernodes++;
    }
  }

  // Merge singleton nodes with other already merged nodes
  for (const auto &edgeDegIdxPair : edgeDegIdxPairs) {
    NodeIdx edgeStart = edgeStarts[edgeDegIdxPair.second];
    NodeIdx edgeEnd = edgeStarts[edgeDegIdxPair.second+1];
    uint32_t numClaimedNodes = 0;
    NodeIdx lastClaimedNode;

    for (NodeIdx nodeIdx = edgeStart; nodeIdx < edgeEnd; nodeIdx++) {
      NodeIdx node = nodeList[nodeIdx];
      if (!nodeClaimed[node]) {
        lastClaimedNode = node;
        numClaimedNodes++;
      }
    }
    // If claiming a single node, see if it can be merged into another node in the same hyperedge
    if (numClaimedNodes == 1) {
      bool foundMinMergeCand = false;
      uint32_t minMergeCand = MAX_NODE_IDX;
      uint32_t minMergeCandSize = MAX_NODE_IDX;
      for (NodeIdx nodeIdx = edgeStart; nodeIdx < edgeEnd; nodeIdx++) {
        NodeIdx node = nodeList[nodeIdx];
        if (node != lastClaimedNode) {
          NodeIdx supernodeWeight = supernodeWeights[nodeToSupernode[node]];
          if (supernodeWeight < minMergeCandSize) {
            minMergeCand = node;
            minMergeCandSize = supernodeWeight;
            foundMinMergeCand = true;
          }
        }
      }
      if (foundMinMergeCand) {
        nodeToSupernode[lastClaimedNode] = nodeToSupernode[minMergeCand];
        supernodeWeights[nodeToSupernode[minMergeCand]] += nodeWeights[lastClaimedNode];
      } else {
        nodeToSupernode[lastClaimedNode] = numSupernodes;
        supernodeWeights[numSupernodes] = nodeWeights[lastClaimedNode];
        numSupernodes++;
      }
    }
  }

  // Iterate through the CSR edges, create new edge based on deduplicated supernodes, and delete completely merged edges
  std::vector<HyperedgeIdx> coarseEdgeStarts;
  std::vector<NodeIdx> coarseNodeList;
  coarseEdgeStarts.push_back(coarseNodeList.size());
  for (HyperedgeIdx edgeIdx = 0; edgeIdx < numEdges; edgeIdx++) {
    // Coarse Edge Start

    // Supernode Deduplication and CSR insertion
    std::unordered_set<NodeIdx> nodeSeenInEdge;
    NodeIdx edgeStart = edgeStarts[edgeIdx];
    NodeIdx edgeEnd = edgeStarts[edgeIdx+1];
    std::vector<NodeIdx> coarseOneEdgeNodeList;
    for (NodeIdx nodeIdx = edgeStart; nodeIdx < edgeEnd; nodeIdx++) {
      NodeIdx supernode = nodeToSupernode[nodeList[nodeIdx]];
      // If not duplicate, add to CSR
      if (!nodeSeenInEdge.count(supernode)) {
        nodeSeenInEdge.insert(supernode);
        coarseOneEdgeNodeList.push_back(supernode);
      }
    }
    // Only add to CSR if the edge is not deleted
    if (nodeSeenInEdge.size() > 1) {
      coarseNodeList.insert(coarseNodeList.end(), coarseOneEdgeNodeList.begin(), coarseOneEdgeNodeList.end());
      coarseEdgeStarts.push_back(coarseNodeList.size());
    }
  }

  // Create Graph based on the CSR
  Graph outputGraph;
  outputGraph.num_hyperedges = coarseEdgeStarts.size() - 1;
  outputGraph.num_nodes = numSupernodes;
  outputGraph.hyperedge_to_nodes_row_ptr = std::move(coarseEdgeStarts);
  outputGraph.hyperedge_to_nodes_col_idx = std::move(coarseNodeList);
  outputGraph.node_to_supernode.assign(nodeToSupernode, nodeToSupernode+numNodes);
  outputGraph.node_weights.assign(supernodeWeights, supernodeWeights+numSupernodes);

  free(nodeToSupernode);
  free(supernodeWeights);
  free(nodeClaimed);

  return outputGraph;
}
