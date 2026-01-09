#pragma once
#include "graph/graph.hpp"
#include "common/fmt.hpp"
#include "common/utils.hpp"

class multiLevelGraphs {
  public:
    std::vector<HyperedgeIdx>   graphNumEdges;
    std::vector<NodeIdx>        graphNumNodes;
    std::vector<size_t>         graphAdjListSize;
    std::vector<NodeIdx *>      graphEdgeStarts;
    std::vector<NodeIdx *>      graphNodeList;
    std::vector<NodeIdx *>      graphNodeWeights;
    std::vector<HyperedgeIdx *> graphAdjToEdge;
    std::vector<NodeIdx *>      graphNodeToSupernode;
    multiLevelGraphs() = default;
    void addNewGraph(NodeIdx numNodes, HyperedgeIdx numEdges, size_t adjListSize,
                     NodeIdx *edgeStarts, NodeIdx *nodeList,
                     NodeIdx *nodeWeights, HyperedgeIdx *adjToEdge);
    void addNewMapping(NodeIdx *nodeToSupernode);
    void freeGraphs();
};

void alloc_graph(HyperedgeIdx numEdges, NodeIdx numNodes, size_t adjListSize,
                 NodeIdx **edgeStarts, NodeIdx **nodeList, NodeIdx **nodeWeights, HyperedgeIdx **adjToEdge);

void alloc_coarsener(HyperedgeIdx numEdges, NodeIdx numNodes, size_t adjListSize,
                     HyperedgeIdx **nodeMatchedEdge, HyperedgeIdx **nodeEdgeMinDeg, uint32_t **edgeNoMatch, uint32_t **edgeNoMatchScan,
                     NodeIdx **supernodeWeights, NodeIdx **nodeToSupernode, uint32_t **candSupernodes, uint32_t **candSupernodesScan,
                     uint32_t **edgeDeleted, uint32_t **edgeDeletedScan,
                     NodeIdx **coarseEdgeStarts, NodeIdx **coarseNodeList, NodeIdx **coarseAdjToEdge);

void free_graph(NodeIdx *edgeStarts, NodeIdx *nodeList, NodeIdx *nodeWeights, HyperedgeIdx *adjToEdge, NodeIdx *nodeToSupernode);

void free_coarsener(NodeIdx *nodeMatchedEdge, HyperedgeIdx *nodeEdgeMinDeg, uint32_t *edgeNoMatch, uint32_t *edgeNoMatchScan,
                    NodeIdx *candSupernodes, NodeIdx *candSupernodesScan,
                    HyperedgeIdx *edgeDeleted, HyperedgeIdx *edgeDeletedScan);

void load_graph_from_graph(Graph *inputGraph, HyperedgeIdx numEdges, size_t adjListSize,
                           NodeIdx *edgeStarts, NodeIdx *nodeList, NodeIdx *nodeWeights, HyperedgeIdx *adjToEdge);
