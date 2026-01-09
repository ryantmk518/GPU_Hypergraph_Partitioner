__device__ void mergeNodes() {
}

__device__ void constructCoarseGraph() {

}

__device__ void coarsenOnce(node_t *const nodes, const size_t numNodes,                                          // Node List
                            edge_t *const edges, const size_t numEdges,                                          // Edge List
                            const edge_start_idx_t *const edgeNodeStarts, const node_idx_t *const edgeNodeLists, // hGraph CSR
                            const node_idx_t *const weightList, const edge_idx_t *const adjIdxToEdgeIdx
                            const node_idx_t *edgeSupernodeLists
    ) {

  uint32_t tx       = blockDim.x * blockIdx.x + threadIdx.x;
  uint32_t thrInKer = gridDim.x * blockDim.x;

  nodeEdgeMatching(node_t *nodes, size_t numNodes,
                   edge_t *edges, size_t numEdges,
                   edge_start_idx_t *edgeNodeStarts, node_idx_t *edgeNodeLists);

  // If the node at this adjList entry is matched to the edge, mark weight as 1
  for (uint64_t adjListIdx = tx; adjListIdx < edgeNodeStarts[numEdges]; adjListIdx += thrInKer) {
    node_t *node = nodes[edgeNodeLists[adjListIdx]];
    weightList[adjListIdx] = (adjToEdgeIdx[adjListIdx] == node->edge) ? 1 : 0;
  }

  // Inclusive Scan on the weightList

  // Check if node in this adjList entry is matched to the hyperedge, and whether the supernode as weight left
  for (uint64_t adjListIdx = tx; adjListIdx < edgeNodeStarts[numEdges]; adjListIdx += thrInKer) {
    // Subtract the sum weights from previous adjList entries from this entry to get local weight within this edge
    node_idx_t currEdgeStart      = edgeNodeStarts[adjIdxToEdgeIdx[adjListIdx]];
    node_idx_t prevEdgeWeight     = currEdgeStart > 0 ? weightList[currEdgeStart - 1] : 0;
    node_idx_t currGlobNodeWeight = weightList[adjListIdx];
    node_idx_t prevGlobNodeWeight = adjListIdx > 0 ? weightList[adjListIdx - 1] : 0;
    node_idx_t localNodeWeight    = currGlobNodeWeight - prevEdgeWeight;

    // Make sure that node weight > previous node weight, implying that this node was matched to this hyperedge, and thus has weight = 1
    if (currGlobNodeWeight > prevGlobNodeWeight && localNodeWeight <= LIMIT) {
      // If that's the case, then atomic min the supernode associated with your hyperedge, it should be the min of all associated nodes
      // Also mark the node as successfully matched
      atomicMin(edgeSupernodeMap+adjIdxToEdgeIdx[adjListIdx], edgeNodeLists[adjListIdx]);
      (nodes[edgeNodeLists[adjListIdx]])->matched = 1;
    }
  }

  __sync_threads();

  // Now that we have a hyperedge associated with a supernode, and a hyperedge associated with a list of matched nodes,
  // those list of nodes should be associated with the supernode, with the weight of the supernode,
  // equal to the number of nodes a supernode is made of.
  for (uint64_t adjListIdx = tx; adjListIdx < edgeNodeStarts[numEdges]; adjListIdx += thrInKer) {
    node_idx_t nodeIdx = edgeNodeLists[adjListIdx];
    node_t *node       = nodes[nodeIdx];
    if (node->matched) {
      node_idx_t supernode      = edgeSupernodesMap[adjIdxToEdgeIdx[adjList]];
      nodeSupernodeMap[nodeIdx] = supernode;
      // Right now, all node weights are 1
      // FIXME: should probably be based on something like number of children
      atomicAdd(supernodeWeights+supernode, 1);
    }
  }

  __sync_threads();

  // TODO: Add singleton merging
  // If node is a singleton, and has a available neighbor, merge into it.
  /*
  for (uint64_t adjListIdx = tx; adjListIdx < edgeNodeStarts[numEdges]; adjListIdx += thrInKer) {
    node_idx_t currEdgeEnd        = edgeNodeStarts[adjIdxToEdgeIdx[adjListIdx]+1] - 1;
    node_idx_t currEdgeMaxWeight  = weightList[currEdgeEnd];
    node_idx_t currGlobNodeWeight = weightList[adjListIdx];
    node_idx_t prevGlobNodeWeight = adjListIdx > 0 ? weightList[adjListIdx - 1] : 0;

    // Singleton if the node has a weight, and is >= all other weights in the edge (i.e. no other matched edges)
    // we abuse the fact that for us, inclusive scan is monotonically increasing, so only have to look at the last entry
    // the node must also be greater than the weight directly preceding it, (i.e. that this node had match weight 1)
    // if the local node weight is 1 and the global weight is equal to the last weight in the edge (i.e. no other matched edges)
    if (currGlobNodeWeight > prevGlobNodeWeight && currGlobNodeWeight == currEdgeMaxWeight) {
      // Do a search through each node, finding the edge associated with that node
      // We are allowed to merge with that supernode, if the edge was not already full,
      // TODO: Main issue here is that to check legality, we need to do an atomic exchange, PER NODE, which is horrible
    }
  }
  */

  return;
}
