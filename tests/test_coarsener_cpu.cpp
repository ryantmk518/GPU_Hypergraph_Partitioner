#include "graph/graph.hpp"
#include "coarsening_cpu/coarsener.hpp"

int main (int argc, char *argv[]) {
  if (argc != 2) {
    std::cout << "Not Enough Arguments, usage: ./test_coarsener [benchmark graph]" << std::endl;
    return 1;
  }

  const std::string graphName(argv[1]);
  Graph inputGraph(graphName);

  std::vector<Graph> outputGraphs = std::move(coarsenGraph(&inputGraph, 400));

  if (!outputGraphs.empty())
    std::cout << outputGraphs.back() << std::endl;

  return 0;
}

