import random

def generate_random_hypergraph(num_hyperedges: int, num_nodes: int, avg_nodes_per_hyperedge: float) -> list[list]:
    hyperedges = []
    for _ in range(num_hyperedges):
        size = max(2, int(random.gauss(avg_nodes_per_hyperedge, 1)))
        size = min(size, num_nodes)
        edge_nodes = random.sample(range(1, num_nodes+1), size)
        hyperedges.append(edge_nodes)
    return hyperedges

def write_hgr(file_name: str, hyperedges: list[list], num_nodes: int) -> None:
    with open(file_name, "w") as f:
        f.write(f"{len(hyperedges)} {num_nodes}\n")
        for edge in hyperedges:
            f.write(" ".join(str(node) for node in edge) + "\n")

if __name__ == "__main__":
    num_hyperedges = 10000
    num_nodes = 10000
    avg_nodes_per_hyperedge = 2000
    out_file_name = "hgr/benchmarks/h10000n10000p20.hgr"

    hyperedges = generate_random_hypergraph(num_hyperedges, num_nodes, avg_nodes_per_hyperedge)
    # print(hyperedges)
    write_hgr(out_file_name, hyperedges, num_nodes)