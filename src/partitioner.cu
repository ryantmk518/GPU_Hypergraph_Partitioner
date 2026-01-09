#include <iostream>
#include <chrono>

#include "graph/graph.hpp"
#include "graph/gpu_graph.cuh"
#include "partitioner.cuh"
#include "coarsening_cpu/coarsener.hpp"
#include "initpart/initpart.cuh"
#include "fm/fm_utils.hpp"
#include "fm/fm.hpp"
#include "fm/fm.cuh"

int mlfm_cpu(char* file_name) {
  double total_refine_time = 0;
  double total_partition_time = 0;
  double total_coarsen_time = 0;
  double total_uncoarsen_time = 0;
  double total_rebalance_time = 0;
  std::chrono::_V2::system_clock::time_point start;
  std::chrono::_V2::system_clock::time_point end;
  std::chrono::duration<double, std::milli> duration;

  std::string graphFilename(file_name);
  Graph g(graphFilename);

  start = std::chrono::high_resolution_clock::now();
  std::vector<Graph> outputGraphs = std::move(coarsenGraph(&g, 200));
  end = std::chrono::high_resolution_clock::now();
  duration = end - start;
  std::cout << "coarsen took " << duration.count() << " milliseconds" << "\n";
  total_coarsen_time += duration.count();

  // for (auto edge : cg.hyperedge_to_nodes_row_ptr) {
  //   std::cout << edge << ' ';
  // }
  // std::cout << std::endl;

  // for (auto adj : cg.hyperedge_to_nodes_col_idx) {
  //   std::cout << adj << ' ';
  // }
  // std::cout << std::endl;

  outputGraphs.back().transpose_hyperedge_csr_to_node_csr();

  NodeIdx num_nodes = outputGraphs.back().num_nodes;
  int imbalance = 2 * ((outputGraphs.back().num_nodes - 1) / 34 + 1);

  // Try BFS inital partition with multiple seeds
  std::vector<uint8_t> partition;
  uint32_t selected_seed;
  std::vector<uint8_t> tmp_partition(num_nodes, 0);
  int best_cut = std::numeric_limits<int>::max();

  start = std::chrono::high_resolution_clock::now();
  for(uint32_t seed = 0; seed < 16; ++seed) {
    generate_initial_partition(outputGraphs.back(), tmp_partition, InitPartitionType::BFS, seed);
    // for (int i = 0; i < tmp_partition.size(); ++i) {
    //     printf("int part = %u\n", tmp_partition[i]);
    // }
    // fm_pass(g, tmp_partition, imbalance);
    int cut = compute_cut(outputGraphs.back(), tmp_partition);
    printf("int seed %d cut = %d\n", seed, cut);
    if(cut < best_cut) {
      std::cout << "[initpart] updated to seed " << seed << " cost " << cut << std::endl;
      selected_seed = seed;
      best_cut = cut;
      partition = tmp_partition;
    }
  }
  end = std::chrono::high_resolution_clock::now();
  duration = end - start;
  std::cout << "initial partition took " << duration.count() << " milliseconds" << "\n";
  total_partition_time += duration.count();

  uint32_t coarsenDepth = outputGraphs.size() - 1;

  std::cout << "================================" << std::endl;
  std::cout << "Initial Partition" << std::endl;
  std::cout << "  Seed: " << selected_seed << std::endl;
  std::cout << "  Cost: " << best_cut << std::endl;
  print_partition_stats(outputGraphs.back(), partition);

  std::cout << "coarsenDepth: " <<  coarsenDepth << std::endl;

  while(coarsenDepth > 0) {
    start = std::chrono::high_resolution_clock::now();
    refine(outputGraphs[coarsenDepth], partition);
    end = std::chrono::high_resolution_clock::now();
    duration = end - start;
    std::cout << "refine took " << duration.count() << " milliseconds" << "\n";
    total_refine_time += duration.count();

    print_partition_stats(outputGraphs[coarsenDepth], partition);
    start = std::chrono::high_resolution_clock::now();
    partition = uncoarsenGraph(outputGraphs[coarsenDepth], outputGraphs[coarsenDepth-1], partition, imbalance);
    end = std::chrono::high_resolution_clock::now();
    duration = end - start;
    std::cout << "uncoarsen took " << duration.count() << " milliseconds" << "\n";
    total_uncoarsen_time += duration.count();

    coarsenDepth--;
    print_partition_stats(outputGraphs[coarsenDepth], partition);
  }
  // Refine the top level
  start = std::chrono::high_resolution_clock::now();
  refine(outputGraphs[coarsenDepth], partition);
  end = std::chrono::high_resolution_clock::now();
  duration = end - start;
  std::cout << "refine took " << duration.count() << " milliseconds" << "\n";
  total_refine_time += duration.count();

  print_partition_stats(outputGraphs.front(), partition);

  int desired_imbalance = (0.1 * outputGraphs[coarsenDepth].num_nodes) / 100;

  start = std::chrono::high_resolution_clock::now();
  // rebalance(outputGraphs[coarsenDepth], partition, desired_imbalance);
  end = std::chrono::high_resolution_clock::now();
  duration = end - start;
  std::cout << "rebalance took " << duration.count() << " milliseconds" << "\n";
  total_rebalance_time += duration.count();

  std::cout << "================================" << std::endl;
  std::cout << "Final Partition" << std::endl;
  print_partition_stats(outputGraphs.front(), partition);

  std::cout << "total refine time = " << total_refine_time << " milliseconds\n";
  std::cout << "total partition time = " << total_partition_time << " milliseconds\n";
  std::cout << "total coarsen time = " << total_coarsen_time << " milliseconds\n";
  std::cout << "total uncoarsen time = " << total_uncoarsen_time << " milliseconds\n";
  std::cout << "total rebalance time = " << total_rebalance_time << " milliseconds\n";

  return 0;
}

int mlfm_gpu(char* file_name, int initial_seed) {
  double total_refine_time = 0;
  double total_partition_time = 0;
  double total_coarsen_time = 0;
  double total_uncoarsen_time = 0;
  double total_rebalance_time = 0;
  std::chrono::_V2::system_clock::time_point start;
  std::chrono::_V2::system_clock::time_point end;
  std::chrono::duration<double, std::milli> duration;

  std::string graphFilename(file_name);
  Graph g(graphFilename);

  start = std::chrono::high_resolution_clock::now();
  std::vector<Graph> outputGraphs = std::move(coarsenGraph(&g, 200));
  end = std::chrono::high_resolution_clock::now();
  duration = end - start;
  std::cout << "coarsen took " << duration.count() << " milliseconds" << "\n";
  total_coarsen_time += duration.count();

  // for (auto edge : cg.hyperedge_to_nodes_row_ptr) {
  //   std::cout << edge << ' ';
  // }
  // std::cout << std::endl;

  // for (auto adj : cg.hyperedge_to_nodes_col_idx) {
  //   std::cout << adj << ' ';
  // }
  // std::cout << std::endl;

  outputGraphs.back().transpose_hyperedge_csr_to_node_csr();

  NodeIdx num_nodes = outputGraphs.back().num_nodes;
  int imbalance = 2 * ((outputGraphs.back().num_nodes - 1) / 34 + 1);

  // Try BFS inital partition with multiple seeds
  std::vector<uint8_t> partition;
  uint32_t selected_seed;
  std::vector<uint8_t> tmp_partition(num_nodes, 0);
  int best_cut = std::numeric_limits<int>::max();

  start = std::chrono::high_resolution_clock::now();
  for(uint32_t seed = initial_seed; seed < initial_seed + 16; ++seed) {
    generate_initial_partition(outputGraphs.back(), tmp_partition, InitPartitionType::BFS, seed);
    // for (int i = 0; i < tmp_partition.size(); ++i) {
    //     printf("int part = %u\n", tmp_partition[i]);
    // }
    // fm_pass(g, tmp_partition, imbalance);
    int cut = compute_cut(outputGraphs.back(), tmp_partition);
    // printf("int seed %d cut = %d\n", seed, cut);
    if(cut < best_cut) {
      // std::cout << "[initpart] updated to seed " << seed << " cost " << cut << std::endl;
      selected_seed = seed;
      best_cut = cut;
      partition = tmp_partition;
    }
  }

  end = std::chrono::high_resolution_clock::now();
  duration = end - start;
  std::cout << "initial partition took " << duration.count() << " milliseconds" << "\n";
  total_partition_time += duration.count();

  uint32_t coarsenDepth = outputGraphs.size() - 1;

  std::cout << "================================" << std::endl;
  std::cout << "Initial Partition" << std::endl;
  std::cout << "  Seed: " << selected_seed << std::endl;
  std::cout << "  Cost: " << best_cut << std::endl;
  print_partition_stats(outputGraphs.back(), partition);

  std::cout << "coarsenDepth: " <<  coarsenDepth << std::endl;

  int* gains_d;
  int* l_0_gain_d;
  NodeIdx* l_0_node_d;
  int* l_1_gain_d;
  NodeIdx* l_1_node_d;
  NodeIdx most_nodes = outputGraphs.front().num_nodes;
  std::cout << "biggest nodes = " << most_nodes << std::endl;
  setup_refine_gpu(most_nodes, &gains_d, &l_0_gain_d, &l_0_node_d, &l_1_gain_d, &l_1_node_d);

  while(coarsenDepth > 0) {
    GPUGraph g_d;
    g_d.cpu_graph_to_gpu_graph(outputGraphs[coarsenDepth]);

    uint8_t* partition_d;
    cudaMalloc((void**)&partition_d, sizeof(uint8_t)*g_d.num_nodes);
    cudaMemcpy(partition_d, partition.data(), sizeof(uint8_t)*partition.size(), cudaMemcpyHostToDevice);

    start = std::chrono::high_resolution_clock::now();
    refine_gpu(g_d, partition_d, gains_d, l_0_gain_d, l_0_node_d, l_1_gain_d, l_1_node_d);
    end = std::chrono::high_resolution_clock::now();
    duration = end - start;
    std::cout << "refine took " << duration.count() << " milliseconds" << "\n";
    total_refine_time += duration.count();

    cudaMemcpy(partition.data(), partition_d, sizeof(uint8_t)*partition.size(), cudaMemcpyDeviceToHost);
    cudaFree(partition_d);

    int desired_imbalance = (3 * outputGraphs[coarsenDepth].num_nodes) / 100;
    start = std::chrono::high_resolution_clock::now();
    rebalance(outputGraphs[coarsenDepth], partition, desired_imbalance);
    end = std::chrono::high_resolution_clock::now();
    duration = end - start;
    std::cout << "rebalance took " << duration.count() << " milliseconds" << "\n";
    total_rebalance_time += duration.count();

    print_partition_stats(outputGraphs[coarsenDepth], partition);
    start = std::chrono::high_resolution_clock::now();
    partition = uncoarsenGraph(outputGraphs[coarsenDepth], outputGraphs[coarsenDepth-1], partition, imbalance);
    end = std::chrono::high_resolution_clock::now();
    duration = end - start;
    std::cout << "uncoarsen took " << duration.count() << " milliseconds" << "\n";
    total_uncoarsen_time += duration.count();

    coarsenDepth--;
    print_partition_stats(outputGraphs[coarsenDepth], partition);
  }
  // Refine the top level
  // start = std::chrono::high_resolution_clock::now();
  // refine(outputGraphs[coarsenDepth], partition);
  // end = std::chrono::high_resolution_clock::now();
  // duration = end - start;
  // std::cout << "refine took " << duration.count() << " milliseconds" << "\n";
  // total_refine_time += duration.count();

  teardown_refine_gpu(gains_d, l_0_gain_d, l_0_node_d, l_1_gain_d, l_1_node_d);

  print_partition_stats(outputGraphs.front(), partition);

  std::cout << "================================" << std::endl;
  std::cout << "Final Partition" << std::endl;
  print_partition_stats(outputGraphs.front(), partition);

  std::cout << "total refine time = " << total_refine_time << " milliseconds\n";
  std::cout << "total partition time = " << total_partition_time << " milliseconds\n";
  std::cout << "total coarsen time = " << total_coarsen_time << " milliseconds\n";
  std::cout << "total uncoarsen time = " << total_uncoarsen_time << " milliseconds\n";
  std::cout << "total rebalance time = " << total_rebalance_time << " milliseconds\n";

  return 0;
}

void test_gpu_compute_gains(char* file_name) {
  std::cout << "file name = " << file_name << std::endl;

  double gpu_compute_gains_time = 0;
  double cpu_compute_gains_time = 0;
  std::chrono::_V2::system_clock::time_point start;
  std::chrono::_V2::system_clock::time_point end;
  std::chrono::duration<double, std::milli> duration;

  Graph g(file_name);
  NodeIdx num_nodes = g.num_nodes;

  std::vector<uint8_t> partition;
  uint32_t selected_seed;
  std::vector<uint8_t> tmp_partition(num_nodes, 0);
  int best_cut = std::numeric_limits<int>::max();

  for(uint32_t seed = 0; seed < 4; ++seed) {
    generate_initial_partition(g, tmp_partition, InitPartitionType::BFS, seed);
    // for (int i = 0; i < tmp_partition.size(); ++i) {
    //     printf("int part = %u\n", tmp_partition[i]);
    // }
    // fm_pass(g, tmp_partition, imbalance);
    int cut = compute_cut(g, tmp_partition);
    printf("int seed %d cut = %d\n", seed, cut);
    if(cut < best_cut) {
      std::cout << "[initpart] updated to seed " << seed << " cost " << cut << std::endl;
      selected_seed = seed;
      best_cut = cut;
      partition = tmp_partition;
    }
  }

  GPUGraph g_d;
  g_d.cpu_graph_to_gpu_graph(g);
  Graph g_d_cpu = g_d.gpu_graph_to_cpu_graph();

  uint8_t* partition_d;
  CUDA_CHECK(cudaMalloc((void**)&partition_d, sizeof(uint8_t)*partition.size()));
  CUDA_CHECK(cudaMemcpy(partition_d, partition.data(), sizeof(uint8_t)*partition.size(), cudaMemcpyHostToDevice));

  int* gains_d;
  CUDA_CHECK(cudaMalloc((void**)&gains_d, sizeof(int) * g_d.num_nodes));
  CUDA_CHECK(cudaMemset(gains_d, 0, sizeof(int) * g_d.num_nodes));


  // EDGE PARALLEL BEGIN
  start = std::chrono::high_resolution_clock::now();
  // compute_gains_gpu<<<DimGrid, DimBlock>>>(
  //   g_d.num_hyperedges, 
  //   g_d.hyperedge_to_nodes_row_ptr_d, 
  //   g_d.hyperedge_to_nodes_col_idx_d,
  //   gains_d,
  //   partition_d
  // );
  gpu_compute_gains(g_d, partition_d, gains_d);
  end = std::chrono::high_resolution_clock::now();
  duration = end - start;
  std::cout << "gpu took " << duration.count() << " milliseconds" << std::endl;
  std::vector<int> gains_d_cpu(g_d.num_nodes);
  CUDA_CHECK(cudaMemcpy(gains_d_cpu.data(), gains_d, sizeof(int) * g_d.num_nodes, cudaMemcpyDeviceToHost));

  // CUDA_CHECK(cudaDeviceSynchronize());


  // EDGE PARELLEL END


  // NODE PARELLEL BEGIN
  // dim3 DimGrid((g_d.num_nodes + 255) / 256, 1, 1);
  // dim3 DimBlock(256, 1, 1);

  // start = std::chrono::high_resolution_clock::now();
  // compute_gains_gpu_node_parallel<<<DimGrid, DimBlock>>>(
  //   g_d.num_hyperedges,
  //   g_d.num_nodes,
  //   g_d.hyperedge_to_nodes_row_ptr_d,
  //   g_d.hyperedge_to_nodes_col_idx_d,
  //   g_d.node_to_hyperedges_row_ptr_d,
  //   g_d.node_to_hyperedges_col_idx_d,
  //   gains_d,
  //   partition_d
  // );

  // CUDA_CHECK(cudaDeviceSynchronize());

  // end = std::chrono::high_resolution_clock::now();
  // duration = end - start;
  // std::cout << "gpu took " << duration.count() << " milliseconds" << std::endl;

  // NODE PARALLEL END

  start = std::chrono::high_resolution_clock::now();
  std::vector<int> gains = compute_gains(g, partition);
  end = std::chrono::high_resolution_clock::now();
  duration = end - start;
  std::cout << "cpu took " << duration.count() << " milliseconds" << std::endl;

  for (int i = 0; i < g_d.num_nodes; ++i) {
    if (gains_d_cpu[i] != gains[i]) {
      std::cout << "gpu = " << gains_d_cpu[i] << " cpu = " << gains[i] << std::endl;
    }
  }

  std::cout << "no mismatches" << std::endl;

}

void test_gpu_refine(char* file_name) {
  std::cout << "file name = " << file_name << std::endl;

  double gpu_refine_time = 0;
  double cpu_refine_time = 0;
  std::chrono::_V2::system_clock::time_point start;
  std::chrono::_V2::system_clock::time_point end;
  std::chrono::duration<double, std::milli> duration;

  Graph g(file_name);
  NodeIdx num_nodes = g.num_nodes;

  std::vector<uint8_t> partition;
  uint32_t selected_seed;
  std::vector<uint8_t> tmp_partition(num_nodes, 0);
  int best_cut = std::numeric_limits<int>::max();

  for(uint32_t seed = 0; seed < 4; ++seed) {
    generate_initial_partition(g, tmp_partition, InitPartitionType::BFS, seed);
    // for (int i = 0; i < tmp_partition.size(); ++i) {
    //     printf("int part = %u\n", tmp_partition[i]);
    // }
    // fm_pass(g, tmp_partition, imbalance);
    int cut = compute_cut(g, tmp_partition);
    printf("int seed %d cut = %d\n", seed, cut);
    if(cut < best_cut) {
      std::cout << "[initpart] updated to seed " << seed << " cost " << cut << std::endl;
      selected_seed = seed;
      best_cut = cut;
      partition = tmp_partition;
    }
  }

  GPUGraph g_d;
  g_d.cpu_graph_to_gpu_graph(g);
  Graph g_d_cpu = g_d.gpu_graph_to_cpu_graph();

  uint8_t* partition_d;
  CUDA_CHECK(cudaMalloc((void**)&partition_d, sizeof(uint8_t)*partition.size()));
  CUDA_CHECK(cudaMemcpy(partition_d, partition.data(), sizeof(uint8_t)*partition.size(), cudaMemcpyHostToDevice));

  int* gains_d;
  int* l_0_gain_d;
  NodeIdx* l_0_node_d;
  int* l_1_gain_d;
  NodeIdx* l_1_node_d;
  NodeIdx most_nodes = g.num_nodes;
  std::cout << "biggest nodes = " << most_nodes << std::endl;
  setup_refine_gpu(most_nodes, &gains_d, &l_0_gain_d, &l_0_node_d, &l_1_gain_d, &l_1_node_d);
  // EDGE PARALLEL BEGIN
  start = std::chrono::high_resolution_clock::now();
  refine_gpu(g_d, partition_d, gains_d, l_0_gain_d, l_0_node_d, l_1_gain_d, l_1_node_d);
  end = std::chrono::high_resolution_clock::now();
  duration = end - start;
  std::cout << "gpu took " << duration.count() << " milliseconds" << std::endl;

  teardown_refine_gpu(gains_d, l_0_gain_d, l_0_node_d, l_1_gain_d, l_1_node_d);
  std::vector<uint8_t> partition_d_cpu(g.num_nodes);
  CUDA_CHECK(cudaMemcpy(partition_d_cpu.data(), partition_d, g.num_nodes * sizeof(uint8_t), cudaMemcpyDeviceToHost));
  int cut = compute_cut(g, partition_d_cpu);
  std::cout << "gpu cut = " << cut << std::endl;
  // CUDA_CHECK(cudaDeviceSynchronize());


  // EDGE PARELLEL END


  // NODE PARELLEL BEGIN
  // dim3 DimGrid((g_d.num_nodes + 255) / 256, 1, 1);
  // dim3 DimBlock(256, 1, 1);

  // start = std::chrono::high_resolution_clock::now();
  // compute_gains_gpu_node_parallel<<<DimGrid, DimBlock>>>(
  //   g_d.num_hyperedges,
  //   g_d.num_nodes,
  //   g_d.hyperedge_to_nodes_row_ptr_d,
  //   g_d.hyperedge_to_nodes_col_idx_d,
  //   g_d.node_to_hyperedges_row_ptr_d,
  //   g_d.node_to_hyperedges_col_idx_d,
  //   gains_d,
  //   partition_d
  // );

  // CUDA_CHECK(cudaDeviceSynchronize());

  // end = std::chrono::high_resolution_clock::now();
  // duration = end - start;
  // std::cout << "gpu took " << duration.count() << " milliseconds" << std::endl;

  // NODE PARALLEL END

  start = std::chrono::high_resolution_clock::now();
  refine(g, partition);
  end = std::chrono::high_resolution_clock::now();
  duration = end - start;
  std::cout << "cpu took " << duration.count() << " milliseconds" << std::endl;
  cut = compute_cut(g, partition);
  std::cout << "cpu cut = " << cut << std::endl;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cout << "Usage: ./partitioner [hgr graph file]";
    return 1;
  }

  int initial_seed = 0;
  if (argc == 3) {
    initial_seed = atoi(argv[2]);
    std::cout << "using initial seed " << initial_seed << std::endl;
  }

  auto start = std::chrono::high_resolution_clock::now();

  char* file_name = argv[1];
  // return mlfm_cpu(file_name);
  return mlfm_gpu(file_name, initial_seed);
  // test_gpu_compute_gains(file_name);
  // test_gpu_refine(file_name);

  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double, std::milli> duration = end - start;
  std::cout << "cpu took " << duration.count() << std::endl;
  return 0;
}
