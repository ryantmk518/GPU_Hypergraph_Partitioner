cmake_minimum_required(VERSION 3.8 FATAL_ERROR)

project(partitioner LANGUAGES CXX CUDA)

find_package(CUDA REQUIRED)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_COLOR_MAKEFILE ON)
set(VERBOSE_BUILD ON)
set(CMAKE_CXX_STANDARD 17)
set(DEFAULT_BUILD_TYPE "Release")

set_property(GLOBAL PROPERTY USE_FOLDERS ON)

Include(FetchContent)

FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG        v3.8.1 # or a later release
)

FetchContent_MakeAvailable(Catch2)

list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
include(CTest)
include(Catch)

function(setup binary)
  # Request that binary be built with -std=c++11
  # As this is a public compile feature anything that links to the binary
  # will also build with -std=c++11
  target_compile_features(${binary} PUBLIC cxx_std_11)

  # We need to explicitly state that we need all CUDA files in the particle
  # library to be built with -dc as the member functions could be called by
  # other libraries and executables
  set_target_properties( ${binary} PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON CUDA_ARCHITECTURES "86" )

  target_include_directories(${binary} PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tests ${PROJECT_SOURCE_DIR}/experiments ${CUDA_INCLUDE_DIRS})
  target_link_libraries(${binary} PRIVATE ${CUDA_LIBRARIES} Catch2::Catch2WithMain)

  if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    target_compile_options(${binary} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-g -G -O0>)
  endif()
endfunction()

# Partitioner Executable
add_executable(partitioner src/partitioner.cu src/coarsening/matching.cu src/graph/graph.cpp src/graph/gpu_graph.cu src/coarsening/graph_alloc.cu src/coarsening/supernode_list.cu src/coarsening/graph_construct.cu src/coarsening/coarsening.cu src/fm/fm.cpp src/fm/fm.cu src/fm/fm_utils.cpp src/initpart/initpart.cu src/coarsening_cpu/coarsener.cpp)
setup(partitioner)

# Coarsener
add_executable(coarsening_matching_exp experiments/coarsening_matching/coarsening_matching_exp.cu experiments/coarsening_matching/coarsening_matching_kernels.cu src/graph/graph.cpp)
add_executable(coarsening_supernode_exp experiments/coarsening_supernode/coarsening_supernode_exp.cu experiments/coarsening_supernode/coarsening_supernode_kernels.cu experiments/coarsening_matching/coarsening_matching_kernels.cu src/graph/graph.cpp)
add_executable(coarsening_graph_exp experiments/coarsening_graph/coarsening_graph_exp.cu experiments/coarsening_graph/coarsening_graph_kernels.cu experiments/coarsening_supernode/coarsening_supernode_kernels.cu experiments/coarsening_matching/coarsening_matching_kernels.cu src/graph/graph.cpp)
setup(coarsening_matching_exp)
setup(coarsening_supernode_exp)
setup(coarsening_graph_exp)
