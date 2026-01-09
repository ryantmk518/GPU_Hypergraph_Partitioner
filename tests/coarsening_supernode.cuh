#pragma once
#include <catch2/catch_test_macros.hpp>
#include "common/fmt.hpp"
#include "common/utils.hpp"

#include "assert.h"
#include "stdint.h"
#include "stdio.h"
#include "stdlib.h"
#include "string.h"

#include "graph/graph.hpp"
#include "coarsening/coarsening.cuh"
#include "coarsening/graph_alloc.cuh"
#include "coarsening/supernode_list.cuh"
#include "coarsening/graph_construct.cuh"
#include "coarsening/matching.cuh"

#include <thrust/scan.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <chrono>
#include <cuda.h>
