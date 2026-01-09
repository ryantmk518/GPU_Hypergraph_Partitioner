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
#include "coarsening/graph_utils.cuh"
#include "coarsening/node_parallel/node_matching.cuh"

#include <chrono>
#include <cuda.h>
