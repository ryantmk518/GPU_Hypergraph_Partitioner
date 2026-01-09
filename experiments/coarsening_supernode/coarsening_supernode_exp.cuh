#pragma once
#include "graph/graph.hpp"

#include <catch2/catch_test_macros.hpp>
#include "common/fmt.hpp"
#include "common/utils.hpp"

#include "assert.h"
#include "stdint.h"
#include "stdio.h"
#include "stdlib.h"
#include "string.h"

#include <iostream>

#include <thrust/sort.h>
#include <thrust/execution_policy.h>

__global__ void calcSupernodeWeights(const Graph g);
__global__ void mergeSingletons(const Graph g);
