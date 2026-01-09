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

void runNodeParallel(const Graph& inputGraph);
void runAdjParallel(const Graph& inputGraph);
void runAdjParallelNonDeterm(const Graph& inputGraph);

void printNodeMatchedEdge(const GpuGraph& g);
