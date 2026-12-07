# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for ZJlabAgent. See repository history for changes.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Descriptions and edge order for the bundled optimization knowledge graph."""

BOTTLENECKS = {
    "latency": """To optimize compute-bound kernels, we employ techniques to reduce kernel execution latency, including:
            - Persistent programming style to minimize kernel launch overhead
            - Software pipelining to improve instruction-level parallelism and reduce execution time
        """,
    "memory": """To optimize memory-bound kernels, we employ techniques to improve performance, including:
            - PID swizzling to enhance L2 cache locality
            - Leveraging new architecture features, such as Tensor Memory Accelerator (TMA) to overlap memory transfers
            with compute operations
        """,
    "utilization": """To optimize kernels that are not fully utilizing hardware resources, we employ techniques
        to increase resource utilization and occupancy rates, including:
            - Leveraging Tensor Memory Accelerator (TMA) to overlap memory transfers with compute operations
            - Enabling warp specializations to improve instruction-level parallelism and reduce register pressure
            - Autotuning to identify and apply optimal kernel configurations that maximize resource usage
        """,
}

SAMPLES = (
    "matmul", "matmul_sw", "matmul_tma_host", "matadd",
    "matadd_perst", "matadd_tma_host", "matadd_tma_device",
)

BOTTLENECK_EDGES = {
    "latency": ("persistence",),
    "memory": ("host_tma", "device_tma", "swizzle", "persistence"),
    "utilization": ("persistence",),
}

TECHNIQUE_EDGES = {
    "host_tma": ("matmul", "matmul_tma_host", "matadd", "matadd_tma_host"),
    "device_tma": ("matadd", "matadd_tma_device"),
    "swizzle": ("matmul", "matmul_sw"),
    "persistence": ("matadd", "matadd_perst"),
}
