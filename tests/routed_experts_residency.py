#!/usr/bin/env python3
"""Report SRAM/DRAM residency of the internal tensors of dumped part graphs.

Usage: routed_experts_residency.py <post-graph-json>

Run the device test with `DUMP_POST_GRAPHS=1 LOG_LEVEL_SRAM_SLICE=0` in a
scratch directory; Synapse writes its post-compilation graph there (one file
named after the device). Every non-persistent data tensor in that file is an
internal tensor; the compiler's `allocation` field is the residency evidence
(`P-RT-81`, `P-RT-03`).
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def main():
    if len(sys.argv) < 2:
        raise SystemExit("post-graph JSON required")
    for path in sorted(Path(p) for p in sys.argv[1:]):
        data = json.loads(path.read_text())
        for graph in data["graphs"]:
            producer = {tensor: node["guid"] for node in graph["nodes"]
                        for tensor in node["output_tensors"]}
            groups = defaultdict(lambda: [0, 0, 0])
            total = defaultdict(int)
            for tensor in graph["tensors"]:
                if tensor["persistent"] or tensor["is_const"] or tensor["is_shape"]:
                    continue
                if tensor["type"] != "DATA_TENSOR":
                    continue
                elements = 1
                for extent in tensor["max_shape"]:
                    elements *= int(extent)
                size = elements * int(tensor["dtype_bit_size"]) // 8
                key = (producer.get(tensor["name"], "?"), tuple(tensor["max_shape"]),
                       tensor["dtype"])
                group = groups[key]
                group[0] += 1
                group[1 if tensor["allocation"] == "SRAM" else 2] += size
                total[tensor["allocation"]] += size
            ops = sum(1 for node in graph["nodes"] if node["type"] != "LOGICAL")
            print(f"GRAPH {graph['name']} nodes={len(graph['nodes'])} data_nodes={ops}"
                  f" internal_sram={total['SRAM']} internal_dram={total['DRAM']}")
            for (guid, shape, dtype), (count, sram, dram) in sorted(
                    groups.items(), key=lambda item: -(item[1][1] + item[1][2])):
                allocation = "SRAM" if not dram else ("DRAM" if not sram else "MIXED")
                print(f"  {guid:32s} {'x'.join(str(v) for v in shape):22s} {dtype:8s}"
                      f" copies={count:3d} bytes={sram + dram:12d} {allocation}")


if __name__ == "__main__":
    main()
