#!/usr/bin/env python3

import sys
import os
import re

# Timing regex patterns (milliseconds)
PATTERNS = {
    # GPU / main pipeline
    "gains": re.compile(r"gains computation took ([\d.]+) milliseconds"),
    "lvec": re.compile(r"lvec pushing took ([\d.]+) milliseconds"),
    "sorting": re.compile(r"sorting took ([\d.]+) milliseconds"),
    "swap": re.compile(r"partition swapping took ([\d.]+) milliseconds"),
    "gpu": re.compile(r"gpu took ([\d.]+) milliseconds"),

    # CPU pipeline (new)
    "gains_cpu": re.compile(r"gains_cpu computation took ([\d.]+) milliseconds"),
    "lvec_cpu": re.compile(r"lvec_cpu computation took ([\d.]+) milliseconds"),
    "sort_cpu": re.compile(r"sort_cpu computation took ([\d.]+) milliseconds"),
    "swap_cpu": re.compile(r"partition_swap_cpu computation took ([\d.]+) milliseconds"),

    # Total CPU time
    "cpu": re.compile(r"cpu took ([\d.]+) milliseconds"),
}

# Hypergraph filename pattern
HGR_PATTERN = re.compile(r"file name\s*=\s*(\S+\.hgr)")

def parse_hgr_file(hgr_path):
    """Read first line of .hgr file and return (#hyperedges, #nodes)."""
    try:
        with open(hgr_path, "r") as f:
            first_line = f.readline().strip()
            parts = first_line.split()
            if len(parts) >= 2:
                return parts[0], parts[1]
    except Exception:
        pass
    return "NA", "NA"

def parse_log_file(log_path):
    """Parse timings and referenced .hgr info from a logfile."""
    values = {k: "NA" for k in PATTERNS}
    num_edges = "NA"
    num_nodes = "NA"

    log_dir = os.path.dirname(log_path)

    with open(log_path, "r", errors="ignore") as f:
        for line in f:
            # Parse timings
            for key, pattern in PATTERNS.items():
                m = pattern.search(line)
                if m:
                    values[key] = m.group(1)

            # Parse .hgr filename
            m = HGR_PATTERN.search(line)
            if m:
                hgr_path = m.group(1)
                # if not os.path.isabs(hgr_path):
                #     hgr_path = os.path.join(log_dir, hgr_path)
                num_edges, num_nodes = parse_hgr_file(hgr_path)

    return num_edges, num_nodes, values

def main():
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <log_directory>")
        sys.exit(1)

    log_dir = sys.argv[1]
    if not os.path.isdir(log_dir):
        print(f"Error: {log_dir} is not a directory")
        sys.exit(1)

    output_path = "parsed_times.txt"

    with open(output_path, "w") as out:
        # Header
        out.write(
            "filename num_hyperedges num_nodes "
            "gains_ms lvec_ms sorting_ms partition_swap_ms gpu_ms "
            "gains_cpu_ms lvec_cpu_ms sort_cpu_ms partition_swap_cpu_ms "
            "cpu_ms\n"
        )

        for fname in sorted(os.listdir(log_dir)):
            log_path = os.path.join(log_dir, fname)
            if not os.path.isfile(log_path):
                continue

            num_edges, num_nodes, v = parse_log_file(log_path)

            out.write(
                f"{fname} {num_edges} {num_nodes} "
                f"{v['gains']} {v['lvec']} {v['sorting']} {v['swap']} {v['gpu']} "
                f"{v['gains_cpu']} {v['lvec_cpu']} {v['sort_cpu']} {v['swap_cpu']} "
                f"{v['cpu']}\n"
            )

    print(f"Wrote parsed results to {output_path}")

if __name__ == "__main__":
    main()
