"""Multi-source Dijkstra over up to 32 weighted directed road networks.

Reads the single /input/<id>.in file (MAKEFUN_INPUT_DIR overrides the
directory for local grading) and writes one "reachable sum" line per map
to /output/<id>.out (MAKEFUN_OUTPUT_DIR likewise).

Speed notes: every integer is parsed in one C-level pass, each road is
packed into a single int (destination in the high bits, weight in the
low 20 bits, since weights are at most 10^6 < 2^20), and heap entries
are packed the same way (distance shifted left 13, node in the low
bits, since there are at most 5000 < 8192 nodes).  All hubs of a map
enter the heap at distance 0, so one Dijkstra pass per map yields each
node's distance from its nearest hub.
"""

import os
from _heapq import heappop, heappush


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    # Sorted so the choice is deterministic if a stray extra .in file
    # ever appears alongside the real input during local grading.
    name = next(
        (entry for entry in sorted(os.listdir(in_dir)) if entry.endswith(".in")),
        None,
    )
    if name is None:
        return
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    if not nums:
        # An empty input has no map count to read; nothing to emit.
        return

    lines = []
    i = 1
    for _ in range(nums[0]):
        n, m, s = nums[i], nums[i + 1], nums[i + 2]
        i += 3
        adj = [[] for _ in range(n)]
        # Hubs sit between the header and the roads; remember where they
        # are, then build adjacency first so the heap starts full.
        hub_at = i
        i += s
        end = i + 3 * m
        while i < end:
            u = nums[i]
            v = nums[i + 1]
            if u != v:  # a road back to its start can never shorten it
                adj[u].append((v << 20) | nums[i + 2])
            i += 3

        inf = 1 << 62
        dist = [inf] * n
        heap = []
        for j in range(hub_at, hub_at + s):
            h = nums[j]
            if dist[h]:
                dist[h] = 0
                heappush(heap, h)  # distance 0 packed with the node

        reachable = 0
        total = 0
        pop = heappop
        push = heappush
        while heap:
            key = pop(heap)
            d = key >> 13
            u = key & 8191
            if d != dist[u]:
                continue  # stale entry, superseded by a shorter path
            reachable += 1
            total += d
            if reachable == n:
                break
            for packed in adj[u]:
                v = packed >> 20
                nd = d + (packed & 1048575)
                if nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd << 13) | v)
        lines.append(f"{reachable} {total}")

    out_name = name[:-3] + ".out"
    # Local grading may point at a directory that does not exist yet;
    # creating it is harmless when /output is already mounted.
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
        if lines:
            fh.write("\n")


if __name__ == "__main__":
    main()
