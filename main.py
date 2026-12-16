"""Fastest multi-source shortest paths for up to 32 weighted road maps.

Strategy, tuned for least CPU time:
- Parse every integer in one C-level scan: the input bytes have their
  spaces and newlines translated to commas and are read as a JSON array
  by the stdlib _json scanner, which is about twice as fast as
  map(int, data.split()) on these inputs.  A plain split/parse fallback
  covers any interpreter without that module.
- Build parallel adjacency lists (targets and weights side by side) in
  a single zip loop over stride slices of the flat integer list.
- Run one multi-source Dijkstra per map from all hubs at once.  When
  the largest road length is tiny, a Dial bucket ring (buckets indexed
  by distance modulo max_weight + 1) beats the heap; otherwise a
  binary heap of packed integers (distance << 13 | node, valid because
  N <= 5000 < 8192) avoids tuple comparisons.
- Count and sum reachable distances with C-level list.count and sum,
  using a sentinel far above any real distance (sums stay below 2^53,
  distances below 2^43, so 2^62 can never collide).
"""

import os
from heapq import heappush, heappop

INF = 1 << 62
_TRANSLATE = bytes.maketrans(b" \n", b",,")


def _parse(data):
    try:
        from _json import make_scanner
    except ImportError:
        return list(map(int, data.split()))

    class _Ctx:
        pass

    ctx = _Ctx()
    ctx.object_hook = None
    ctx.object_pairs_hook = None
    ctx.parse_int = int
    ctx.parse_float = float
    ctx.parse_constant = lambda _x: 0
    ctx.strict = True
    ctx.memo = {}
    scan = make_scanner(ctx)
    text = (b"[" + data.translate(_TRANSLATE).rstrip(b",") + b"]").decode()
    return scan(text, 0)[0]


def _dial(adjv, adjw, dist, hubs, mx, n):
    size = mx + 1
    buckets = [[] for _ in range(size)]
    for h in hubs:
        dist[h] = 0
        buckets[0].append(h)
    cur = 0
    idx = 0
    left = len(hubs)
    settled = 0
    while left:
        bucket = buckets[idx]
        while bucket:
            u = bucket.pop()
            left -= 1
            if dist[u] != cur:
                continue
            settled += 1
            for v, w in zip(adjv[u], adjw[u]):
                nd = cur + w
                if nd < dist[v]:
                    dist[v] = nd
                    j = idx + w
                    if j >= size:
                        j -= size
                    buckets[j].append(v)
                    left += 1
        if settled >= n:
            break
        cur += 1
        idx += 1
        if idx == size:
            idx = 0


def _heap(adjv, adjw, dist, hubs, n):
    heap = []
    for h in hubs:
        dist[h] = 0
        heappush(heap, h)
    settled = 0
    while heap:
        x = heappop(heap)
        d = x >> 13
        u = x & 8191
        if d != dist[u]:
            continue
        settled += 1
        if settled >= n:
            break
        for v, w in zip(adjv[u], adjw[u]):
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heappush(heap, (nd << 13) | v)


def solve(data):
    a = _parse(data)
    i = 1
    lines = []
    for _ in range(a[0]):
        n = a[i]
        m = a[i + 1]
        s = a[i + 2]
        i += 3
        hubs = a[i:i + s]
        i += s
        seg = a[i:i + 3 * m]
        i += 3 * m
        adjv = [[] for _ in range(n)]
        adjw = [[] for _ in range(n)]
        for u, v, w in zip(seg[0::3], seg[1::3], seg[2::3]):
            adjv[u].append(v)
            adjw[u].append(w)
        dist = [INF] * n
        mx = max(seg[2::3], default=0)
        # Dial's ring scans one bucket per unit of distance, so it only
        # wins when the largest road is tiny (zero/small-length maps and
        # street grids), or on small dense maps where the scan stays
        # short; everywhere else the packed heap is faster and safer.
        if mx <= 16 or (mx <= 128 and n <= 400):
            _dial(adjv, adjw, dist, hubs, mx, n)
        else:
            _heap(adjv, adjw, dist, hubs, n)
        unreached = dist.count(INF)
        lines.append(f"{n - unreached} {sum(dist) - INF * unreached}")
    return "\n".join(lines) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as f:
        f.write(solve(data))


if __name__ == "__main__":
    main()
