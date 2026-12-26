#!/usr/bin/env python3
"""Exact 15-puzzle solver: bucket A* guided by additive pattern databases.

Four disjoint 5-5-5 tile partitions are read two ways each (as-is and
transposed), giving eight admissible bounds; the search bound is the
Manhattan distance plus the best partition's table excess.  The first
partition's tables are blank-aware (a blank-free delta table plus a
nibble-packed blank correction); the other three are blank-free delta
tables.  Tables ship deflated (lzma) and base85-encoded in table.txt.
"""
import base64
import heapq
import lzma
import os
import sys

PARTS = (
    ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)),
    ((1, 2, 3, 4, 8), (5, 6, 7, 11, 12), (9, 10, 13, 14, 15)),
    ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)),
    ((1, 2, 3, 6, 7), (4, 8, 11, 12, 15), (5, 9, 10, 13, 14)),
)
STREAM_LENGTHS = (92056, 93948, 108436, 38132, 37968, 42228, 28792,
                  33724, 35096, 31452, 35024, 33660, 40912, 33388, 36864)
TRANSPOSE = tuple((i % 4) * 4 + i // 4 for i in range(16))


def load_tables():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "table.txt"), "rb") as fh:
        blob = base64.b85decode(b"".join(fh.read().split()))
    tables = []
    at = 0
    for length in STREAM_LENGTHS:
        tables.append(lzma.decompress(blob[at:at + length]))
        at += length
    corr = tables[0:3]
    delta = (tables[3:6], tables[6:9], tables[9:12], tables[12:15])
    return corr, delta


CORR, DELTA = load_tables()

# Per tile: where its group index lives in each of the eight readings.
# Readings 0-1 are the blank-aware partition (identity, transposed);
# readings 2-7 are the blank-free partitions (identity, transposed).
INFO_CLUSTER = [None] * 16
INFO_REST = [None] * 16
for _tile in range(1, 16):
    _cluster = []
    _rest = []
    for _part in range(4):
        for _sym in range(2):
            _reading = _part * 2 + _sym
            _want = _tile if _sym == 0 else TRANSPOSE[_tile - 1] + 1
            for _group in range(3):
                if _want in PARTS[_part][_group]:
                    _slot = PARTS[_part][_group].index(_want)
                    _entry = (_reading * 3 + _group, 4 * (4 - _slot),
                              DELTA[_part][_group])
                    if _part == 0:
                        _cluster.extend(_entry + (CORR[_group],))
                    else:
                        _rest.extend(_entry)
    INFO_CLUSTER[_tile] = tuple(_cluster)
    INFO_REST[_tile] = tuple(_rest)

NEIGHBOURS = []
for _blank in range(16):
    _row, _col = _blank // 4, _blank % 4
    _moves = []
    for _q in (_blank - 4 if _row > 0 else -1,
               _blank + 4 if _row < 3 else -1,
               _blank - 1 if _col > 0 else -1,
               _blank + 1 if _col < 3 else -1):
        if _q >= 0:
            _moves.append((_q, _blank - _q,
                           TRANSPOSE[_blank] - TRANSPOSE[_q],
                           TRANSPOSE[_q], 4 * _q, (_q & 1) << 2))
    NEIGHBOURS.append(tuple(_moves))
NEIGHBOURS = tuple(NEIGHBOURS)

MDIST = tuple(
    tuple(abs(p // 4 - (t - 1) // 4) + abs(p % 4 - (t - 1) % 4)
          for p in range(16)) if t else (0,) * 16
    for t in range(16))


def solve(board):
    """Return the fewest single-tile slides that solve one board."""
    pos = [0] * 16
    for i, tile in enumerate(board):
        pos[tile] = i
    gi = [0] * 24
    bh = [0] * 8
    for part in range(4):
        for sym in range(2):
            reading = part * 2 + sym
            for group in range(3):
                idx = 0
                for tile in PARTS[part][group]:
                    x = tile if sym == 0 else TRANSPOSE[tile - 1] + 1
                    idx = (idx << 4) | (pos[x] if sym == 0
                                        else TRANSPOSE[pos[x]])
                gi[reading * 3 + group] = idx
                value = DELTA[part][group][idx]
                if part == 0:
                    blank = pos[0] if sym == 0 else TRANSPOSE[pos[0]]
                    full = (idx << 4) | blank
                    value += (CORR[group][full >> 1]
                              >> ((blank & 1) << 2)) & 15
                bh[reading] += value
    md = 0
    for tile in range(1, 16):
        md += MDIST[tile][pos[tile]]
    bound0 = md + max(bh)
    bint = 0
    for i, tile in enumerate(board):
        bint |= tile << (4 * i)
    entry = (0, bint, tuple(gi), bh[0], bh[1], bh[2], bh[3], bh[4],
             bh[5], bh[6], bh[7], md, pos[0], -1)
    # Bucket key packs (f, -g): lowest f first, deepest board first
    # inside one f, which reaches a goal board with far fewer openings
    # than a plain FIFO bucket of the same f.
    buckets = {(bound0 << 7) | 127: [entry]}
    keys = [(bound0 << 7) | 127]
    best = {bint: 0}
    push = heapq.heappush
    pop = heapq.heappop
    info_cluster = INFO_CLUSTER
    info_rest = INFO_REST
    neighbours = NEIGHBOURS
    transpose = TRANSPOSE
    mdist = MDIST
    while keys:
        key = pop(keys)
        bucket = buckets[key]
        f = key >> 7
        while bucket:
            (g, b, gi, bh0, bh1, bh2, bh3, bh4, bh5, bh6, bh7, mdc,
             pb, prev) = bucket.pop()
            if best.get(b) != g:
                continue
            if f == g:
                return g
            g1 = g + 1
            trpb = transpose[pb]
            pbpar = (pb & 1) << 2
            trpbpar = (trpb & 1) << 2
            shpb = 4 * pb
            for q, d0, d1, trq, shq, qpar in neighbours[pb]:
                if q == prev:
                    continue
                tile = (b >> shq) & 15
                (i0, sh0, dt0, ct0, i1, sh1, dt1, ct1) = info_cluster[tile]
                old = gi[i0]
                n0 = old + (d0 << sh0)
                nbh0 = (bh0 - dt0[old]
                        - ((ct0[(((old << 4) | pb) >> 1)] >> pbpar) & 15)
                        + dt0[n0]
                        + ((ct0[(((n0 << 4) | q) >> 1)] >> qpar) & 15))
                old = gi[i1]
                n1 = old + (d1 << sh1)
                nbh1 = (bh1 - dt1[old]
                        - ((ct1[(((old << 4) | trpb) >> 1)] >> trpbpar) & 15)
                        + dt1[n1]
                        + ((ct1[(((n1 << 4) | trq) >> 1)]
                            >> ((trq & 1) << 2)) & 15))
                (i2, sh2, t2, i3, sh3, t3, i4, sh4, t4,
                 i5, sh5, t5, i6, sh6, t6, i7, sh7, t7) = info_rest[tile]
                old = gi[i2]
                n2 = old + (d0 << sh2)
                nbh2 = bh2 - t2[old] + t2[n2]
                old = gi[i3]
                n3 = old + (d1 << sh3)
                nbh3 = bh3 - t3[old] + t3[n3]
                old = gi[i4]
                n4 = old + (d0 << sh4)
                nbh4 = bh4 - t4[old] + t4[n4]
                old = gi[i5]
                n5 = old + (d1 << sh5)
                nbh5 = bh5 - t5[old] + t5[n5]
                old = gi[i6]
                n6 = old + (d0 << sh6)
                nbh6 = bh6 - t6[old] + t6[n6]
                old = gi[i7]
                n7 = old + (d1 << sh7)
                nbh7 = bh7 - t7[old] + t7[n7]
                nmd = mdc + mdist[tile][pb] - mdist[tile][q]
                excess = nbh0
                if nbh1 > excess:
                    excess = nbh1
                if nbh2 > excess:
                    excess = nbh2
                if nbh3 > excess:
                    excess = nbh3
                if nbh4 > excess:
                    excess = nbh4
                if nbh5 > excess:
                    excess = nbh5
                if nbh6 > excess:
                    excess = nbh6
                if nbh7 > excess:
                    excess = nbh7
                nb = b + (tile << shpb) - (tile << shq)
                old_g = best.get(nb)
                if old_g is not None and old_g <= g1:
                    continue
                best[nb] = g1
                ngi = list(gi)
                ngi[i0] = n0
                ngi[i1] = n1
                ngi[i2] = n2
                ngi[i3] = n3
                ngi[i4] = n4
                ngi[i5] = n5
                ngi[i6] = n6
                ngi[i7] = n7
                entry = (g1, nb, tuple(ngi), nbh0, nbh1, nbh2, nbh3,
                         nbh4, nbh5, nbh6, nbh7, nmd, q, pb)
                key = ((g1 + nmd + excess) << 7) | (127 - g1)
                lst = buckets.get(key)
                if lst is None:
                    buckets[key] = [entry]
                    push(keys, key)
                elif not lst:
                    lst.append(entry)
                    push(keys, key)
                else:
                    lst.append(entry)
    return -1


def answers(text):
    numbers = [int(word) for word in text.split()]
    lines = []
    for at in range(0, len(numbers) - 15, 16):
        lines.append(str(solve(numbers[at:at + 16])))
    return "\n".join(lines) + ("\n" if lines else "")


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isdir(input_dir):
        names = sorted(name for name in os.listdir(input_dir)
                       if name.endswith(".in"))
        if names:
            os.makedirs(output_dir, exist_ok=True)
            for name in names:
                with open(os.path.join(input_dir, name)) as fh:
                    result = answers(fh.read())
                out_name = name[:-3] + ".out"
                with open(os.path.join(output_dir, out_name), "w") as fh:
                    fh.write(result)
            return
    sys.stdout.write(answers(sys.stdin.read()))


if __name__ == "__main__":
    main()
