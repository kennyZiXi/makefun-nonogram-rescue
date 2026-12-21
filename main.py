#!/usr/bin/env python3
"""Exact Nonogram solver.

Every row/column clue is read as a small automaton: its states walk
the clue's black runs with a white gap between runs and white margins
at both ends.  Each cell keeps, for its row and for its column, a
bitmask of the automaton states it could still be in.  Masks are
narrowed line by line until cells are forced; when propagation
stalls, guess one cell (black first) and recurse.  All state lives
in flat lists of ints, so the hot loop is just integer bit ops.
"""
import os
import sys

HUGE = 1000.0


def line_masks(clue):
    """White / allowed / black / accepting masks for one clue."""
    last = 0
    white = 1
    for run in clue:
        last += run + 1
        white |= 1 << last
    allowed = (1 << (last + 1)) - 1
    black = allowed ^ white
    ends = (3 << (last - 1)) if last else 1
    return white, allowed, black, ends


def solve_grid(row_clues, col_clues, given):
    R = len(row_clues)
    C = len(col_clues)
    W = C + 2
    H = R + 2
    off = R * W
    size = off + C * H
    st = [0] * size
    wm = [0] * size
    bm = [0] * size
    mate = [0] * size
    owner = [0] * size
    unk = bytearray(size)
    spans = []
    for r, row in enumerate(given):
        p = r * W + 1
        q = off + r + 1
        for ch in row:
            mate[p] = q
            mate[q] = p
            if ch == "?":
                unk[p] = 1
                unk[q] = 1
            p += 1
            q += H
    lines = given + [list(t) for t in zip(*given)]
    clues = row_clues + col_clues
    todo = []
    for i, clue in enumerate(clues):
        line = lines[i]
        a = i * W + 1 if i < R else off + (i - R) * H + 1
        b = a + len(line)
        spans.append(range(a, b))
        white, allowed, black, ends = line_masks(clue)
        wm[a:b] = [white] * len(line)
        bm[a:b] = [black] * len(line)
        owner[a:b] = [i] * len(line)
        s = 1
        st[a - 1] = 1
        for j, ch in enumerate(line, a):
            legal = allowed if ch == "?" else black if ch == "#" else white
            s = ((s << 1) | (s & white)) & legal
            st[j] = s
        s &= ends
        if not s:
            return None
        for j in range(b - 1, a - 1, -1):
            s &= st[j]
            st[j] = s
            if unk[j]:
                if not s & black:
                    todo.append((mate[j], 0))
                elif not s & white:
                    todo.append((mate[j], 1))
            s = (s >> 1) | (s & white)

    def visit(v, unres, todo, ranks, dirty):
        Wm = wm
        Bm = bm
        Mt = mate
        Ow = owner
        Sp = spans
        push = todo.append
        for i, color in todo:
            black = Bm[i]
            white = Wm[i]
            old = v[i]
            fixed = old & (black if color else white)
            if not fixed:
                return None
            unres[i] = 0
            unres[Mt[i]] = 0
            if fixed == old:
                continue
            v[i] = fixed
            dirty.add(Ow[i])
            j = i + 1
            s = fixed
            while True:
                old = v[j]
                s = old & ((s << 1) | (s & white))
                if s == old:
                    break
                v[j] = s
                if unres[j]:
                    if not s & black:
                        push((Mt[j], 0))
                    elif not s & white:
                        push((Mt[j], 1))
                j += 1
            j = i - 1
            s = fixed
            while True:
                old = v[j]
                s = old & ((s >> 1) | (s & white))
                if s == old:
                    break
                v[j] = s
                if unres[j]:
                    if not s & black:
                        push((Mt[j], 0))
                    elif not s & white:
                        push((Mt[j], 1))
                j -= 1
        for k in dirty:
            forks = 0
            count = 0
            for j in Sp[k]:
                if unres[j]:
                    count += 1
                    vj = v[j]
                    forks += (v[j - 1] & Wm[j] & vj & (vj >> 1)).bit_count()
            ranks[k] = (forks / (count * count), k) if count else (HUGE, k)
        score, k = min(ranks)
        if score == HUGE:
            return ["".join("#" if v[j] & Bm[j] else "." for j in Sp[r])
                    for r in range(R)]
        best_score = HUGE + 1.0
        best = -1
        for j in Sp[k]:
            if unres[j]:
                c = ranks[Ow[Mt[j]]][0]
                if c < best_score:
                    best_score = c
                    best = j
        other = Mt[best]
        got = visit(v.copy(), unres.copy(), [(best, 1), (other, 1)],
                    ranks.copy(), set())
        if got is not None:
            return got
        return visit(v, unres, [(best, 0), (other, 0)], ranks, set())

    return visit(st, unk, todo, [None] * (R + C), set(range(R + C)))


def runs_of(line):
    return tuple(len(p) for p in line.split(".") if p)


def solve(data):
    lines = data.splitlines()
    R, C = map(int, lines[0].split())
    clues = [tuple(map(int, ln.split())) if ln.strip() != "0" else ()
             for ln in lines[1:R + C + 1]]
    given = lines[R + C + 1:R + C + 1 + R]
    grid = solve_grid(clues[:R], clues[R:], given)
    if grid is None:
        raise ValueError("no solution")
    rows = grid + ["".join(col) for col in zip(*grid)]
    if any(runs_of(ln) != clue for ln, clue in zip(rows, clues)):
        raise ValueError("solution failed verification")
    if any(ch != "?" and ch != got
           for row, g in zip(grid, given) for got, ch in zip(row, g)):
        raise ValueError("solution failed verification")
    return "\n".join(grid) + "\n"


def main():
    sys.setrecursionlimit(10000)
    src = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    dst = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    if os.path.isdir(src):
        names = sorted(f for f in os.listdir(src) if f.endswith(".in"))
    if not names:
        sys.stdout.write(solve(sys.stdin.read()))
        return
    os.makedirs(dst, exist_ok=True)
    for name in names:
        with open(os.path.join(src, name), encoding="ascii") as f:
            text = solve(f.read())
        with open(os.path.join(dst, name[:-3] + ".out"), "w",
                  encoding="ascii") as f:
            f.write(text)


if __name__ == "__main__":
    main()
