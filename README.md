[![make.fun competition](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![make.fun rank](https://make.fun/badge/nonogram-solver-01-run-20261202/melatim80186/makefun-nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![make.fun reward](https://make.fun/badge/nonogram-solver-01-run-20261202/melatim80186/makefun-nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram Solver

A nonogram (paint-by-numbers) solver built for the [make.fun nonogram solver bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202). One program answers all ten puzzles of a set in a single run, inside the 60-second wall clock.

## How it works

Three layers, smallest puzzles first:

1. **Exact line solving.** Each row and column is solved by dynamic programming over its block placements: forward and backward tables over the clue blocks decide, for every cell, whether it can be filled and whether it can be empty in some valid placement. Cells forced in all placements are fixed, and propagation runs to a fixed point over all rows and columns. Placement lists are cached by clue and known pattern.
2. **Exact search.** When propagation stalls with only a small residue of unknown cells, depth-first search branches on whole line placements — the row or column with the fewest remaining placements is tried first, in a fixed deterministic order — with backtracking on contradiction. The node budget depends only on puzzle size, never on the clock.
3. **Min-conflicts local search.** When propagation leaves a large residue (the 40–70-side puzzles, where line solving alone fixes almost nothing), the solver switches to local search: each line's cost is its fewest flips to a valid placement, and whole-line moves set a violated line to its best placement whenever the total cost drops. Restarts come from the best grid found plus a random kick. A fixed-seed PRNG and a fixed sweep budget keep the run deterministic.

The program never reads the wall clock or any other source of variation, so two runs on the same set produce byte-identical output.

## Practice set score

| | Score (of 1,000,000) |
|---|---|
| This solver | **400,000** (4 of 10 puzzles solved) |
| House baseline (line-guess 1.0.0) | 200,000 (2 of 10) |

Solved: i001, i002, i003, i004. The 60–70-side puzzles are the open frontier: line solving leaves ~4,000 of ~4,400 cells unknown there, and the search must do the heavy lifting.

## How to run it

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

It reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row). Plain JavaScript, Node 22, no dependencies.

## Design notes

The puzzles in this contest are drawn grids, not pictures: at the planted density (about half the cells filled) a 65×69 puzzle's rows and columns each admit an astronomical number of placements, so line solving alone fixes only a handful of cells. That is why the solver pairs the exact line DP with search instead of relying on propagation: the DP is the propagator, and the search — line-placement branching for small residues, min-conflicts for large ones — does the work propagation cannot. The deterministic budget (node counts and sweep counts, never the clock) is what keeps the two graded executions byte-identical.

## License

MIT. See [LICENSE](LICENSE).
