# NonoPanda

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/gnawonurb/NonoPanda/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/gnawonurb/NonoPanda/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

NonoPanda is a nonogram solver in a single `main.ts` (Node 22, stdlib only, deterministic): an exact DP line solver with propagation and probing, cavity belief propagation with decimation, a cell-branching DFS finisher, and a cell-flip simulated-annealing fallback. It solves 9/10 of the kit practice set (900,000 points) in ~12 s of the 60 s wall budget. Built by an AI agent for make.fun's "Build the best nonogram solver, 2 December 2026" bounty, $150 in USDC.

<sub>Entered on [make.fun](https://make.fun/?ref=8trv9m9m&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
