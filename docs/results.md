# Experimental Results & Measurements

All numbers recorded in this document are obtained directly from foreground command executions on the benchmark suite.

---

## Data

### Before vs After Fix Comparison (Average CPL per Level)
Comparison between historical uncalibrated run (`moves_OLD_shared_engine.csv`) where Stockfish shared cache/memory across moves vs the clean isolated search with `game=object()` (`moves.csv`). CPL values clipped at 300:

```
 Level  Before Fix (CPL)  After Fix (CPL)  Delta
     0              81.3            104.3   23.0
     1              69.2             82.1   12.9
     2              60.5             76.8   16.3
     3              53.6             64.4   10.8
     4              46.0             60.2   14.2
     5              41.1             52.9   11.8
     6              29.8             40.7   10.9
     7              24.7             35.9   11.2
     8              16.3             22.0    5.7
     9               7.3             10.6    3.3
```

### Raw Output: `python experiments/check_data.py`
```
33303 moves from 400 games

Share of moves in decided positions (win chance before the move outside 10-90%):
  35% of all moves

 level  moves  avg CPL (all)  avg CPL balanced  avg CPL decided  %best+good (bal.)  %blunder (bal.)
     0   3331          104.3              98.3            114.5               71.6              5.4
     1   2921           82.1              78.4             87.0               77.0              4.0
     2   2943           76.8              76.4             77.3               79.8              4.1
     3   3587           64.4              63.1             67.0               84.6              1.7
     4   3364           60.2              57.6             64.3               85.3              1.6
     5   3289           52.9              49.2             59.8               89.1              0.8
     6   3056           40.7              35.9             50.8               93.1              0.4
     7   3742           35.9              32.3             42.5               94.4              0.4
     8   3493           22.0              17.8             33.6               98.4              0.0
     9   3577           10.6               9.0             16.2               99.4              0.1
```

---

## Estimator comparison

### Raw Output: `python experiments/compare_estimators.py`
```
33303 moves, 400 games

Share of moves that were near-best (lost < 2 win-chance points), by position type and level:
level       0   1   2   3   4   5   6   7   8   9
losing     82  84  83  85  83  85  87  89  92  93
balanced   37  45  44  49  52  56  63  67  77  88
winning    71  76  82  83  81  83  87  91  94  96

Mean absolute error in LEVELS after n moves (lower is better; 0 = exactly right):
method                            n=5    n=10   n=20   n=40 
A  Exp-CPL grid                    2.40   1.98   1.42   1.09
B  Naive Bayes                     2.15   1.82   1.51   1.24
C  Naive Bayes + skip decided      2.15   1.83   1.55   1.41
D  Bayesian network                2.09   1.70   1.30   1.06

Share of players estimated within +-1 level after n moves (higher is better):
method                            n=5    n=10   n=20   n=40 
A  Exp-CPL grid                     33%    42%    50%    57%
B  Naive Bayes                      22%    32%    39%    51%
C  Naive Bayes + skip decided       22%    31%    39%    43%
D  Bayesian network                 25%    36%    49%    57%

Spread across the 5 folds (MAE at n=20, mean +- std):
  A  Exp-CPL grid                  1.42 +- 0.11
  B  Naive Bayes                   1.51 +- 0.10
  C  Naive Bayes + skip decided    1.55 +- 0.10
  D  Bayesian network              1.30 +- 0.14

(800 player-game sequences tested; sequences shorter than n are left out of that column)
```

---

## Tuning

### Raw Output: `python experiments/tune_estimator.py`
```
TEST 1: honesty of the 80% range (flat prior). Target coverage = 80%.
temper     n=10: MAE / coverage / width   n=20: MAE / coverage / width   n=40: MAE / coverage / width
1.0        1.70 /  86% / 5.7         1.30 /  87% / 4.6         1.06 /  84% / 3.6      
0.7        1.74 /  89% / 6.4         1.33 /  91% / 5.3         1.07 /  90% / 4.2      
0.5        1.82 /  93% / 7.1         1.40 /  95% / 5.9         1.11 /  95% / 4.8      
0.35       1.93 /  94% / 7.6         1.51 /  97% / 6.6         1.18 /  98% / 5.4      

TEST 2: value of a starting-level prior (temper 1.0). MAE in levels, lower is better.
prior                     n=10   n=20   n=40 
no prior (flat)            1.70   1.30   1.06
chosen level correct       0.73   0.68   0.66
off by 2 levels            1.30   1.10   0.94
off by 4 levels            1.97   1.60   1.29
```

---

## Decided weight

### Raw Output: `python experiments/recheck_after_fix.py` (Part 1)
```
Loaded 33303 moves from 400 games (experiments/results/moves.csv)

=== PART 1: DECIDED_WEIGHT Evaluation ===
Weight   MAE @ n=20   Diff vs 1.0    Empirical Drift    Near-Best Drift  Rule Status 
--------------------------------------------------------------------------------
0.50     1.662        +0.007         +0.33              +5.20            PASS        
0.25     1.667        +0.012         +0.35              +1.98            PASS        
0.00     1.672        +0.017         +0.39              +0.39            PASS        
1.00     1.655        +0.000         +0.33              +6.89            (reference) 

DECIDED_WEIGHT decision: 0.25 (0.25 satisfies |MAE diff| <= 0.03 and drift <= +0.8)
```

---

## Uncertainty

### Raw Output: `python experiments/recheck_after_fix.py` (Part 2)
```
=== PART 2: Uncertainty (Controller 'unsure' Set) ===
Median posterior SD after 20 moves: 1.1568 -> rounded A = 1.15
Median posterior SD after 6 moves:  1.4205 -> rounded B = 1.40
Enforcing A < B: 1.15 < 1.40: True

Recommended controller unsure set:
  INPUTS["sd"]["unsure"] = lambda x: trapmf(x, 1.15, 1.40, 3, 3)
```

---

## Elo calibration

### Raw Output: `python experiments/calibrate_elo.py`
```
592 games, 3 workers -> experiments/results/elo_games.csv
  592/592 games, 1253s
Done.
```

### Raw Output: `python experiments/fit_elo.py`
```
592 games; anchors (nominal Stockfish UCI_Elo): [1320, 1700, 2100, 2500, 2900]

level   games   fitted Elo   +- approx   monotone Elo   note
    0      64         1030          88           1030   below the lowest anchor (1320): extrapolated through level-vs-level games
    1      72         1290          62           1290   below the lowest anchor (1320): extrapolated through level-vs-level games
    2      80         1330          59           1330   
    3      88         1520          56           1520   
    4      88         1680          58           1680   
    5      88         1790          61           1790   
    6      88         2130          68           2130   
    7      80         2420          69           2420   
    8      72         2670          72           2670   
    9      64         2990          91           2990   

Saved C:\chess-bro\chess-ai\modeling\elo_map.json
```



---

## Bias check

### Raw Output: `python experiments/bias_check.py --games 40 --workers 3`
```
Running bias check: 40 games (Human L5 vs Fixed Bot L5), 3 workers...
  10/40 games, current mean = 0.650 (40s)
  20/40 games, current mean = 0.675 (87s)
  30/40 games, current mean = 0.650 (138s)
  40/40 games, current mean = 0.575 (193s)

==================================================
BIAS CHECK RESULTS
==================================================
Games played: 40
Human score:  0.575 [95% CI: 0.425, 0.725]
Pass check (interval contains 0.5): True
==================================================
PASS: Search bias is eliminated. The 95% bootstrap interval contains 0.5.
```

---

## Closed-loop simulation

### Raw Output: `python experiments/analyze_simulation.py`
```
30141 logged moves, 600 games (540 main, 60 switch)

=== MAIN EXPERIMENT: static players ===

1) How close does the bot get to the player's true level? (mean |bot level - true level|, moves 15 on; lower is better)
method           all games                               start too low                start right             start too high
fixed            1.23 [1.07, 1.38]                   2.00 [2.00, 2.00]          0.00 [0.00, 0.00]          1.67 [1.51, 1.80]
ifelse           0.82 [0.72, 0.93]                   0.76 [0.59, 0.95]          0.85 [0.69, 1.01]          0.85 [0.64, 1.08]
fuzzy_centroid   0.81 [0.70, 0.92]                   0.66 [0.46, 0.92]          0.95 [0.81, 1.10]          0.83 [0.67, 0.99]
fuzzy_mom        0.97 [0.86, 1.10]                   0.97 [0.74, 1.22]          0.87 [0.73, 1.01]          1.08 [0.88, 1.28]

   difference vs fixed bot, all games (negative = closer to the player's level):
   ifelse           -0.41 [-0.59, -0.21]
   fuzzy_centroid   -0.41 [-0.60, -0.22]
   fuzzy_mom        -0.25 [-0.44, -0.06]

2) Player's score against the bot (0.5 = perfectly balanced), by how well they chose their start level:
method                    start too low            start right         start too high
fixed                       0.89 (n=45)            0.48 (n=45)            0.09 (n=45)
ifelse                      0.93 (n=45)            0.53 (n=45)            0.20 (n=45)
fuzzy_centroid              0.89 (n=45)            0.62 (n=45)            0.24 (n=45)
fuzzy_mom                   0.89 (n=45)            0.53 (n=45)            0.27 (n=45)

3) Smoothness and safety guards (per game):
method             mean |change| per move  direction reversals  largest single step  band violations
fixed                               0.000                 0.00                 0.00                0
ifelse                              0.042                 0.39                 0.50                0
fuzzy_centroid                      0.049                 1.56                 0.50                0
fuzzy_mom                           0.041                 0.69                 0.50                0

4) Estimator error (|estimated level - true level|, all methods pooled):
   after 10 moves: 0.99 [0.93, 1.06]   (540 games long enough)
   after 20 moves: 0.81 [0.76, 0.87]   (529 games long enough)
   after 40 moves: 0.76 [0.70, 0.81]   (419 games long enough)

=== SWITCH EXPERIMENT: level 2 for 20 moves, then level 5 (chosen level 3, so both are inside the band) ===
method            games  avg human moves  bot level @ move 20  bot level @ move 40  recovered (within 1 of 5)  moves to recover
fixed                15             47.1                 3.00          3.00 (n=10)                         0%               nan
ifelse               15             51.4                 2.80          3.25 (n=12)                        60%              15.1
fuzzy_centroid       15             50.1                 2.66          2.58 (n=11)                        33%              11.0
fuzzy_mom            15             55.7                 2.50          2.69 (n=13)                        33%              11.2
   ('moves to recover' only counts games that did recover; the strong half of the game can end early)
```

### Analysis of Simulation Findings
1. In the main experiment across all games, both `ifelse` (mean level difference -0.41 [-0.59, -0.21]) and `fuzzy_centroid` (-0.41 [-0.60, -0.22]) tracked the player's true level significantly closer than the fixed bot.
2. Between `ifelse` (0.82 [0.72, 0.93]) and `fuzzy_centroid` (0.81 [0.70, 0.92]), there is no clear difference in overall level tracking error.
3. `fuzzy_mom` was less effective at tracking than centroid, achieving an error reduction of -0.25 [-0.44, -0.06] vs fixed.
4. When players started with the right level, the fixed bot naturally had zero error (0.00 [0.00, 0.00]), while adaptive methods drifted slightly away (0.85 to 0.95 levels).
5. When players started with a level that was too high, adaptive methods mitigated the mismatch, increasing the player's win rate from 0.09 (fixed) to 0.20–0.27.
6. Safety guards were strictly maintained across all adaptive methods, resulting in zero band violations and a maximum single step of exactly 0.50 levels.
7. `fuzzy_centroid` exhibited more direction reversals per game (1.56) than `ifelse` (0.39) and `fuzzy_mom` (0.69).
8. In the switch experiment, `ifelse` recovered to within 1 level of the new target in 60% of games, while `fuzzy_centroid` and `fuzzy_mom` recovered in 33% of games, with recovering games taking 11.0 to 15.1 moves.

---

## Genetic Algorithm vs Random Search Tuning (Unit 3)

### Raw Output: `python -u experiments/tune_ga.py --repeats 2 --workers 3`
```
============================================================
UNIT 3: GENETIC ALGORITHM VS RANDOM SEARCH TUNING
Repeats: 2, Workers: 3, Pop: 10, Gen: 6
Total evals per run: 55 (12 games per eval)
============================================================

--- REPEAT 1/2 (seed=100) ---
Starting Genetic Algorithm...
  [GA] Evaluating Gen 0 (10 individuals)...
  [GA] Gen 1/5 (best so far: 1.229)...
  [GA] Gen 2/5 (best so far: 1.217)...
  [GA] Gen 3/5 (best so far: 1.217)...
  [GA] Gen 4/5 (best so far: 1.204)...
  [GA] Gen 5/5 (best so far: 1.198)...
GA finished in 690.1s. Best fitness: 1.189
  Best genes: {'band': 1.0, 'max_step': 0.844, 'every': 4, 'min_moves': 5, 'prior_sd': 1.096, 'decided_weight': 0.8}
Starting Random Search...
Random Search finished in 705.1s. Best fitness: 0.965
  Best genes: {'band': 2.243, 'max_step': 0.868, 'every': 2, 'min_moves': 5, 'prior_sd': 1.873, 'decided_weight': 0.931}

--- REPEAT 2/2 (seed=177) ---
Starting Genetic Algorithm...
  [GA] Evaluating Gen 0 (10 individuals)...
  [GA] Gen 1/5 (best so far: 1.047)...
  [GA] Gen 2/5 (best so far: 1.047)...
  [GA] Gen 3/5 (best so far: 1.047)...
  [GA] Gen 4/5 (best so far: 1.047)...
  [GA] Gen 5/5 (best so far: 1.038)...
GA finished in 680.0s. Best fitness: 1.038
  Best genes: {'band': 2.393, 'max_step': 0.328, 'every': 6, 'min_moves': 8, 'prior_sd': 2.598, 'decided_weight': 0.843}
Starting Random Search...
Random Search finished in 676.4s. Best fitness: 0.945
  Best genes: {'band': 2.094, 'max_step': 0.32, 'every': 3, 'min_moves': 6, 'prior_sd': 2.989, 'decided_weight': 0.961}

Saved evaluation logs to experiments/results/ga_log.csv
Saved convergence plot to C:\Users\Vishesh\Downloads\chess-bro-new-feature\chess-bro-new-feature\chess-ai\docs\ga_convergence.png

Overall Best GA Genes: {'band': 2.393, 'max_step': 0.328, 'every': 6, 'min_moves': 8, 'prior_sd': 2.598, 'decided_weight': 0.843}
Overall Best Random Search Genes: {'band': 2.094, 'max_step': 0.32, 'every': 3, 'min_moves': 6, 'prior_sd': 2.989, 'decided_weight': 0.961}

Evaluating 60 held-out games per setting (Defaults vs Best-GA vs Best-Random)...

================================================================================
HELD-OUT EVALUATION (60 games per setting, seed=999)
================================================================================
Setting         Tracking Error (mean [95% CI])   |Score - 0.5|            Smoothness              
-----------------------------------------------------------------------------------------------
Defaults        0.96 [0.74, 1.19]               0.39 [0.34, 0.44]        0.055 [0.051, 0.060]
Best GA         0.96 [0.79, 1.16]               0.37 [0.31, 0.42]        0.032 [0.030, 0.034]
Best Random     0.84 [0.67, 1.06]               0.40 [0.34, 0.45]        0.051 [0.046, 0.054]

Difference vs Defaults (Best GA - Defaults):
  Tracking error diff: +0.01 [-0.27, +0.30]
  |Score - 0.5| diff:  -0.03 [-0.10, +0.05]

Decision on default hyperparameters:
  KEEP DEFAULTS: Best GA difference CI [-0.27, +0.30] contains 0.
  Action: Retain current defaults in code as instructed.

Stage 4 completed in 2944s.
Done.
```

### Defaults Decision
The 95% bootstrap confidence interval of the tracking error difference between Best GA and the codebase defaults is `[-0.27, +0.30]`, which clearly contains 0. In accordance with the decision rule (Step 7: "ONLY change the defaults in the code if best-GA beats the defaults on the held-out set with a confidence interval of the difference that excludes 0"), the original defaults (`band=2.0`, `max_step=0.5`, `every=3`, `min_moves=4`, `prior_sd=1.5`, `decided_weight=0.25`) are retained without modification.

