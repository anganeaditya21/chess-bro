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
