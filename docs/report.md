# Adaptive Chess Sparring Partner: Online Skill Estimation and Fuzzy Difficulty Adjustment

## Abstract
Chess engines are traditionally optimized to play the strongest possible move, making them frustrating and demoralizing opponents for novice and intermediate human players. When artificial difficulty scaling is applied, engines often alternate between superhuman precision and absurd random blunders. This project presents an adaptive chess bot that dynamically estimates a player's skill level (0–9) online using Bayesian network inference and modulates its playing strength using a Mamdani fuzzy controller equipped with safety guards. Playing strength is governed by a human-like move selection model (Stockfish top-5 candidate moves with softmax selection over depth and temperature ladders), calibrated to an approximate Elo rating scale via Stockfish UCI_Elo anchors. A genetic algorithm optimizes controller and estimator hyperparameters against random search baselines. In simulation against 540 games of players with known level, adaptive control (the fuzzy controller or plain if/else rules) tracked the player's true level about 0.4 levels more closely than a fixed-strength bot (95% interval of the difference [-0.60, -0.22] for fuzzy centroid); the fuzzy controller did not outperform the if/else baseline, and a genetic algorithm did not outperform random search within the budget used.

---

## Problem Statement
Standard chess engines calculate at superhuman depths, making them unsuitable training partners for developing players. Existing handicap systems typically either cap search depth or introduce artificial random blunders. These approaches produce jarring gameplay that does not resemble human play: an engine might find an intricate grandmaster-level tactical sequence on one move and leave its queen hanging on the next. Furthermore, static difficulty settings require the player to accurately know and select their own skill level beforehand; mismatched levels lead to unchallenging blowouts or frustrating losses.

The objective of this project is to create an adaptive chess system that:
1. Objectively evaluates human move quality online without knowledge of player identity.
2. Infers player skill level using probabilistic Bayesian reasoning.
3. Continuously and smoothly adapts its own playing strength via fuzzy control to produce competitive, engaging games (targeting a 40–60% win rate).
4. Maintains human-like play characteristics and strict safety bounds to prevent wild rating swings.

---

## Background
*(TODO: related work on dynamic difficulty adjustment in games, Bayesian skill rating systems such as TrueSkill and Glicko, and fuzzy logic controllers in robotics/gaming. No references are invented here, in accordance with project constraints.)*

---

## Method

### 1. Stockfish Judge
Every player move is evaluated using an isolated Stockfish engine instance at fixed depth 12. The judge computes:
- Centipawn loss ($\text{CPL} = \max(0, \min(1000, \text{eval}_{\text{best}} - \text{eval}_{\text{played}}))$).
- Winning chance conversion using a logistic curve family:
  $$\text{Win\%}(\text{cp}) = 50 + 50 \cdot \left(\frac{2}{1 + e^{-0.00368208 \cdot \text{cp}}} - 1\right)$$
- Win-chance loss ($\Delta W = \max(0, W_{\text{best}} - W_{\text{played}})$).
- Move classification: best ($\Delta W = 0$ / identical move), good ($\Delta W < 10$), inaccuracy ($\Delta W < 20$), mistake ($\Delta W < 30$), and blunder ($\Delta W \ge 30$).

### 2. Bayesian Network Estimator (Unit 1)
Player skill level $L \in \{0, \dots, 9\}$ is inferred from move quality $Q \in \{0, \dots, 5\}$ conditioned on position type $P \in \{\text{losing}, \text{balanced}, \text{winning}\}$:
$$\text{Level} \longrightarrow \text{MoveQuality} \longleftarrow \text{PositionType}$$
Conditional probability tables $P(Q \mid L, P)$ were measured empirically from a corpus of 33,303 simulated moves across 400 games. Moves in the first 6 plies are skipped to avoid opening artifacts. Moves in decided positions ($W_{\text{best}} < 10\%$ or $W_{\text{best}} > 90\%$) are downweighted with $\text{DECIDED\_WEIGHT} = 0.25$ to prevent false skill drift in lost positions.

### 3. Mamdani Fuzzy Controller (Unit 2)
The controller adjusts the bot's level based on three fuzzy inputs:
- `gap`: difference between estimated player level and current bot level ($\text{mean} - \text{bot\_level}$).
- `score`: player's current win chance ($W_{\text{played}}$).
- `sd`: posterior uncertainty of the skill estimate.

The fuzzy inference system evaluates 10 linguistic rules using Mamdani minimum inference and defuzzifies with centroid (center of gravity) or Mean of Maxima (MoM). Crucial safety guards constrain the raw fuzzy output:
- `max_step`: maximum level adjustment per update ($\le 0.5$).
- `band`: bot level is bounded within $[\text{chosen} - \text{band}, \text{chosen} + \text{band}]$ ($\pm 2.0$).
- `every`: controller updates only once every 3 player moves.
- `min_moves`: controller remains dormant for the first 4 player moves.
- Uncertainty guard: when posterior standard deviation is high ($\text{trapmf}(x, 1.15, 1.40, 3, 3)$), the system fires a `hold` rule to prevent erratic adaptations.

### 4. Human-Like Bot Engine
The bot selects moves by querying Stockfish with multipv=5. Candidate moves are chosen using softmax sampling over candidate evaluations:
$$P(m_i) \propto \exp\left(\frac{\text{cp}_i - \text{cp}_{\max}}{T}\right)$$
Difficulty is controlled by a dual ladder of search depth (1 to 10) and softmax temperature $T$ (300 down to 12). Fractional levels are linearly interpolated. Crucially, each move query passes `game=object()`, forcing a fresh UCI search memory and preventing hash table transposition pollution from stronger evaluations.

### 5. Elo Calibration
Levels 0–9 were calibrated against 5 nominal Stockfish `UCI_Elo` anchors (1320, 1700, 2100, 2500, 2900) across 592 games. Ratings were fitted by maximum likelihood with the standard Elo expected-score formula (anchors held fixed), followed by a monotone (non-decreasing) correction.

### 6. Genetic Algorithm vs Random Search (Unit 3)
A Genetic Algorithm tunes 6 hyperparameters:
- `band` $\in [1.0, 3.0]$
- `max_step` $\in [0.25, 1.0]$
- `every` $\in [2, 6]$
- `min_moves` $\in [3, 8]$
- `prior_sd` $\in [1.0, 3.0]$
- `decided_weight` $\in [0.0, 1.0]$

Fitness (to minimize) combines level tracking error, score balance, level volatility, and recovery speed in a mid-game skill switch scenario:
$$F = \text{tracking\_error} + 1.0 \cdot |\text{mean\_score} - 0.5| + 2.0 \cdot \text{smoothness} + 0.5 \cdot (1 - \text{recovered\_fraction})$$
Performance is benchmarked against uniform random search with an identical evaluation budget.

---

## Experiments
- **Estimator Accuracy:** Compared 4 estimators with 5-fold cross-validation split by game, on 800 player-game sequences: (A) an exponential model of centipawn loss with per-level means calibrated on the data; (B) Naive Bayes on 6 move-quality bins, ignoring position type; (C) the same, skipping moves in decided positions; (D) the Bayesian network, conditioning move quality on level and position type.
- **Engine Bias Verification:** Validated that isolating Stockfish memory via `game=object()` eliminated search bias, confirmed by playing 40 games between equal level-5 agents.
- **Closed-Loop System Simulation:** 600 full games across 4 methods (`fixed`, `ifelse`, `fuzzy_centroid`, `fuzzy_mom`) testing tracking error, player win rate, adaptation smoothness, and mid-game skill switch recovery.
- **GA vs Random Search:** Evolution over 6 generations with population size 10 across 2 random seeds, followed by a 60-game held-out evaluation per setting.

---

## Results
*(Real empirical data extracted directly from `docs/results.md`)*

### 1. Estimator Comparison (mean absolute error in levels after n moves; 400 games, 800 sequences, 5-fold CV)
| Estimator | $n=5$ | $n=10$ | $n=20$ | $n=40$ | Within ±1 level at $n=20$ |
|---|---|---|---|---|---|
| A: Exp-CPL grid (calibrated) | 2.40 | 1.98 | 1.42 | 1.09 | 50% |
| B: Naive Bayes (position type ignored) | 2.15 | 1.82 | 1.51 | 1.24 | 39% |
| C: Naive Bayes, decided positions skipped | 2.15 | 1.83 | 1.55 | 1.41 | 39% |
| D: Bayesian network | 2.09 | 1.70 | 1.30 | 1.06 | 49% |

Spread across the 5 folds at $n=20$ (mean ± std): A 1.42 ± 0.11, B 1.51 ± 0.10, C 1.55 ± 0.10, D 1.30 ± 0.14.
D has the lowest mean error at every horizon. Its advantage over B and C (about 0.2-0.25 levels at $n=20$) is larger than the fold spread, while
its advantage over A (0.12 at $n=20$) is of the same size as the fold spread, so D and A cannot be clearly separated. Skipping decided positions (C) did not help.

### 2. Search Bias Check
In 40 games of simulated human level 5 vs fixed bot level 5:
- Human score: **0.575** [95% bootstrap CI: 0.425, 0.725].
- The confidence interval contains 0.50, verifying search bias elimination.

### 3. Closed-Loop Simulation Findings (600 games: 540 static players, 60 sudden-change games)
| Method | Tracking error, all games | Player's score, start level right | Mean \|change\| per move | Direction reversals per game | Band violations | Recovered after a sudden skill change |
|---|---|---|---|---|---|---|
| `fixed` | 1.23 [1.07, 1.38] | 0.48 | 0.000 | 0.00 | 0 | 0% |
| `ifelse` | 0.82 [0.72, 0.93] | 0.53 | 0.042 | 0.39 | 0 | 60% |
| `fuzzy_centroid` | 0.81 [0.70, 0.92] | 0.62 | 0.049 | 1.56 | 0 | 33% |
| `fuzzy_mom` | 0.97 [0.86, 1.10] | 0.53 | 0.041 | 0.69 | 0 | 33% |

Tracking error is the mean |bot level - true level| from the player's 15th move on (lower is better). Each of the 4 methods played 15 games per scenario;
the sudden-change test has only 15 games per method.

Both `ifelse` and `fuzzy_centroid` reduced tracking error versus the fixed bot by 0.41 levels (95% CI of the difference [-0.59, -0.21] and [-0.60, -0.22]);
`fuzzy_mom` by 0.25 [-0.44, -0.06]. There was no clear difference between fuzzy centroid and the if/else baseline in tracking error.
The fuzzy centroid controller changed direction about four times as often as the if/else baseline (1.56 vs 0.39 reversals per game) and recovered
in fewer sudden-change games (33% vs 60%). When the player's chosen start level was too high, adaptation raised the player's score from 0.09 (fixed) to 0.20-0.27.

### 4. Elo Calibration Ladder
- Level 0: 1030 Elo ($\pm 88$)
- Level 1: 1290 Elo ($\pm 62$)
- Level 2: 1330 Elo ($\pm 59$)
- Level 3: 1520 Elo ($\pm 56$)
- Level 4: 1680 Elo ($\pm 58$)
- Level 5: 1790 Elo ($\pm 61$)
- Level 6: 2130 Elo ($\pm 68$)
- Level 7: 2420 Elo ($\pm 69$)
- Level 8: 2670 Elo ($\pm 72$)
- Level 9: 2990 Elo ($\pm 91$)

### 5. Hyperparameter Tuning: Genetic Algorithm vs Random Search
Each run used 55 fitness evaluations of 12 games each (population 10, 6 generations for the GA; the same number of evaluations for random search), repeated with 2 seeds.
Best fitness reached (lower is better):

| Repeat | Genetic algorithm | Random search |
|---|---|---|
| 1 | 1.189 | 0.965 |
| 2 | 1.038 | 0.945 |

Random search matched or beat the GA on the training objective in both repeats (see `docs/ga_convergence.png`).
60 held-out evaluation games per configuration (seed 999):

| Setting | Tracking Error (mean [95% CI]) | \|Score - 0.5\| | Smoothness (mean \|change\| per move) |
|---|---|---|---|
| **Defaults** | 0.96 [0.74, 1.19] | 0.39 [0.34, 0.44] | 0.055 [0.051, 0.060] |
| **Best GA** | 0.96 [0.79, 1.16] | 0.37 [0.31, 0.42] | 0.032 [0.030, 0.034] |
| **Best Random** | 0.84 [0.67, 1.06] | 0.40 [0.34, 0.45] | 0.051 [0.046, 0.054] |

- Difference vs defaults (best GA - defaults): tracking error +0.01 [-0.27, +0.30]; |score - 0.5| -0.03 [-0.10, +0.05].
- Because the interval for the pre-specified decision metric (tracking error) contains 0, the code defaults were retained.
- Secondary observation, not used for the decision: the best GA configuration moved the bot's level less per move (0.032 vs 0.055, non-overlapping intervals) at the same tracking error.
  We did not test whether it also recovers more slowly after a sudden skill change.

---

## Goals vs Outcome
Targets written in `docs/goals.md` before the experiments, compared with what was measured. The original targets were in Elo; the working scale became levels (0-9), so several units changed.

| Target (written in advance) | Outcome | Met? |
|---|---|---|
| Rating estimate within ±150 Elo of the true rating by move 20 | Mean error 1.30 levels at move 20 with no starting-level information; 0.68 with a correct starting level, 1.10 if the start was 2 levels off. One level is 40-340 Elo wide, so this is not demonstrated in Elo | No, not as written |
| Win rate against simulated players between 40% and 60% | Player's score with fuzzy centroid: 0.62 when the start level was right, 0.89 when too low, 0.24 when too high (if/else: 0.53 / 0.93 / 0.20) | Only when the player chose their level correctly |
| Bot stays inside the allowed band (written as ±200 Elo) | 0 band violations in 600 games; band is ±2 levels | Yes (unit changed) |
| Bot changes by at most one small step per update (written as 50 Elo) | Largest single step was exactly 0.5 levels in every controller | Yes (unit changed) |
| App deployed publicly and playable on a phone | Deployed on Render earlier in the project; the final version's deployment is to be verified before submission | To verify |
| Methods compared: estimators, defuzzification, fuzzy vs if/else, GA vs random search | All four comparisons done (see Results) | Yes |

---

## Discussion
The Bayesian network estimator had the lowest mean error at every horizon (1.30 levels after 20 moves, 1.06 after 40, with no starting-level information) and clearly
beat the Naive Bayes variants, which shows that conditioning move quality on position type matters. It could not be clearly separated from the calibrated
exponential-CPL model (A), so we chose it for interpretability (readable probability tables) and because it handles decided positions by construction, not because it is
decisively more accurate. Down-weighting decided positions (weight 0.25) cost 0.012 levels of mean error and reduced drift when a player makes many near-perfect moves in lost positions.

In closed-loop simulation, adaptive control brought the bot about 0.4 levels closer to the player's true level than a fixed bot, with no band violations and a largest single step of exactly 0.5 levels.
The fuzzy controller (centroid) did not improve on a plain if/else controller with the same guards: tracking error was the same, it reversed direction more often, and it recovered
from a sudden skill change in fewer games (33% vs 60%, 15 games each). Centroid defuzzification tracked better than mean-of-maxima (0.81 vs 0.97). When the player chose the right level
at the start, the fixed bot was by construction exact, and the adaptive bots drifted away by 0.85-0.95 levels, a real cost of adaptation caused by the estimator's own error.
A genetic algorithm with this budget did not beat random search on the training objective, and neither beat the defaults on tracking error on held-out games.

A validation lesson: sharing one Stockfish instance between judging and move selection let the bot reuse the judge's deep search, which made it stronger than its level setting. Forcing a fresh search for every bot move (`game=object()`) removed the effect: after the fix, an equal-strength simulated player scored 0.575 [0.425, 0.725] over 40 games (`experiments/bias_check.py`), consistent with 0.5. All data, probability tables and the Elo map were regenerated after the fix.

**TODO before submitting:** to report the size of the original bias, temporarily remove `game=object()` from `engine/humanlike.py`, run `python experiments/bias_check.py --games 40 --workers 3`, record the score with its interval here, then restore the fix. (An early check outside this project's files gave about 0.29, but that number is not from this repository and must not be quoted until reproduced.)

---

## Limitations
1. **Engine Elo Scale:** Levels are mapped to Stockfish's UCI_Elo scale, where anchors were evaluated at fast time controls (0.1s/move); ratings are likely overstated compared to official FIDE/USCF ratings.
2. **Simulated Opponents:** Evaluation used synthetic bots playing via the same depth/temperature model; real human errors involve psychological and pattern-recognition factors not fully captured by softmax temperature.
3. **Non-Uniform Elo Increments:** Elo spacing is uneven (steps of 260, 40, 190, 160, 110, 340, 290, 250 and 320 Elo from level 0 to 9). Levels 1 and 2 are only 40 apart, less than the error bars (about ±60), so they are effectively indistinguishable.
4. **Estimation Lag:** The estimator requires approximately 20 moves to reach an error below 1.3 levels, meaning very short games may not fully adapt.
5. **Beginner Floor:** Level 0 (depth 1, $T=300$) may still prove challenging for absolute beginners who do not know basic piece values.
6. **Stateless API Design:** The web client transmits `bot_level`, allowing client-side tampering in non-controlled environments.
7. **Decided Position Ambiguity:** Moves in completely lost or won positions ($<10\%$ or $>90\%$) can receive "good" classifications despite high CPL because win-chance loss is negligible.
8. **Opening Diversity:** Simulated training data originated from random 6-ply sequences rather than structured human openings.
9. **Hosting Inactivity:** On free cloud instances (e.g. Render), services spin down after 15 minutes, causing cold start delays.
10. **Small samples in some tests:** the sudden-skill-change test has 15 games per method, and the GA comparison used 55 evaluations per run and 2 repeats, so those results are suggestive, not definitive.
11. **Fuzzy controller not better than if/else:** in our simulations the fuzzy controller offered no tracking advantage over a plain threshold controller; its value here is interpretability (named rules) and the explanation shown to the player.

---

## Future Work
- **Human Game Calibration:** Retrain Bayesian probability tables on large open datasets of real human games (e.g. Lichess Open Database) indexed by user ratings.
- **Neural and RL Baselines:** Compare the fuzzy controller with a reinforcement learning agent (e.g. PPO) trained on player retention and challenge balancing.
- **Formal User Study:** Conduct controlled human subject experiments measuring player engagement, perceived fairness, and enjoyment compared to fixed-strength engines.
