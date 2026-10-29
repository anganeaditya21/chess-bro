<div align="center">

# ♞ Chess Bro

### Chess that learns how you play.

An adaptive chess sparring partner. It judges every move you make, estimates your level on a 0–9 scale, and nudges its own strength toward yours in small, guarded steps.

![Python](https://img.shields.io/badge/Python-3.11+-4EA9FF?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-7BE0B0?style=for-the-badge&logo=fastapi&logoColor=white)
![Stockfish](https://img.shields.io/badge/Stockfish-UCI-8FDCFF?style=for-the-badge)
![Tests](https://img.shields.io/badge/tests-18-FFC27A?style=for-the-badge)

<img src="docs/images/landing.png" alt="Chess Bro landing page" width="860">

</div>

---

## ✨ How it works

| | Step | What happens |
|---|---|---|
| 1 | **Every move is judged** | Stockfish (depth 12) compares your move with the best one and measures the win chance it cost you. |
| 2 | **Your level is estimated** | A Bayesian network turns those results into a level from 0 to 9, with a likely range. |
| 3 | **The bot adjusts** | A Mamdani fuzzy controller moves the bot's strength toward yours, never faster than 0.5 levels per update. |

The bot's own moves come from Stockfish's top five candidates, weighted by a softmax whose depth and temperature depend on the current level.

<div align="center">
<img src="docs/images/new-game.png" alt="New game sheet: choose colour and starting level" width="640">
</div>

## 🧭 Architecture

```mermaid
flowchart LR
    UI["Browser<br/>Chessground board"] -->|"fen, move, history,<br/>prior_level, bot_level, since_update"| API["FastAPI<br/>POST /api/move"]
    API --> Judge["Judge<br/>analyse_move()<br/>Stockfish depth 12"]
    Judge -->|"win_loss, win_best, ply"| Bayes["Bayesian estimator<br/>P(quality | level, position type)"]
    Bayes -->|"mean, sd, moves_used"| Fuzzy["Fuzzy controller<br/>gap · score · sd"]
    Fuzzy -->|"bot level (guarded)"| Bot["Human-like bot<br/>top-5 + softmax"]
    Bot --> API
    API -->|"state, analysis, estimate, bot"| UI
```

The server is stateless: the browser sends the move history, the chosen starting level, the bot's current level and a controller counter with each request, and the server rebuilds the estimator and controller from them.

| Component | File | Role |
|---|---|---|
| API | `backend/main.py` | `/api/new`, `/api/move`, serves the frontend |
| Move judge | `engine/analysis.py` | Centipawn loss, win chance, move label |
| Opponent | `engine/humanlike.py` | Level → depth and temperature → move |
| Estimator | `modeling/bayes_net.py` | Posterior over levels 0–9 |
| Elo map | `modeling/elo.py` | Approximate Elo labels (engine scale) |
| Controller | `fuzzy/controller.py`, `fuzzy/mamdani.py` | Fuzzy level change plus guardrails |

## 🔬 The three mechanisms

### 1. Move analysis
`win% = 50 + 50 · (2 / (1 + e^(−0.00368208 · cp)) − 1)`

A move's `win_loss` is the win chance of the best move minus that of the move played. Labels: **best** (engine's top move), **good** (< 10 points lost), **inaccuracy** (< 20), **mistake** (< 30), **blunder** (≥ 30).

### 2. Bayesian skill estimate
The network is `Level → MoveQuality ← PositionType`. Move quality has six bins of `win_loss`, and position type is losing / balanced / winning. The conditional tables were **counted from 33,303 simulated moves across 400 simulated games** (`modeling/tables.json`). Opening plies up to 6 are skipped, and moves in already-decided positions count with weight 0.25. The starting level you choose becomes a prior: a bump around that level plus 10% flat mass.

### 3. Fuzzy controller
Inputs: `gap` (estimated level − bot level), `score` (your win chance after the move) and `sd` (estimate uncertainty). Ten rules, centroid defuzzification, output between −1 and +1 levels.

<div align="center"><img src="docs/images/fuzzy-membership.png" alt="Membership functions" width="860"></div>

**Guardrails (defaults):**

| Guard | Value |
|---|---|
| Max change per update | 0.5 levels |
| Band around your chosen level | ±2 levels |
| Acts every | 3 player moves |
| Minimum counted moves | 4 |

## 📊 Results (simulation only)

All numbers come from `docs/results.md`. They use simulated players, not people.

| Experiment | Setup | Result |
|---|---|---|
| Estimator error | 800 simulated sequences, flat prior | MAE in levels: 2.09 (5 moves) → 1.70 → 1.30 → 1.06 (40 moves) |
| Adaptive vs fixed bot | 540 main games, error from move 15 on | fixed 1.23 · if/else 0.82 · **fuzzy centroid 0.81** · fuzzy MoM 0.97 |
| Difference vs fixed | same | −0.41 [−0.60, −0.22] for fuzzy centroid (95% CI) |
| Safety | 600 simulated games | 0 band violations, largest step 0.50 |
| Genetic algorithm vs defaults | 60 held-out games | +0.01 [−0.27, +0.30], so defaults kept |

Fuzzy centroid and the plain if/else baseline showed no clear difference in tracking error.

## 🚀 Quick start

**Requirements:** Python 3.11+ and a Stockfish UCI binary. The board assets are loaded from a CDN, so the browser needs internet access.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-dev.txt   # tests and experiments

# Stockfish: defaults to engine/stockfish/stockfish-windows-x86-64-universal.exe
# Elsewhere, point to your binary:
$env:STOCKFISH_PATH = "C:\path\to\stockfish.exe"

python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. On Linux or macOS use `export STOCKFISH_PATH=/usr/games/stockfish` and the same `uvicorn` command.

### Docker

```bash
docker build -t chess-bro .
docker run -p 8000:8000 chess-bro
```

The image is based on `python:3.11-slim`, installs Stockfish with `apt-get`, and starts uvicorn on `$PORT` (default 8000). `docs/STATUS.md` includes a Render deployment checklist.

### Tests

```powershell
python -m pytest -q
```

18 tests cover analysis, estimator, controller, API and Elo mapping.

## 🧪 Reproducing the experiments

Run from the repository root, in this order (details in `docs/results.md`):

```powershell
python experiments/generate_data.py --games 40 --workers 4
python experiments/check_data.py
python experiments/compare_estimators.py
python experiments/tune_estimator.py
python experiments/recheck_after_fix.py
python scripts/05_build_tables.py
python experiments/calibrate_elo.py --games 8 --anchors 1320,1700,2100,2500,2900 --workers 3
python experiments/fit_elo.py
python experiments/bias_check.py --games 40 --workers 3
python experiments/simulate.py --experiment all --games 15 --workers 3
python experiments/analyze_simulation.py
python experiments/tune_ga.py --repeats 2 --workers 3
```

## 🗂 Project layout

```
backend/      FastAPI app (main.py)
frontend/     index.html, styles.css, shell.js (glass UI, spectator and review views)
engine/       analysis.py (judge), humanlike.py (opponent)
modeling/     bayes_net.py, elo.py, tables.json, elo_map.json
fuzzy/        mamdani.py, controller.py, baseline.py
experiments/  data generation, estimator comparison, simulation, GA tuning
scripts/      smoke tests and table builder
tests/        pytest suite
docs/         goals, report, results, status
```

## 👀 In the interface

- **Bot level badge** is always visible during a game.
- **Spectator view** (off by default) reveals the eval bar, estimated level and range, and why the controller acted.
- **Review game** shows best vs played move arrows, a win-chance chart, key moments and the bot's adaptation history.

## ⚠️ Limitations

- Evaluation used simulated players built from the bot's own depth/temperature engine, so behaviour with real people may differ.
- Elo labels sit on Stockfish's `UCI_Elo` scale from fast anchor games (0.1 s/move) and likely overstate human-equivalent ratings.
- The estimator needs roughly 20 moves to reach an error near 1.3 levels.
- `bot_level` is sent by the client, so it can be tampered with.
- In already-decided positions a costly move can still be labelled "good".
- Training positions came from random 6-ply openings, not human opening books.

## 🔭 Future work

Suggested in `docs/report.md`: calibrate the tables on real human games, compare against a reinforcement-learning baseline, and run a controlled user study. None of these is implemented yet.

---

<div align="center">Built with python-chess, NumPy, FastAPI, Chessground and Stockfish.</div>
