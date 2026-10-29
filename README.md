# Adaptive Chess AI

An adaptive chess sparring partner that dynamically estimates a player's skill level (0–9) online and adjusts its playing strength in real time to match the player, keeping games balanced, engaging, and instructive.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Frontend["Frontend (Chessground UI)"]
        UI["Interactive Board & Move Input"]
        Spec["Spectator Panel (Toggleable)"]
        Review["Post-Game Review Screen"]
    end

    subgraph Backend["FastAPI Backend (Stateless)"]
        API["/api/new & /api/move Endpoints"]
    end

    subgraph Engine["Stockfish Engine Core"]
        Judge["Judge Engine (Depth 12)<br/>analyse_move()"]
        Bot["Human-Like Engine<br/>choose_move() (Top-5 + Softmax)"]
    end

    subgraph AI_Modules["Adaptive AI Pipeline"]
        Bayes["Unit 1: Bayesian Network Estimator<br/>P(Quality | Level, PositionType)"]
        Fuzzy["Unit 2: Mamdani Fuzzy Controller<br/>Inputs: Gap, Score, Uncertainty (sd)<br/>Guards: max_step, band, min_moves, every"]
        Elo["Elo Calibration Map<br/>Monotonic UCI_Elo Anchor Mapping"]
    end

    UI -->|Player Move (UCI)| API
    API --> Judge
    Judge -->|CPL, Win-Loss, Quality Bin| Bayes
    Bayes -->|Estimated Level, Posterior SD| Fuzzy
    Fuzzy -->|New Bot Level (Guarded)| Bot
    Bot -->|Bot Counter-Move| API
    Elo -.->|Estimated & Bot Elo| API
    API -->|Game State + Analysis + Estimate| UI
    UI -.-> Spec
    UI -.-> Review
```

---

## Course Units Implemented

- **Unit 1 — Bayesian Networks:** An online Bayesian network estimating skill level from move quality conditional on position type (`losing`, `balanced`, `winning`) with empirical conditional probability tables (`modeling/tables.json`).
- **Unit 2 — Fuzzy Control:** Mamdani fuzzy inference system with triangular and trapezoidal membership functions comparing centroid vs. mean of maxima (MoM) defuzzification, equipped with safety guards (`max_step`, `band`, `every`, `min_moves`).
- **Unit 3 — Genetic Algorithm:** Hyperparameter optimization (`tune_ga.py`) evolving controller and estimator parameters (band, max_step, every, min_moves, prior_sd, decided_weight) compared against uniform random search under identical evaluation budgets.
- *Deliberately Excluded by Design:* Reinforcement Learning (RL) and Gaussian Mixture Models (GMM).

---

## Windows Setup

### Prerequisites
- Windows 10/11 with PowerShell
- Python 3.11+
- Stockfish UCI binary (included under `engine/stockfish/`)

### Setup Virtual Environment
```powershell
# Create virtual environment
python -m venv .venv

# Activate environment
.\.venv\Scripts\Activate.ps1

# Install server requirements
pip install -r requirements.txt

# Install development and testing dependencies
pip install -r requirements-dev.txt
```

### Stockfish Configuration
The Stockfish binary path is configured in `config.py`. By default, it resolves to `engine/stockfish/stockfish-windows-x86-64-universal.exe`. On Linux/Docker, override it via the `STOCKFISH_PATH` environment variable:
```powershell
$env:STOCKFISH_PATH = "C:\path\to\stockfish.exe"
```

---

## Running Locally

Start the local server with Uvicorn:
```powershell
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```
Open your browser at `http://127.0.0.1:8000`.

---

## Running Automated Tests

Run the full pytest suite:
```powershell
python -m pytest -q
```

---

## Running Experiments (In Order)

All experiments run one at a time with `--workers 3` from the repository root:

1. **Generate Move Dataset (isolated engine searches):**
   ```powershell
   python experiments/generate_data.py --games 40 --workers 4
   ```
2. **Validate Dataset CPL Monotonicity:**
   ```powershell
   python experiments/check_data.py
   ```
3. **Compare Estimators:**
   ```powershell
   python experiments/compare_estimators.py
   ```
4. **Tune Estimator Posterior Coverage:**
   ```powershell
   python experiments/tune_estimator.py
   ```
5. **Decided Positions Weight & Uncertainty Tuning:**
   ```powershell
   python experiments/recheck_after_fix.py
   ```
6. **Rebuild Probability Tables:**
   ```powershell
   python scripts/05_build_tables.py
   ```
7. **Calibrate Elo Ratings against Stockfish Anchors:**
   ```powershell
   python experiments/calibrate_elo.py --games 8 --anchors 1320,1700,2100,2500,2900 --workers 3
   ```
8. **Fit Monotonic Elo Map:**
   ```powershell
   python experiments/fit_elo.py
   ```
9. **Search Bias Verification:**
   ```powershell
   python experiments/bias_check.py --games 40 --workers 3
   ```
10. **Closed-Loop Simulation (600 games):**
    ```powershell
    python experiments/simulate.py --experiment all --games 15 --workers 3
    ```
11. **Analyze Closed-Loop Simulation:**
    ```powershell
    python experiments/analyze_simulation.py
    ```
12. **Hyperparameter Tuning with GA vs Random Search:**
    ```powershell
    python experiments/tune_ga.py --repeats 2 --workers 3
    ```

All empirical metrics and raw outputs are documented in [docs/results.md](file:///c:/Users/Vishesh/Downloads/chess-bro-new-feature/chess-bro-new-feature/chess-ai/docs/results.md).

---

## Deployment on Render (Docker)

The project includes a production-ready `Dockerfile` based on `python:3.11-slim`:
- Installs the system `stockfish` package via `apt-get`.
- Installs only minimal production dependencies from `requirements.txt`.
- Sets `ENV STOCKFISH_PATH=/usr/games/stockfish`.
- Starts the FastAPI app via `uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}`.

### Render Deployment Checklist
1. Link GitHub repository to Render and set branch to `new-feature`.
2. Select **Docker** environment.
3. Verify environment variables and health check routes.
4. Open the live URL (e.g. `https://chess-bro.onrender.com`).
5. Play 3 moves as White and 3 moves as Black to verify full functionality.

---

## Limitations

- **Engine Elo Scale:** Levels are mapped to Stockfish's UCI_Elo scale where anchor matches ran at short time limits (0.1s/move), likely overstating human-equivalent ratings.
- **Simulated Humans:** Closed-loop evaluation used the bot's own human-like engine at varying depths/temperatures; performance with real human players will exhibit greater variance.
- **Non-Linear Elo Spacing:** The level ladder is uneven: from level 0 to 9 the steps are 260, 40, 190, 160, 110, 340, 290, 250 and 320 Elo, and levels 1 and 2 (40 apart) are within the error bars (about ±60).
- **Estimator Convergence Lag:** The Bayesian estimator has an MAE of ~1.3 levels at move 20; early moves are inherently noisy.
- **Beginner Floor:** Level 0 (depth 1, $T=300$) may still play tactical captures that challenge absolute beginners.
- **Client-Side Bot Level State:** The browser client transmits `bot_level` in requests to remain stateless, allowing deliberate client-side tampering.
- **Decided Position Labeling:** In positions outside 10–90% win chance, moves losing centipawns may still be labelled "good" because win-chance loss is negligible.
- **Opening Variety:** Simulated games started from random 6-ply openings rather than realistic human opening books.
- **Free-Tier Sleep:** Render free instances spin down after 15 minutes of inactivity, resulting in a cold start delay.
