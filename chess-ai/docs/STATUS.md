# Project Status

## Stage 1 - Rebuild data pipeline: DONE
- **Commands run:**
  - `python experiments/generate_data.py --games 40 --workers 4` (generated 33,303 moves across 400 games in 741s)
  - `python experiments/check_data.py` (average CPL falls monotonically from 104.3 at L0 down to 10.6 at L9)
  - `python experiments/compare_estimators.py` (Method D Bayesian network confirmed lowest MAE: 2.09 @ n=5, 1.70 @ n=10, 1.30 @ n=20, 1.06 @ n=40)
  - `python experiments/tune_estimator.py` (80% coverage honest at 84-87% with temper 1.0; starting prior verified)
  - `python experiments/recheck_after_fix.py` (confirmed `DECIDED_WEIGHT = 0.25` within 0.012 of 1.0; median posterior sd at 20 moves A = 1.15, at 6 moves B = 1.40)
  - `python scripts/05_build_tables.py` (regenerated `modeling/tables.json` from 33,303 moves, 400 games)
  - `python experiments/calibrate_elo.py --games 8 --anchors 1320,1700,2100,2500,2900 --workers 3` (592 games, 1253s)
  - `python experiments/fit_elo.py` (fitted monotonic Elo ratings: 1030 at L0 to 2990 at L9; saved `modeling/elo_map.json`)
  - `python scripts/smoke_test.py` (FastAPI TestClient verified endpoints `/api/new` and `/api/move`)
- **Key numbers:**
  - Bias fix increased average CPL across all levels by 3.3 to 23.0 centipawns (eliminating artificial engine transposition lookup advantage).
  - DECIDED_WEIGHT = 0.25 keeps MAE within 0.012 of full weight while preventing runaway drift on lost positions.
- **Files updated:**
  - `modeling/bayes_net.py`
  - `modeling/tables.json`
  - `modeling/elo_map.json`
  - `fuzzy/controller.py`
  - `experiments/recheck_after_fix.py`
  - `docs/results.md`
  - `requirements-dev.txt`
  - `scripts/smoke_test.py`



## Stage 2 - Simulation experiments: DONE
- **Commands run:**
  - `python experiments/bias_check.py --games 40 --workers 3` (Passed: human score 0.575, 95% bootstrap CI [0.425, 0.725] contains 0.5)
  - `python experiments/simulate.py --experiment all --games 15 --workers 3` (600 games completed in 2753s)
  - `python experiments/analyze_simulation.py` (Full analysis generated and documented in `docs/results.md`)
- **Key numbers:**
  - `fuzzy_centroid` and `ifelse` both reduced tracking error vs `fixed` by -0.41 levels (95% CI [-0.60, -0.22] and [-0.59, -0.21]).
  - Zero band violations across all 600 games.
- **Files updated:**
  - `experiments/bias_check.py`
  - `docs/results.md`


## Stage 3 - Deployment checkpoint: DONE
- **Commands run:**
  - `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000` (started local server)
  - `python scripts/http_smoke_test.py` (live HTTP smoke test for both White and Black, 3 moves each)
- **Checklist verified:**
  - `Dockerfile` verified: includes `COPY config.py .`, `COPY backend ./backend`, `COPY frontend ./frontend`, `COPY engine ./engine`, `COPY modeling ./modeling`, `COPY fuzzy ./fuzzy`.
  - `requirements.txt` verified: contains exactly `python-chess`, `numpy`, `fastapi`, `uvicorn[standard]`.
  - Live API verified: `estimate.elo` and `bot.elo` are non-null on all responses.
- **Render Deployment Checklist:**
  1. Verify the Render web service watches branch: `new-feature`.
  2. Ensure root directory is set to repository root or `chess-ai` as configured in Render.
  3. Wait for Docker build to complete successfully on Render.
  4. Open the live deployment URL: `https://chess-bro.onrender.com`.
  5. Select Level 3, White, and play 3 moves (`1.e4`, `2.Nf3`, `3.d4`), confirming the bot responds, move log populates, and both estimated Elo and bot Elo update.
  6. Start a new game as Black, confirm the bot opens as White.
- **Files updated:**
  - `scripts/http_smoke_test.py`
  - `docs/STATUS.md`
