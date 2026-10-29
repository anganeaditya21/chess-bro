# Project Goals

## Problem statement
An adaptive chess opponent that estimates a player's skill online
using Bayesian inference and adjusts its strength through a fuzzy
controller, evaluated with simulated players of known rating.

## Success targets (can change later, but write them now)
1. Rating estimate within ±150 Elo of the true rating by move 20.
2. Win rate of the adaptive bot vs simulated players: 40-60%.
3. Bot strength stays inside the allowed band (±200 around chosen level).
4. Bot strength changes by at most 50 per update (no wild jumps).
5. App deployed publicly; full game playable on a phone.

## Methods to compare
- Estimator: grid Bayesian vs Naive Bayes
- Defuzzification: centroid vs mean of maxima
- Controller: fuzzy vs if/else baseline
- Tuning: genetic algorithm vs random search

## Dropped by design
RL (future work), separate spectator device, GMM



