# MAKF-Modified Adaptive Kalman Filter

Modular Python experiments for adaptive Kalman filtering and motion-state estimation.

## Contents
- main.py coordinates an experiment using settings from config.py.
- AKF_Algorithms contains adaptive-filter implementations.
- DataProcessor.py prepares real or simulated data.
- ResultPlotter.py, calculateError.py, and JudgmentCriteria.py analyze and visualize results.

## Requirements
Python 3 and the scientific packages imported by the modules, including NumPy, pandas, and Matplotlib.

## Run
From the repository root, review config.py and verify the selected data files under real_dataset or sim_dataset, then run main.py.
