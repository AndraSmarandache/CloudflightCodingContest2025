# Cloudflight Coding Contest 2025 · Data/AI

**Team Darkside: Smarandache Andra + Smarandache Alexandru**

## Overview

Six Python solutions for the Data/AI track, covering data parsing, gradient boosting, classification, and forecasting.

## Results

- **Local Ranking**: 1st place
- **Global Ranking**: 6th place
- **Total Levels**: 6/6 completed
  
## Competition Structure

### Level 1: BOP Sorting
- **Task**: Sort Bird Observation Points by temperature, humidity, and ID
- **Challenge**: Parse numbers in text format ("twenty", "thirty five")
- **Solution**: Dictionary mapping + multi-criteria sorting

### Level 2: Bird Love Score Prediction
- **Task**: Predict missing Bird Love Scores using ML
- **Approach**: Feature engineering (18 features) + HistGradientBoostingRegressor
- **Techniques**: Feature engineering, gradient boosting, validation
- **Metrics**: RMSE

### Level 3: Bird Species Classification
- **Task**: Classify bird flocks into 6 species based on movement patterns
- **Approach**: Heuristic rules based on structural features
- **Features**: Palindrome detection, LCP, temperature analysis, node patterns

### Level 4: Species Classification with ML
- **Task**: Classify species with partially labeled data
- **Approach**: Hybrid strategy (ML when ≥3 labeled species, heuristics otherwise)
- **Features**: 30+ features per path, flock-level aggregation
- **Metrics**: F1 Score (macro)

### Level 5: Bird Arrivals Forecasting
- **Task**: Predict top 50 BOPs with most arrivals for days 731-760
- **Approach**: Persistence model with occupancy correction
- **Model**: `predicted = arrivals[day-1] × (occupancy[day]/occupancy[day-1])^α`
- **Optimization**: Grid search for optimal α parameter

### Level 6: Temporal Pattern Recognition
- **Task**: Predict top 50 BOPs for day 791
- **Approach**: Identified temporal reversal pattern (days 761-790 are reverse of 760-731)
- **Solution**: Day 791 = Day 730 (pattern continuation)

## Technologies

- **Python 3.12+**
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical operations
- **scikit-learn**: Machine learning models
  - HistGradientBoostingRegressor
  - HistGradientBoostingClassifier
- **Standard Library**: csv, argparse, pathlib, collections

## Project Structure

Each level has its own problem statement, Python solution, and input/output files. See [the full write-up](Documentation.docx) or browse [Level 1](level_1/), [Level 2](level_2/), [Level 3](level_3/), [Level 4](level_4/), [Level 5](level_5/), and [Level 6](level_6/).

## Usage

From the repository root, try the sample for Level 1 with Python alone:

```bash
python level_1/level1.py level_1/level_1_sample.in
```

For the full set, install the numeric and ML dependencies in a virtual environment. The scripts write their predictions alongside the inputs and can overwrite checked-in output files.

```bash
python -m pip install -r requirements.txt

# Level 1
python level_1/level1.py

# Level 2
python level_2/level2.py

# Level 3
python level_3/level3.py

# Level 4
python level_4/level4.py

# Level 5
python level_5/level5.py

# Level 6
python level_6/level6.py
```
