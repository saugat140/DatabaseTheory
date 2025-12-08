# Adaptive Parallel Hash Join with Runtime Skew Handling

## Project Overview
This project implements and evaluates an adaptive parallel hash join algorithm that 
dynamically detects and handles data skew during query execution.

**Algorithm Details:**
- **Baseline:** Standard parallel hash join using hash-based partitioning
- **Adaptive:** Runtime skew detection via sampling, with hot keys replicated to all workers for load balancing
- **Skew Detection:** Uses 1% random sampling to identify keys appearing >15% of the time
- **Load Balancing:** Hot keys are broadcast to all workers, normal keys use hash partitioning

## Team Members
- **Sabal**: Adaptive skew-handling implementation, result analysis
- **Saugat**: Data generation, experimental setup, baseline implementation
- **Aayush**: Baseline hash join, presentation preparation

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Usage

### Environment Setup

Make sure you're in the project folder (where `main.py` is located).

Install dependencies once:
```bash
pip install -r requirements.txt
```

### Basic Run (Single Experiment)

Run a single experiment with specific parameters:

```bash
python main.py --size 1000000 --workers 8 --skew 1.5
```

**Parameters:**
- `--size`: Number of tuples per relation (default: 100000)
- `--workers`: Number of parallel workers (default: 4)
- `--skew`: Skew parameter - use `0` or `"uniform"` for no skew, or `1.0-2.0` for Zipf skew (default: 1.5)

**Example outputs:**
- Runtime for baseline and adaptive joins
- Load imbalance metrics (Coefficient of Variation)
- Tuples per worker distribution
- Memory usage (total and average per worker)
- Hot keys detected (for adaptive algorithm)
- Skew detection overhead (for adaptive algorithm)
- Speedup comparison
- Load imbalance reduction percentage

### Full Sweep (Multiple Configurations)

Run a comprehensive experimental suite across multiple parameter combinations:

```bash
python main.py --full
```

This will:
- Loop over multiple `--size` values: [100000, 500000, 1000000]
- Loop over multiple `--workers` values: [4, 8, 16]
- Loop over multiple `--skew` values: [0.0, 1.0, 1.5, 2.0]
- Print detailed results for each experiment
- Save all results to a CSV file (default: `results_TIMESTAMP.csv`)
- Display a summary table at the end

**Custom output file:**
```bash
python main.py --full --output my_results.csv
```

### Output Format

The CSV output includes the following columns:
- `size`: Number of tuples per relation
- `workers`: Number of parallel workers
- `skew`: Skew parameter value
- `skew_label`: Label (uniform or zipf_X)
- `baseline_runtime`: Baseline join runtime (seconds)
- `baseline_load_imbalance`: Baseline load imbalance (CV)
- `baseline_results`: Number of join result tuples
- `baseline_memory_mb`: Baseline total memory usage (MB)
- `baseline_memory_avg_mb`: Baseline average memory per worker (MB)
- `adaptive_runtime`: Adaptive join runtime (seconds)
- `adaptive_load_imbalance`: Adaptive load imbalance (CV)
- `adaptive_results`: Number of join result tuples
- `adaptive_memory_mb`: Adaptive total memory usage (MB)
- `adaptive_memory_avg_mb`: Adaptive average memory per worker (MB)
- `hot_keys_detected`: Number of hot keys detected
- `redistribution_overhead`: Skew detection overhead (seconds)
- `speedup`: Speedup factor (baseline/adaptive)
- `load_reduction`: Load imbalance reduction percentage

**Note:** When hot keys are detected, the adaptive algorithm replicates them to all workers for load balancing. Result counting uses an approximation to avoid duplicate counting. For exact counts, verify against baseline results.

## Project Structure

```
DatabaseTheory/
├── main.py              # Main entry point
├── requirements.txt     # Python dependencies
├── data/
│   ├── generator.py    # Synthetic data generation
│   └── __init__.py
└── join/
    ├── baseline.py     # Baseline parallel hash join
    ├── adaptive.py     # Adaptive skew-handling join
    └── __init__.py
```
