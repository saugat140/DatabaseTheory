"""
Main entry point for Parallel Hash Join with Adaptive Skew Handling
Authors: Sabal, Saugat, Aayush
"""

import sys
import argparse
from data.generator import DataGenerator
from join.baseline import BaselineHashJoin
from join.adaptive import AdaptiveHashJoin
import time

def print_banner():
    """Print project banner"""
    print("="*80)
    print(" " * 15 + "ADAPTIVE PARALLEL HASH JOIN")
    print(" " * 10 + "Runtime Skew Detection and Load Balancing")
    print("="*80)
    print()

def run_single_experiment(data_size, num_workers, skew_param):
    """Run a single experiment configuration"""
    print(f"\n{'='*80}")
    print(f"Configuration: {data_size} tuples, {num_workers} workers, skew={skew_param}")
    print(f"{'='*80}")
    
    # Generate data
    generator = DataGenerator()
    print(f"Generating data...")
    
    if skew_param == 0.0:
        R = generator.generate_uniform(data_size)
        S = generator.generate_uniform(data_size)
        print("Distribution: Uniform")
    else:
        R = generator.generate_zipf(data_size, zipf_param=skew_param)
        S = generator.generate_zipf(data_size, zipf_param=skew_param)
        print(f"Distribution: Zipf(α={skew_param})")
    
    # Get statistics
    stats_R = generator.get_skew_statistics(R)
    print(f"\nRelation R: {stats_R['total_tuples']} tuples, "
          f"{stats_R['unique_keys']} unique keys")
    print(f"Most frequent key appears {stats_R['max_frequency']} times")
    
    # Run baseline
    print(f"\n--- Running Baseline Hash Join ---")
    baseline = BaselineHashJoin(num_workers=num_workers)
    start = time.time()
    results_baseline, metrics_baseline = baseline.join(R, S)
    baseline_time = time.time() - start
    
    print(f"Runtime: {metrics_baseline['runtime']:.3f}s")
    print(f"Load Imbalance (CV): {metrics_baseline['load_imbalance']:.3f}")
    print(f"Tuples per worker: {metrics_baseline['tuples_per_worker']}")
    print(f"Join results: {results_baseline} tuples")
    
    # Run adaptive
    print(f"\n--- Running Adaptive Hash Join ---")
    adaptive = AdaptiveHashJoin(num_workers=num_workers)
    start = time.time()
    results_adaptive, metrics_adaptive = adaptive.join(R, S)
    adaptive_time = time.time() - start
    
    print(f"Runtime: {metrics_adaptive['runtime']:.3f}s")
    print(f"Load Imbalance (CV): {metrics_adaptive['load_imbalance']:.3f}")
    print(f"Tuples per worker: {metrics_adaptive['tuples_per_worker']}")
    print(f"Hot keys detected: {metrics_adaptive['hot_keys_detected']}")
    print(f"Skew detection overhead: {metrics_adaptive['redistribution_overhead']:.3f}s")
    print(f"Join results: {results_adaptive} tuples")
    
    # Comparison
    speedup = metrics_baseline['runtime'] / metrics_adaptive['runtime']
    print(f"\n{'='*80}")
    print(f"SPEEDUP: {speedup:.2f}x")
    print(f"Load imbalance reduction: "
          f"{(1 - metrics_adaptive['load_imbalance']/metrics_baseline['load_imbalance'])*100:.1f}%"
          if metrics_baseline['load_imbalance'] > 0 else "N/A")
    print(f"{'='*80}")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description='Adaptive Parallel Hash Join Experiments'
    )
    parser.add_argument('--size', type=int, default=100000,
                        help='Number of tuples per relation (default: 100000)')
    parser.add_argument('--workers', type=int, default=4,
                        help='Number of worker processes (default: 4)')
    parser.add_argument('--skew', type=float, default=1.5,
                        help='Zipf skew parameter (0.0 for uniform, default: 1.5)')
    parser.add_argument('--full', action='store_true',
                        help='Run full experimental suite')
    
    args = parser.parse_args()
    
    print_banner()
    
    if args.full:
        # Run comprehensive experiments
        print("Running comprehensive experimental suite...")
        print("This may take several minutes...")
        
        skew_params = [0.0, 1.0, 1.5, 2.0]
        for skew in skew_params:
            run_single_experiment(args.size, args.workers, skew)
    else:
        # Run single experiment
        run_single_experiment(args.size, args.workers, args.skew)

if __name__ == "__main__":
    main()
