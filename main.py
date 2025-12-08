"""
Main entry point for Parallel Hash Join with Adaptive Skew Handling
Authors: Sabal, Saugat, Aayush
"""

import sys
import argparse
import csv
from datetime import datetime
import time
import multiprocessing as mp
import numpy as np

# Set multiprocessing start method for Windows compatibility
# MUST be done before importing modules that use multiprocessing
if sys.platform == 'win32':
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        # Already set, ignore
        pass

from data.generator import DataGenerator
from join.baseline import BaselineHashJoin
from join.adaptive import AdaptiveHashJoin

# Ensure output is flushed immediately
try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    # Python < 3.7 doesn't have reconfigure
    pass

def print_banner():
    """Print project banner"""
    print("="*80)
    print(" " * 15 + "ADAPTIVE PARALLEL HASH JOIN")
    print(" " * 10 + "Runtime Skew Detection and Load Balancing")
    print("="*80)
    print()

def run_single_experiment(data_size, num_workers, skew_param, verbose=True):
    """Run a single experiment configuration
    
    Returns:
        dict: Experiment results with metrics
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"Configuration: {data_size} tuples, {num_workers} workers, skew={skew_param}")
        print(f"{'='*80}")
    
    # Generate data
    generator = DataGenerator()
    if verbose:
        print(f"Generating data...")
    
    if skew_param == 0.0 or skew_param == "uniform":
        R = generator.generate_uniform(data_size)
        S = generator.generate_uniform(data_size)
        skew_label = "uniform"
        if verbose:
            print("Distribution: Uniform")
    else:
        R = generator.generate_zipf(data_size, zipf_param=skew_param)
        S = generator.generate_zipf(data_size, zipf_param=skew_param)
        skew_label = f"zipf_{skew_param}"
        if verbose:
            print(f"Distribution: Zipf(alpha={skew_param})")
    
    # Get statistics
    stats_R = generator.get_skew_statistics(R)
    if verbose:
        print(f"\nRelation R: {stats_R['total_tuples']} tuples, "
              f"{stats_R['unique_keys']} unique keys")
        print(f"Most frequent key appears {stats_R['max_frequency']} times")
    
    # Run baseline
    if verbose:
        print(f"\n--- Running Baseline Hash Join ---")
    baseline = BaselineHashJoin(num_workers=num_workers)
    start = time.time()
    results_baseline, metrics_baseline = baseline.join(R, S)
    baseline_time = time.time() - start
    
    if verbose:
        print(f"Runtime: {metrics_baseline['runtime']:.3f}s")
        print(f"Load Imbalance (CV): {metrics_baseline['load_imbalance']:.3f}")
        print(f"Tuples per worker: {metrics_baseline['tuples_per_worker']}")
        if 'memory_per_worker' in metrics_baseline:
            total_mem = sum(metrics_baseline['memory_per_worker'])
            print(f"Memory usage: {total_mem / (1024*1024):.2f} MB total, "
                  f"{np.mean(metrics_baseline['memory_per_worker']) / (1024*1024):.2f} MB avg per worker")
        print(f"Join results: {results_baseline} tuples")
    
    # Run adaptive
    if verbose:
        print(f"\n--- Running Adaptive Hash Join ---")
    adaptive = AdaptiveHashJoin(num_workers=num_workers)
    start = time.time()
    results_adaptive, metrics_adaptive = adaptive.join(R, S)
    adaptive_time = time.time() - start
    
    if verbose:
        print(f"Runtime: {metrics_adaptive['runtime']:.3f}s")
        print(f"Load Imbalance (CV): {metrics_adaptive['load_imbalance']:.3f}")
        print(f"Tuples per worker: {metrics_adaptive['tuples_per_worker']}")
        if 'memory_per_worker' in metrics_adaptive:
            total_mem = sum(metrics_adaptive['memory_per_worker'])
            print(f"Memory usage: {total_mem / (1024*1024):.2f} MB total, "
                  f"{np.mean(metrics_adaptive['memory_per_worker']) / (1024*1024):.2f} MB avg per worker")
        print(f"Hot keys detected: {metrics_adaptive['hot_keys_detected']}")
        print(f"Skew detection overhead: {metrics_adaptive['redistribution_overhead']:.3f}s")
        print(f"Join results: {results_adaptive} tuples")
    
    # Comparison
    speedup = metrics_baseline['runtime'] / metrics_adaptive['runtime'] if metrics_adaptive['runtime'] > 0 else 0
    load_reduction = (1 - metrics_adaptive['load_imbalance']/metrics_baseline['load_imbalance'])*100 if metrics_baseline['load_imbalance'] > 0 else 0
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"SPEEDUP: {speedup:.2f}x")
        print(f"Load imbalance reduction: {load_reduction:.1f}%")
        print(f"{'='*80}")
    
    # Return results for CSV export
    baseline_memory = sum(metrics_baseline.get('memory_per_worker', [0])) / (1024*1024)
    baseline_memory_avg = np.mean(metrics_baseline.get('memory_per_worker', [0])) / (1024*1024)
    adaptive_memory = sum(metrics_adaptive.get('memory_per_worker', [0])) / (1024*1024)
    adaptive_memory_avg = np.mean(metrics_adaptive.get('memory_per_worker', [0])) / (1024*1024)
    
    return {
        'size': data_size,
        'workers': num_workers,
        'skew': skew_param,
        'skew_label': skew_label,
        'baseline_runtime': metrics_baseline['runtime'],
        'baseline_load_imbalance': metrics_baseline['load_imbalance'],
        'baseline_results': results_baseline,
        'baseline_memory_mb': baseline_memory,
        'baseline_memory_avg_mb': baseline_memory_avg,
        'adaptive_runtime': metrics_adaptive['runtime'],
        'adaptive_load_imbalance': metrics_adaptive['load_imbalance'],
        'adaptive_results': results_adaptive,
        'adaptive_memory_mb': adaptive_memory,
        'adaptive_memory_avg_mb': adaptive_memory_avg,
        'hot_keys_detected': metrics_adaptive['hot_keys_detected'],
        'redistribution_overhead': metrics_adaptive['redistribution_overhead'],
        'speedup': speedup,
        'load_reduction': load_reduction
    }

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
    parser.add_argument('--output', type=str, default=None,
                        help='Output CSV file for results (default: results_TIMESTAMP.csv)')
    
    args = parser.parse_args()
    
    print_banner()
    
    if args.full:
        # Run comprehensive experiments
        print("Running comprehensive experimental suite...")
        print("This may take several minutes...")
        
        # Define parameter ranges
        sizes = [100000, 500000, 1000000]  # Can be adjusted
        workers_list = [4, 8, 16]  # Can be adjusted
        skew_params = [0.0, 1.0, 1.5, 2.0]
        
        all_results = []
        total_experiments = len(sizes) * len(workers_list) * len(skew_params)
        experiment_num = 0
        
        for size in sizes:
            for workers in workers_list:
                for skew in skew_params:
                    experiment_num += 1
                    print(f"\n[{experiment_num}/{total_experiments}] Running experiment...")
                    result = run_single_experiment(size, workers, skew, verbose=True)
                    all_results.append(result)
        
        # Save results to CSV
        if args.output:
            csv_filename = args.output
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_filename = f"results_{timestamp}.csv"
        
        print(f"\n{'='*80}")
        print(f"Saving results to {csv_filename}...")
        
        with open(csv_filename, 'w', newline='') as csvfile:
            fieldnames = ['size', 'workers', 'skew', 'skew_label',
                         'baseline_runtime', 'baseline_load_imbalance', 'baseline_results',
                         'baseline_memory_mb', 'baseline_memory_avg_mb',
                         'adaptive_runtime', 'adaptive_load_imbalance', 'adaptive_results',
                         'adaptive_memory_mb', 'adaptive_memory_avg_mb',
                         'hot_keys_detected', 'redistribution_overhead',
                         'speedup', 'load_reduction']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)
        
        print(f"Results saved to {csv_filename}")
        print(f"{'='*80}")
        
        # Print summary table
        print("\nSUMMARY TABLE:")
        print(f"{'Size':<10} {'Workers':<10} {'Skew':<10} {'Baseline(s)':<12} {'Adaptive(s)':<12} {'Speedup':<10} {'Load Red(%)':<12}")
        print("-" * 80)
        for r in all_results:
            print(f"{r['size']:<10} {r['workers']:<10} {r['skew']:<10} "
                  f"{r['baseline_runtime']:<12.3f} {r['adaptive_runtime']:<12.3f} "
                  f"{r['speedup']:<10.2f} {r['load_reduction']:<12.1f}")
    else:
        # Run single experiment
        result = run_single_experiment(args.size, args.workers, args.skew, verbose=True)
        
        # Optionally save single result
        if args.output:
            with open(args.output, 'w', newline='') as csvfile:
                fieldnames = ['size', 'workers', 'skew', 'skew_label',
                             'baseline_runtime', 'baseline_load_imbalance', 'baseline_results',
                             'baseline_memory_mb', 'baseline_memory_avg_mb',
                             'adaptive_runtime', 'adaptive_load_imbalance', 'adaptive_results',
                             'adaptive_memory_mb', 'adaptive_memory_avg_mb',
                             'hot_keys_detected', 'redistribution_overhead',
                             'speedup', 'load_reduction']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(result)
            print(f"\nResults saved to {args.output}")

if __name__ == "__main__":
    main()
