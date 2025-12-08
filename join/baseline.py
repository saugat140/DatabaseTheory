# join/baseline.py - Baseline Parallel Hash Join Implementation

import multiprocessing as mp
import time
from collections import defaultdict
import numpy as np

def _build_hash_table(relation_partition, join_key_col=0):
    """Build hash table for a partition (module-level for multiprocessing)"""
    hash_table = defaultdict(list)
    for tuple_data in relation_partition:
        key = tuple_data[join_key_col]  # Extract join key (first column)
        hash_table[key].append(tuple_data)
    return hash_table

def _probe_and_join_worker(args):
    """Worker function: build + probe for one partition (module-level for multiprocessing)"""
    worker_id, r_partition, s_partition = args
    
    # Build phase: create hash table from R partition
    hash_table = _build_hash_table(r_partition)
    
    # Probe phase: probe with S partition
    results = []
    for s_tuple in s_partition:
        key = s_tuple[0]  # Extract join key (first column)
        if key in hash_table:
            for r_tuple in hash_table[key]:
                results.append((r_tuple, s_tuple))
    
    return worker_id, len(r_partition) + len(s_partition), len(results)

class BaselineHashJoin:
    """
    Baseline parallel hash join based on DeWitt et al. (1992)
    Uses static hash-based partitioning
    """
    
    def __init__(self, num_workers=4):
        self.num_workers = num_workers
        self.metrics = {
            'runtime': 0,
            'tuples_per_worker': [],
            'load_imbalance': 0,
            'memory_per_worker': []  # Memory usage per worker (bytes)
        }
    
    def hash_partition(self, relation, join_key_col=0):
        """Partition relation by hash(key) % num_workers"""
        partitions = [[] for _ in range(self.num_workers)]
        
        for tuple_data in relation:
            key = tuple_data[join_key_col]
            worker_id = hash(key) % self.num_workers
            partitions[worker_id].append(tuple_data)
        
        return partitions
    
    
    def join(self, relation_R, relation_S):
        """Execute parallel hash join"""
        start_time = time.time()
        
        # Partition both relations
        print("Partitioning relations...", flush=True)
        R_partitions = self.hash_partition(relation_R)
        S_partitions = self.hash_partition(relation_S)
        print(f"Partitioned into {self.num_workers} partitions", flush=True)
        
        # Create work items for each worker
        work_items = [
            (i, R_partitions[i], S_partitions[i]) 
            for i in range(self.num_workers)
        ]
        
        # Execute join in parallel
        # On Windows, use initializer to avoid import issues
        print("Starting multiprocessing pool...", flush=True)
        try:
            with mp.Pool(self.num_workers) as pool:
                print("Pool created, mapping work items...", flush=True)
                results = pool.map(_probe_and_join_worker, work_items)
                print("Work completed, collecting results...", flush=True)
        except KeyboardInterrupt:
            if 'pool' in locals():
                pool.terminate()
                pool.join()
            raise
        except Exception as e:
            print(f"Error in multiprocessing: {e}", flush=True)
            import traceback
            traceback.print_exc()
            raise
        
        # Collect metrics
        self.metrics['runtime'] = time.time() - start_time
        self.metrics['tuples_per_worker'] = [r[1] for r in results]  # Extract tuple count
        
        # Calculate memory usage per worker (approximate)
        import sys
        self.metrics['memory_per_worker'] = [
            sys.getsizeof(R_partitions[i]) + sys.getsizeof(S_partitions[i])
            for i in range(self.num_workers)
        ]
        
        # Calculate load imbalance (coefficient of variation)
        tuples = self.metrics['tuples_per_worker']
        mean_load = np.mean(tuples)
        std_load = np.std(tuples)
        self.metrics['load_imbalance'] = std_load / mean_load if mean_load > 0 else 0
        
        # Combine results
        total_results = sum(r[2] for r in results)  # Extract result count
        return total_results, self.metrics
