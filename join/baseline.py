# join/baseline.py - Baseline Parallel Hash Join Implementation

import multiprocessing as mp
import time
from collections import defaultdict
import numpy as np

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
            'load_imbalance': 0
        }
    
    def hash_partition(self, relation, join_key_col=0):
        """Partition relation by hash(key) % num_workers"""
        partitions = [[] for _ in range(self.num_workers)]
        
        for tuple_data in relation:
            key = tuple_data[join_key_col]
            worker_id = hash(key) % self.num_workers
            partitions[worker_id].append(tuple_data)
        
        return partitions
    
    def build_hash_table(self, relation_partition):
        """Build hash table for a partition"""
        hash_table = defaultdict(list)
        for tuple_data in relation_partition:
            key = tuple_data  # Assume first column is join key
            hash_table[key].append(tuple_data)
        return hash_table
    
    def probe_and_join(self, args):
        """Worker function: build + probe for one partition"""
        worker_id, r_partition, s_partition = args
        
        # Build phase: create hash table from R partition
        hash_table = self.build_hash_table(r_partition)
        
        # Probe phase: probe with S partition
        results = []
        for s_tuple in s_partition:
            key = s_tuple
            if key in hash_table:
                for r_tuple in hash_table[key]:
                    results.append((r_tuple, s_tuple))
        
        return worker_id, len(r_partition) + len(s_partition), len(results)
    
    def join(self, relation_R, relation_S):
        """Execute parallel hash join"""
        start_time = time.time()
        
        # Partition both relations
        R_partitions = self.hash_partition(relation_R)
        S_partitions = self.hash_partition(relation_S)
        
        # Create work items for each worker
        work_items = [
            (i, R_partitions[i], S_partitions[i]) 
            for i in range(self.num_workers)
        ]
        
        # Execute join in parallel
        with mp.Pool(self.num_workers) as pool:
            results = pool.map(self.probe_and_join, work_items)
        
        # Collect metrics
        self.metrics['runtime'] = time.time() - start_time
        self.metrics['tuples_per_worker'] = [r for r in results]
        
        # Calculate load imbalance (coefficient of variation)
        tuples = self.metrics['tuples_per_worker']
        mean_load = np.mean(tuples)
        std_load = np.std(tuples)
        self.metrics['load_imbalance'] = std_load / mean_load if mean_load > 0 else 0
        
        # Combine results
        total_results = sum(r for r in results)
        return total_results, self.metrics
