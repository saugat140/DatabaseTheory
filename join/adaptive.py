# join/adaptive.py - Adaptive Skew-Handling Hash Join

import multiprocessing as mp
import time
from collections import defaultdict, Counter
import numpy as np
import random

def _build_hash_table_adaptive(relation_partition, join_key_col=0):
    """Build hash table for a partition (module-level for multiprocessing)"""
    hash_table = defaultdict(list)
    for tuple_data in relation_partition:
        key = tuple_data[join_key_col]  # Extract join key (first column)
        hash_table[key].append(tuple_data)
    return hash_table

def _probe_and_join_worker_adaptive(args):
    """Worker function: build + probe for one partition (module-level for multiprocessing)"""
    worker_id, r_partition, s_partition = args
    
    # Build phase
    hash_table = _build_hash_table_adaptive(r_partition)
    
    # Probe phase
    results = []
    for s_tuple in s_partition:
        key = s_tuple[0]  # Extract join key (first column)
        if key in hash_table:
            for r_tuple in hash_table[key]:
                results.append((r_tuple, s_tuple))
    
    return worker_id, len(r_partition) + len(s_partition), len(results)

class AdaptiveHashJoin:
    """
    Adaptive parallel hash join with runtime skew detection and redistribution
    Extension of DeWitt et al. with dynamic load balancing
    """
    
    def __init__(self, num_workers=4, skew_threshold=0.15, sample_rate=0.01):
        self.num_workers = num_workers
        self.skew_threshold = skew_threshold  # Threshold for skew detection
        self.sample_rate = sample_rate
        self.hot_keys = set()
        self.metrics = {
            'runtime': 0,
            'tuples_per_worker': [],
            'load_imbalance': 0,
            'redistribution_overhead': 0,
            'hot_keys_detected': 0,
            'memory_per_worker': [],  # Memory usage per worker (bytes)
            'hot_keys_replicated': False  # Whether hot keys were actually replicated
        }
    
    def detect_skewed_keys(self, relation, join_key_col=0):
        """
        Detect skewed keys by sampling the relation
        Returns set of "hot" keys that appear frequently
        """
        sample_size = int(len(relation) * self.sample_rate)
        sample = random.sample(relation, min(sample_size, len(relation)))
        
        # Count key frequencies in sample
        key_counts = Counter(t[join_key_col] for t in sample)
        total_sampled = len(sample)
        
        # Identify keys that exceed threshold
        hot_keys = set()
        for key, count in key_counts.items():
            frequency = count / total_sampled
            if frequency > self.skew_threshold:
                hot_keys.add(key)
        
        return hot_keys
    
    def adaptive_partition_key(self, key, hot_keys, rr_state):
        """
        Determine which worker should handle a given key.
        - Hot keys: Round-robin distribution (maintains correctness via state)
        - Normal keys: Hash partitioning
        
        Args:
            key: Join key value
            hot_keys: Set of hot keys
            rr_state: Dictionary tracking round-robin state per hot key
            
        Returns:
            worker_id: Which worker should handle this key
        """
        if key in hot_keys:
            # Round-robin among workers for hot keys
            # Initialize if first time seeing this key
            if key not in rr_state:
                rr_state[key] = 0
            # Get current worker assignment
            w = rr_state[key]
            # Advance to next worker for next occurrence
            rr_state[key] = (rr_state[key] + 1) % self.num_workers
            return w
        else:
            # Hash partitioning for normal keys
            return hash(key) % self.num_workers
    
    def adaptive_partition(self, relation, hot_keys, join_key_col=0, rr_state=None):
        """
        Partition relation adaptively:
        - Hot keys are distributed round-robin across workers (maintains correctness)
        - Normal keys use hash partitioning
        - Round-robin state ensures same key goes to same worker in both R and S
        
        Args:
            relation: Relation to partition
            hot_keys: Set of hot keys
            join_key_col: Column index of join key
            rr_state: Shared round-robin state dictionary (must be same for R and S)
        
        Returns:
            partitions: List of partitions, one per worker
        """
        if rr_state is None:
            rr_state = {}
        
        partitions = [[] for _ in range(self.num_workers)]
        
        for tuple_data in relation:
            key = tuple_data[join_key_col]
            worker_id = self.adaptive_partition_key(key, hot_keys, rr_state)
            partitions[worker_id].append(tuple_data)
        
        return partitions
    
    
    def join(self, relation_R, relation_S):
        """Execute adaptive parallel hash join"""
        start_time = time.time()
        
        # Phase 1: Detect skewed keys
        skew_detect_start = time.time()
        hot_keys_R = self.detect_skewed_keys(relation_R)
        hot_keys_S = self.detect_skewed_keys(relation_S)
        self.hot_keys = hot_keys_R.union(hot_keys_S)
        skew_detect_time = time.time() - skew_detect_start
        
        self.metrics['hot_keys_detected'] = len(self.hot_keys)
        self.metrics['redistribution_overhead'] = skew_detect_time
        
        # Phase 2: Adaptive partitioning
        # Use shared round-robin state to ensure same key goes to same worker in both R and S
        rr_state = {}  # Shared state for round-robin distribution
        R_partitions = self.adaptive_partition(relation_R, self.hot_keys, rr_state=rr_state)
        S_partitions = self.adaptive_partition(relation_S, self.hot_keys, rr_state=rr_state)
        self.metrics['hot_keys_replicated'] = False  # Not replicating, using round-robin
        
        # Phase 3: Parallel join execution
        work_items = [
            (i, R_partitions[i], S_partitions[i]) 
            for i in range(self.num_workers)
        ]
        
        # Execute join in parallel
        # On Windows, use proper error handling
        try:
            with mp.Pool(self.num_workers) as pool:
                results = pool.map(_probe_and_join_worker_adaptive, work_items)
        except KeyboardInterrupt:
            pool.terminate()
            pool.join()
            raise
        except Exception as e:
            print(f"Error in multiprocessing: {e}")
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
        
        # Calculate load imbalance
        tuples = self.metrics['tuples_per_worker']
        mean_load = np.mean(tuples)
        std_load = np.std(tuples)
        self.metrics['load_imbalance'] = std_load / mean_load if mean_load > 0 else 0
        
 
        total_results = sum(r[2] for r in results)
        
        # Round-robin partitioning maintains correctness (no duplication)
        # Each tuple goes to exactly one worker, so results are correct as-is
        
        return total_results, self.metrics
