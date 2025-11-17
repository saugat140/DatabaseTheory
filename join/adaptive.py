# join/adaptive.py - Adaptive Skew-Handling Hash Join

import multiprocessing as mp
import time
from collections import defaultdict, Counter
import numpy as np
import random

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
            'hot_keys_detected': 0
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
    
    def adaptive_partition(self, relation, hot_keys, join_key_col=0):
        """
        Partition relation adaptively:
        - Hot keys are distributed round-robin across workers
        - Normal keys use hash partitioning
        """
        partitions = [[] for _ in range(self.num_workers)]
        hot_key_counter = 0
        
        for tuple_data in relation:
            key = tuple_data[join_key_col]
            
            if key in hot_keys:
                # Distribute hot keys round-robin to balance load
                worker_id = hot_key_counter % self.num_workers
                hot_key_counter += 1
            else:
                # Use hash partitioning for normal keys
                worker_id = hash(key) % self.num_workers
            
            partitions[worker_id].append(tuple_data)
        
        return partitions
    
    def build_hash_table(self, relation_partition):
        """Build hash table for a partition"""
        hash_table = defaultdict(list)
        for tuple_data in relation_partition:
            key = tuple_data
            hash_table[key].append(tuple_data)
        return hash_table
    
    def probe_and_join(self, args):
        """Worker function: build + probe for one partition"""
        worker_id, r_partition, s_partition = args
        
        # Build phase
        hash_table = self.build_hash_table(r_partition)
        
        # Probe phase
        results = []
        for s_tuple in s_partition:
            key = s_tuple
            if key in hash_table:
                for r_tuple in hash_table[key]:
                    results.append((r_tuple, s_tuple))
        
        return worker_id, len(r_partition) + len(s_partition), len(results)
    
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
        R_partitions = self.adaptive_partition(relation_R, self.hot_keys)
        S_partitions = self.adaptive_partition(relation_S, self.hot_keys)
        
        # Phase 3: Parallel join execution
        work_items = [
            (i, R_partitions[i], S_partitions[i]) 
            for i in range(self.num_workers)
        ]
        
        with mp.Pool(self.num_workers) as pool:
            results = pool.map(self.probe_and_join, work_items)
        
        # Collect metrics
        self.metrics['runtime'] = time.time() - start_time
        self.metrics['tuples_per_worker'] = [r for r in results]
        
        # Calculate load imbalance
        tuples = self.metrics['tuples_per_worker']
        mean_load = np.mean(tuples)
        std_load = np.std(tuples)
        self.metrics['load_imbalance'] = std_load / mean_load if mean_load > 0 else 0
        
        total_results = sum(r for r in results)
        return total_results, self.metrics
