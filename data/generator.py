# data/generator.py - Synthetic Data Generation

import numpy as np
from scipy.stats import zipf

class DataGenerator:
    """Generate synthetic relations with uniform or skewed distributions"""
    
    def __init__(self, seed=42):
        np.random.seed(seed)
    
    def generate_uniform(self, num_tuples, key_range=100000, num_attributes=3):
        """Generate relation with uniform key distribution"""
        keys = np.random.randint(0, key_range, size=num_tuples)
        
        # Add additional attributes
        relation = []
        for i in range(num_tuples):
            tuple_data = [keys[i]] + [np.random.randint(0, 1000) 
                                       for _ in range(num_attributes - 1)]
            relation.append(tuple_data)
        
        return relation
    
    def generate_zipf(self, num_tuples, zipf_param=1.5, key_range=100000, 
                      num_attributes=3):
        """
        Generate relation with Zipf-distributed keys
        zipf_param: skew parameter (higher = more skewed, must be > 1)
        """
        # scipy zipf requires parameter > 1
        # For param <= 1, use uniform distribution (no skew)
        if zipf_param <= 1.0:
            return self.generate_uniform(num_tuples, key_range, num_attributes)
        
        # Generate Zipf distribution using scipy (requires a > 1)
        keys = zipf.rvs(zipf_param, size=num_tuples)
        # Map to key range
        keys = keys % key_range
        
        relation = []
        for i in range(num_tuples):
            tuple_data = [int(keys[i])] + [np.random.randint(0, 1000) 
                                            for _ in range(num_attributes - 1)]
            relation.append(tuple_data)
        
        return relation
    
    def get_skew_statistics(self, relation):
        """Compute statistics about key distribution"""
        keys = [t[0] for t in relation]  # Extract join key (first column)
        unique_keys = len(set(keys))
        
        # Find most frequent key
        from collections import Counter
        key_counts = Counter(keys)
        most_common = key_counts.most_common(10)
        
        return {
            'total_tuples': len(relation),
            'unique_keys': unique_keys,
            'top_10_keys': most_common,
            'max_frequency': most_common[0][1] if most_common else 0
        }
