#!/usr/bin/env python3
"""
Temporary test for 200 points - no changes to main algorithm
"""
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithm_lp_guided import msr_algorithm_lp_guided

print("=" * 70)
print("TEST: 200 points with multiple clusters")
print("=" * 70)

np.random.seed(123)
X = np.random.randn(200, 2)
X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))

print(f"\nData: 200 points in 2D space\n")

test_cases = [
    {"k": 15, "eps": 1.0, "top_n": 80},
    {"k": 25, "eps": 1.0, "top_n": 100},
]

for test_idx, params in enumerate(test_cases, 1):
    print("-" * 70)
    print(f"Test {test_idx}: k={params['k']}, eps={params['eps']}, top_n={params['top_n']}")
    print("-" * 70)
    
    result = msr_algorithm_lp_guided(
        X, 
        k=params['k'],
        eps=params['eps'],
        top_n=params['top_n'],
        verbose=True
    )
    
    print(f"\nResults:")
    print(f"  LP Value:        {result['lp_value']:.6f}")
    print(f"  Sum of Radii:    {result['sum_radii']:.6f}")
    print(f"  Number of Clusters: {len(result['clusters'])}")
    print(f"  Number of Guesses Tried: {result['n_guesses']}")
    print(f"  m (large centres): {result['m']}")
    
    # Show cluster size distribution
    cluster_sizes = [len(c['members']) for c in result['clusters']]
    print(f"\nCluster Size Distribution:")
    print(f"  Min: {min(cluster_sizes)}, Max: {max(cluster_sizes)}, Avg: {sum(cluster_sizes)/len(cluster_sizes):.1f}")
    print()

print("=" * 70)
print("Test completed!")
print("=" * 70)
