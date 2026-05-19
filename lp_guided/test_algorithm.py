#!/usr/bin/env python3
"""
Test script to run the LP-guided MSR algorithm with sample data.
"""
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithm_lp_guided import msr_algorithm_lp_guided

# Generate sample data
np.random.seed(42)
n_points = 30
n_dim = 2
X = np.random.randn(n_points, n_dim)

# Normalize to [0, 1]
X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))

print("=" * 70)
print("LP-Guided MSR Algorithm Test")
print("=" * 70)
print(f"\nData: {n_points} points in {n_dim}D space")
print(f"Data range: X ∈ [0, 1]^{n_dim}")
print(f"Sample points (first 5):\n{X[:5]}\n")

# Run the algorithm with different parameters
test_cases = [
    {"k": 5, "eps": 1.0, "top_n": 30},
    {"k": 5, "eps": 0.5, "top_n": 40},
    {"k": 8, "eps": 1.0, "top_n": 30},
]

# Large instance with 500 points
print("\n" + "=" * 70)
print("LARGE INSTANCE TEST: 500 points with many clusters")
print("=" * 70)

np.random.seed(123)
X_large = np.random.randn(500, 2)
X_large = (X_large - X_large.min(axis=0)) / (X_large.max(axis=0) - X_large.min(axis=0))

print(f"Data: 500 points in 2D space\n")

large_test_cases = [
    {"k": 20, "eps": 1.0, "top_n": 80},
    {"k": 35, "eps": 1.0, "top_n": 120},
]

for test_idx, params in enumerate(large_test_cases, 1):
    print("-" * 70)
    print(f"Large Test {test_idx}: k={params['k']}, eps={params['eps']}, top_n={params['top_n']}")
    print("-" * 70)
    
    result = msr_algorithm_lp_guided(
        X_large, 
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
    print(f"  Cluster sizes: {sorted(cluster_sizes, reverse=True)[:10]}...")
    print()

for test_idx, params in enumerate(test_cases, 1):
    print("-" * 70)
    print(f"Test Case {test_idx}: k={params['k']}, eps={params['eps']}, top_n={params['top_n']}")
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
    
    print(f"\nCluster Details:")
    for i, cluster in enumerate(result['clusters']):
        print(f"  Cluster {i+1}:")
        print(f"    Center: point {cluster['center_idx']}")
        print(f"    Center coords: {cluster['center_xy']}")
        print(f"    Radius: {cluster['radius']:.6f}")
        print(f"    Members: {cluster['members']}")
    
    print()

print("=" * 70)
print("Test completed successfully!")
print("=" * 70)
