#!/usr/bin/env python3
"""
Script to prepare and verify ALFA dataset

Usage:
    python prepare_alfa_data.py
"""

import os
import numpy as np



def create_test_dataset():
    """Create a smaller test dataset for quick experiments"""

    data_dir = './ALFA'
    test_dir = './data/ALFA_test'

    print("\n" + "="*60)
    print("Creating Test Dataset")
    print("="*60)

    os.makedirs(test_dir, exist_ok=True)

    # Load full data
    X = np.load(os.path.join(data_dir, 'X_median-resampling_nine_anomalies.npy'))
    y = np.load(os.path.join(data_dir, 'y_median-resampling_nine_anomalies.npy'))
    next_data = np.load(os.path.join(data_dir, 'next_median-resampling_nine_anomalies.npy'))

    # Sample 1000 samples
    n_test = 1000
    indices = np.random.choice(len(X), n_test, replace=False)

    X_test = X[indices]
    y_test = y[indices]
    next_test = next_data[indices]

    # Save test data
    np.save(os.path.join(test_dir, 'X_median-resampling_nine_anomalies.npy'), X_test)
    np.save(os.path.join(test_dir, 'y_median-resampling_nine_anomalies.npy'), y_test)
    np.save(os.path.join(test_dir, 'next_median-resampling_nine_anomalies.npy'), next_test)

    print(f"Created test dataset with {n_test} samples in {test_dir}")


if __name__ == '__main__':
    import sys


    if '--create-test' in sys.argv:
        create_test_dataset()
