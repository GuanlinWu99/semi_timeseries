# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import os
import numpy as np
from .datasetbase import BasicDataset
from semilearn.datasets.utils import split_ssl_data


def get_alfa(args, alg, name, num_labels, num_classes, data_dir='./data', include_lb_to_ulb=True):
    """
    Load ALFA time series dataset

    Args:
        args: arguments
        alg: algorithm name
        name: dataset name
        num_labels: number of labeled samples
        num_classes: number of classes
        data_dir: data directory
        include_lb_to_ulb: whether to include labeled data in unlabeled set

    Returns:
        Labeled and unlabeled datasets and evaluation dataset
    """

    data_dir = os.path.join(data_dir, 'ALFA')

    # Load data
    print(f"Loading ALFA dataset from {data_dir}")
    X = np.load(os.path.join(data_dir, 'X_median-resampling_nine_anomalies.npy')).astype(np.float32)
    y = np.load(os.path.join(data_dir, 'y_median-resampling_nine_anomalies.npy')).astype(np.int64)
    # next_data = np.load(os.path.join(data_dir, 'next_median-resampling_nine_anomalies.npy'))

    # Remap labels
    unique_labels = np.unique(y)
    label_map = {old: new for new, old in enumerate(unique_labels)}
    y = np.array([label_map[label] for label in y])
    print(f"Label mapping: {label_map}")

    print(f"Data shape: {X.shape}, Labels shape: {y.shape}")
    print(f"Number of classes: {len(np.unique(y))}")

    # Split train and test
    n_samples = len(X)
    indices = np.arange(n_samples)
    np.random.seed(args.seed)
    np.random.shuffle(indices)

    split_idx = int(0.8 * n_samples)
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]

    train_data = X[train_idx]
    train_targets = y[train_idx]
    test_data = X[test_idx]
    test_targets = y[test_idx]

    print(f"Train samples: {len(train_data)}, Test samples: {len(test_data)}")

    # Split training data into labeled and unlabeled
    lb_data, lb_targets, ulb_data, ulb_targets = split_ssl_data(
        args,
        train_data,
        train_targets,
        num_classes,
        lb_num_labels=num_labels,
        ulb_num_labels=args.ulb_num_labels,
        lb_imbalance_ratio=args.lb_imb_ratio,
        ulb_imbalance_ratio=args.ulb_imb_ratio,
        include_lb_to_ulb=include_lb_to_ulb
    )

    # Print class distribution
    lb_count = [0 for _ in range(num_classes)]
    ulb_count = [0 for _ in range(num_classes)]
    for c in lb_targets:
        lb_count[c] += 1
    for c in ulb_targets:
        ulb_count[c] += 1
    print("Labeled count: {}".format(lb_count))
    print("Unlabeled count: {}".format(ulb_count))

    if alg == 'fullysupervised':
        lb_data = train_data
        lb_targets = train_targets

    # Create datasets
    lb_dset = BasicDataset(
        alg=alg,
        data=lb_data,
        targets=lb_targets,
        num_classes=num_classes,
        is_ulb=False,
        weak_aug_sigma=0.01,
        strong_aug_sigma=0.05
    )

    ulb_dset = BasicDataset(
        alg=alg,
        data=ulb_data,
        targets=ulb_targets,
        num_classes=num_classes,
        is_ulb=True,
        weak_aug_sigma=0.01,
        strong_aug_sigma=0.05
    )

    eval_dset = BasicDataset(
        alg=alg,
        data=test_data,
        targets=test_targets,
        num_classes=num_classes,
        is_ulb=False,
        weak_aug_sigma=0.0, 
        strong_aug_sigma=0.0
    )

    return lb_dset, ulb_dset, eval_dset
