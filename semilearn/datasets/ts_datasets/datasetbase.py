# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import torch
import numpy as np
import random
from torch.utils.data import Dataset
from semilearn.datasets.utils import get_onehot


class TimeSeriesTransforms:
    """
    Data augmentation for time series data
    Supports: jittering, scaling, time warping, etc.
    """
    def __init__(self, sigma=0.05, aug_type='jitter'):
        self.sigma = sigma
        self.aug_type = aug_type

    def jitter(self, x):
        """Add random jitter/noise to the time series"""
        noise = np.random.normal(loc=0., scale=self.sigma, size=x.shape).astype(np.float32)
        return x + noise

    def scale(self, x):
        """Scale the time series by a random factor"""
        factor = np.random.normal(loc=1.0, scale=self.sigma, size=(x.shape[0], 1)).astype(np.float32)
        return x * factor

    def magnitude_warp(self, x):
        """Apply magnitude warping"""
        sigma = self.sigma
        knot = 4
        from scipy.interpolate import CubicSpline
        orig_steps = np.arange(x.shape[0])

        random_warps = np.random.normal(loc=1.0, scale=sigma, size=(knot+2,)).astype(np.float32)
        warp_steps = np.linspace(0, x.shape[0]-1., num=knot+2)

        warper = CubicSpline(warp_steps, random_warps)(orig_steps).astype(np.float32)
        warped = x * warper[:, np.newaxis]
        return warped

    def time_warp(self, x):
        """Apply time warping"""
        from scipy.interpolate import CubicSpline
        orig_steps = np.arange(x.shape[0])

        # Create random warping curve
        random_warps = np.random.normal(loc=1.0, scale=self.sigma, size=(4,)).astype(np.float32)
        warp_steps = np.linspace(0, x.shape[0]-1., num=4)

        # Create time warping function
        time_warp = CubicSpline(warp_steps, warp_steps * random_warps)(orig_steps)
        time_warp = np.clip(time_warp, 0, x.shape[0]-1)

        # Interpolate
        warped = np.zeros_like(x, dtype=np.float32)
        for i in range(x.shape[1]):
            warped[:, i] = np.interp(orig_steps, time_warp, x[:, i])
        return warped

    def __call__(self, x):
        """Apply transformation based on aug_type"""
        if self.aug_type == 'jitter':
            return self.jitter(x)
        elif self.aug_type == 'scale':
            return self.scale(x)
        elif self.aug_type == 'combined':
            # Randomly apply multiple augmentations
            aug_funcs = [self.jitter, self.scale]
            func = random.choice(aug_funcs)
            return func(x)
        else:
            return x


class BasicDataset(Dataset):
    """
    BasicDataset for time series data
    Returns sequences and labels for semi-supervised learning
    Supports weak and strong augmentation for FixMatch-style algorithms
    """
    def __init__(self,
                 alg,
                 data,
                 targets=None,
                 num_classes=None,
                 is_ulb=False,
                 onehot=False,
                 weak_aug_sigma=0.01,
                 strong_aug_sigma=0.05,
                 *args,
                 **kwargs):
        """
        Args:
            alg: algorithm name
            data: x_data, shape (N, seq_len, n_features)
            targets: y_data (if not exist, None)
            num_classes: number of label classes
            is_ulb: whether this is unlabeled data
            onehot: If True, label is converted into onehot vector
            weak_aug_sigma: sigma for weak augmentation
            strong_aug_sigma: sigma for strong augmentation
        """
        super(BasicDataset, self).__init__()
        self.alg = alg
        self.data = data
        self.targets = targets
        self.num_classes = num_classes
        self.is_ulb = is_ulb
        self.onehot = onehot

        # Define weak and strong augmentations
        self.weak_transform = TimeSeriesTransforms(sigma=weak_aug_sigma, aug_type='jitter')
        self.strong_transform = TimeSeriesTransforms(sigma=strong_aug_sigma, aug_type='combined')

    def __getitem__(self, idx):
        """
        Return augmented data based on algorithm requirements
        """
        # Get data
        x = self.data[idx].astype(np.float32)

        # Get target
        if self.targets is None:
            target = None
        else:
            target_ = self.targets[idx]
            target = target_ if not self.onehot else get_onehot(self.num_classes, target_)

        # Convert to tensor
        x_tensor = torch.from_numpy(x)

        if not self.is_ulb:
            # Labeled data: apply weak augmentation
            x_w = torch.from_numpy(self.weak_transform(x))
            return {'idx_lb': idx, 'x_lb': x_w, 'y_lb': target}
        else:
            # Unlabeled data: return based on algorithm
            if self.alg == 'fullysupervised' or self.alg == 'supervised':
                return {'idx_ulb': idx}
            elif self.alg == 'pseudolabel' or self.alg == 'vat':
                x_w = torch.from_numpy(self.weak_transform(x))
                return {'idx_ulb': idx, 'x_ulb_w': x_w}
            elif self.alg == 'pimodel' or self.alg == 'meanteacher' or self.alg == 'mixmatch':
                x_w = torch.from_numpy(self.weak_transform(x))
                x_s = torch.from_numpy(self.weak_transform(x))  # Another weak augmentation
                return {'idx_ulb': idx, 'x_ulb_w': x_w, 'x_ulb_s': x_s}
            elif self.alg == 'remixmatch':
                x_w = torch.from_numpy(self.weak_transform(x))
                x_s1 = torch.from_numpy(self.strong_transform(x))
                x_s2 = torch.from_numpy(self.strong_transform(x))
                # For remixmatch, we might need rotation - skip for time series
                return {'idx_ulb': idx, 'x_ulb_w': x_w, 'x_ulb_s_0': x_s1, 'x_ulb_s_1': x_s2}
            elif self.alg == 'comatch':
                x_w = torch.from_numpy(self.weak_transform(x))
                x_s1 = torch.from_numpy(self.strong_transform(x))
                x_s2 = torch.from_numpy(self.strong_transform(x))
                return {'idx_ulb': idx, 'x_ulb_w': x_w, 'x_ulb_s_0': x_s1, 'x_ulb_s_1': x_s2}
            else:
                # Default: weak + strong augmentation (FixMatch, FlexMatch, etc.)
                x_w = torch.from_numpy(self.weak_transform(x))
                x_s = torch.from_numpy(self.strong_transform(x))
                return {'idx_ulb': idx, 'x_ulb_w': x_w, 'x_ulb_s': x_s}

    def __len__(self):
        return len(self.data)
