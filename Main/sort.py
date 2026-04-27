# -*- coding: utf-8 -*-
import os
import json
import random
import numpy as np
from Main.utils import write_post, dataset_makedirs


def sort_dataset(label_source_path, label_dataset_path, k_shot=10000, split='622', seed=1234, fold_id=None):
    """Split dataset into train/val/test sets.

    Args:
        label_source_path: Path to source JSON files
        label_dataset_path: Path to save split datasets
        k_shot: Number of samples per class for training (max)
        split: Split ratio ('622' = 60/20/20, '721' = 70/20/10, '802' = 80/0/20 or 5-fold CV)
        seed: Random seed for shuffling (default: 1234)
        fold_id: Fold index for 5-fold CV (0-4), only used when split='802'
    """
    train_path, val_path, test_path = dataset_makedirs(label_dataset_path)

    label_file_paths = []
    for filename in os.listdir(label_source_path):
        label_file_paths.append(os.path.join(label_source_path, filename))

    all_post = []
    for filepath in label_file_paths:
        post = json.load(open(filepath, 'r', encoding='utf-8'))
        all_post.append((post['source']['tweet id'], post))

    random.seed(seed)
    random.shuffle(all_post)

    # Check if multi-class (4 classes) or binary
    multi_class = False
    for post in all_post:
        if post[1]['source']['label'] == 2 or post[1]['source']['label'] == 3:
            multi_class = True
            break

    if split == '802' and fold_id is not None:
        # 5-fold cross validation mode
        n_samples = len(all_post)
        fold_size = n_samples // 5

        # Determine fold boundaries
        folds = []
        for i in range(5):
            start = i * fold_size
            end = (i + 1) * fold_size if i < 4 else n_samples
            folds.append(all_post[start:end])

        # Use fold_id as test fold, next fold as validation (minimal), rest as training
        test_post = folds[fold_id]
        val_post = folds[(fold_id + 1) % 5][-1:]  # Minimal val set (1 sample)
        train_post = []
        for i in range(5):
            if i != fold_id and i != (fold_id + 1) % 5:
                train_post.extend(folds[i])
            elif i == (fold_id + 1) % 5:
                train_post.extend(folds[i][:-1])  # All but last sample

        # Balance training set by class (k_shot per class)
        if k_shot < len(train_post):
            balanced_train = []
            num0 = num1 = num2 = num3 = 0
            random.shuffle(train_post)
            for post in train_post:
                label = post[1]['source']['label']
                if label == 0 and num0 < k_shot:
                    balanced_train.append(post)
                    num0 += 1
                elif label == 1 and num1 < k_shot:
                    balanced_train.append(post)
                    num1 += 1
                elif multi_class and label == 2 and num2 < k_shot:
                    balanced_train.append(post)
                    num2 += 1
                elif multi_class and label == 3 and num3 < k_shot:
                    balanced_train.append(post)
                    num3 += 1

                if multi_class:
                    if num0 >= k_shot and num1 >= k_shot and num2 >= k_shot and num3 >= k_shot:
                        break
                else:
                    if num0 >= k_shot and num1 >= k_shot:
                        break
            train_post = balanced_train

    else:
        # Original split logic
        if split == '622':
            train_split = 0.6
            test_split = 0.8
        elif split == '721':
            train_split = 0.7
            test_split = 0.9
        elif split == '802':
            train_split = 0.8
            test_split = 0.8

        # Select k_shot samples per class for training
        train_post = []
        num0 = num1 = num2 = num3 = 0
        for post in all_post[:int(len(all_post) * train_split)]:
            if post[1]['source']['label'] == 0 and num0 < k_shot:
                train_post.append(post)
                num0 += 1
            if post[1]['source']['label'] == 1 and num1 < k_shot:
                train_post.append(post)
                num1 += 1
            if multi_class:
                if post[1]['source']['label'] == 2 and num2 < k_shot:
                    train_post.append(post)
                    num2 += 1
                if post[1]['source']['label'] == 3 and num3 < k_shot:
                    train_post.append(post)
                    num3 += 1
                if num0 == k_shot and num1 == k_shot and num2 == k_shot and num3 == k_shot:
                    break
            else:
                if num0 == k_shot and num1 == k_shot:
                    break

        # Split val and test
        if split == '622':
            val_post = all_post[int(len(all_post) * train_split):int(len(all_post) * test_split)]
            test_post = all_post[int(len(all_post) * test_split):]
        elif split == '721':
            val_post = all_post[int(len(all_post) * train_split):int(len(all_post) * test_split)]
            test_post = all_post[int(len(all_post) * test_split):]
        elif split == '802':
            val_post = all_post[-1:]  # Minimal val set for ReduceLROnPlateau
            test_post = all_post[int(len(all_post) * test_split):]

    write_post(train_post, train_path)
    write_post(val_post, val_path)
    write_post(test_post, test_path)

    print(f"Dataset split: train={len(train_post)}, val={len(val_post)}, test={len(test_post)}")


def get_fold_info(n_samples, n_folds=5):
    """Get fold size information for 5-fold cross validation."""
    fold_size = n_samples // n_folds
    remainder = n_samples % n_folds

    fold_sizes = []
    for i in range(n_folds):
        size = fold_size + (1 if i < remainder else 0)
        fold_sizes.append(size)

    return fold_sizes
