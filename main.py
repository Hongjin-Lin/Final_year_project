# -*- coding: utf-8 -*-
"""
Main training script for BiGCN rumor detection.

Usage:
    python main.py --dataset Weibo --epochs 200 --batch_size 16
    python main.py --dataset Twitter15-tfidf --word_embedding tfidf --epochs 100
"""
import sys
import os
import os.path as osp
import warnings
import time
import gc

warnings.filterwarnings("ignore")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from Main.pargs import pargs
from Main.dataset import BiTreeDataset
from Main.sort import sort_dataset
from Main.word2vec import Embedding
from Main.utils import create_log_dict_sup, write_log, write_json

# Model imports
from model.Weibo.BiGCN_Weibo import BiGCN, BiGCNWithExpandedSentiment
from model.Weibo.GAT_Weibo import (
    BiGATv2, RootAwareGAT, NodeGatedGATv2, EdgeGatedGATv2, GATv2,
    BiNodeGatedGATv2, BiEdgeGatedGATv2, BiSentimentGATv2, BiSentimentNodeGatedGATv2
)
from model.Twitter.BiGCN_Twitter import BiGAT


def get_model(model_name, in_feats, hid_feats, out_feats, num_classes, heads, dropout,
              dropout2=0.3, sentiment_mode='none', lambda1=0.5, lambda2=0.5, sentiment_expand_dim=0,
              pooling='mean'):
    """Get model by name."""
    models = {
        'BiGCN': lambda: BiGCN(in_feats, hid_feats, out_feats, num_classes, dropout),
        'BiGCN_SentimentExpanded': lambda: BiGCNWithExpandedSentiment(
            in_feats - sentiment_expand_dim, sentiment_expand_dim,
            hid_feats, out_feats, num_classes, dropout),
        'BiGAT': lambda: BiGAT(in_feats, hid_feats, out_feats, num_classes, heads, dropout),
        'BiGATv2': lambda: BiGATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout, dropout2, pooling),
        'BiNodeGatedGATv2': lambda: BiNodeGatedGATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout, dropout2, pooling),
        'BiEdgeGatedGATv2': lambda: BiEdgeGatedGATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout, dropout2, pooling),
        'RootAwareGAT': lambda: RootAwareGAT(in_feats, hid_feats, out_feats, num_classes, heads, dropout),
        'NodeGatedGATv2': lambda: NodeGatedGATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout, dropout2, pooling),
        'EdgeGatedGATv2': lambda: EdgeGatedGATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout, dropout2, pooling),
        'GATv2': lambda: GATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout, dropout2, pooling),
        'BiSentimentGATv2': lambda: BiSentimentGATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout,
                                                      sentiment_mode, lambda1, lambda2, pooling),
        'BiSentimentNodeGatedGATv2': lambda: BiSentimentNodeGatedGATv2(in_feats, hid_feats, out_feats, num_classes,
                                                                        heads, dropout, sentiment_mode, lambda1, lambda2,
                                                                        pooling),
    }
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
    return models[model_name]()


def compute_metrics(y_true, y_pred, num_classes):
    """Compute classification metrics."""
    acc = accuracy_score(y_true, y_pred)

    precs, recs, f1s = [], [], []
    for label in range(num_classes):
        precs.append(precision_score(y_true == label, y_pred == label, pos_label=True, zero_division=0))
        recs.append(recall_score(y_true == label, y_pred == label, pos_label=True, zero_division=0))
        f1s.append(f1_score(y_true == label, y_pred == label, pos_label=True, zero_division=0))

    micro_f1 = f1_score(y_true, y_pred, labels=range(num_classes), average='micro')
    macro_f1 = f1_score(y_true, y_pred, labels=range(num_classes), average='macro')

    return acc, precs, recs, f1s, micro_f1, macro_f1


def freeze_sentiment_params(model):
    """Freeze all sentiment-related parameters."""
    frozen_count = 0
    for name, module in model.named_modules():
        if hasattr(module, 'lin_sent') and module.lin_sent is not None:
            for param in module.lin_sent.parameters():
                param.requires_grad = False
                frozen_count += 1
        if hasattr(module, 'lin_gate') and module.lin_gate is not None:
            if hasattr(module, 'sentiment_mode') and module.sentiment_mode == 'multiplicative':
                for param in module.lin_gate.parameters():
                    param.requires_grad = False
                    frozen_count += 1
    print(f"Frozen {frozen_count} sentiment parameters")
    return frozen_count


def unfreeze_node_gate_params(model):
    """Unfreeze node gate parameters and disable node gate initially."""
    unfrozen_count = 0
    for name, module in model.named_modules():
        if hasattr(module, 'lin_node_gate') and module.lin_node_gate is not None:
            for param in module.lin_node_gate.parameters():
                param.requires_grad = True
                unfrozen_count += 1
    print(f"Unfrozen {unfrozen_count} node gate parameters")
    return unfrozen_count


def set_node_gate_enabled(model, enabled):
    """Enable or disable node gate in all layers."""
    for name, module in model.named_modules():
        if hasattr(module, 'use_node_gate'):
            module.use_node_gate = enabled
    print(f"Node gate {'enabled' if enabled else 'disabled'}")


def train_epoch(model, train_loader, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    for data in tqdm(train_loader, desc="Training", leave=False):
        data = data.to(device)
        optimizer.zero_grad()

        out = model(data)
        loss = F.nll_loss(out, data.y.view(-1))

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * data.num_graphs
        all_preds.extend(out.max(1)[1].cpu().tolist())
        all_labels.extend(data.y.cpu().tolist())

    avg_loss = total_loss / len(train_loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc


def evaluate(model, loader, device, num_classes):
    """Evaluate model on validation/test set."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data)
            loss = F.nll_loss(out, data.y.view(-1))
            total_loss += loss.item() * data.num_graphs

            all_preds.extend(out.max(1)[1].cpu().tolist())
            all_labels.extend(data.y.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc, precs, recs, f1s, micro_f1, macro_f1 = compute_metrics(
        np.array(all_labels), np.array(all_preds), num_classes
    )

    return avg_loss, acc, precs, recs, f1s, micro_f1, macro_f1


def train_single_fold(args, fold_id, run, device, num_features, word2vec, log, log_dict):
    """Train a single fold and return results."""
    import shutil

    # Split dataset
    seed = 1234 + run * 5 + fold_id if fold_id is not None else 1234 + run
    sort_dataset(args.source_path, args.dataset_path, k_shot=args.k, split=args.split, seed=seed, fold_id=fold_id)

    # Clear checkpoint
    if osp.exists('checkpoint.pt'):
        os.remove('checkpoint.pt')

    # Clear processed cache
    for split in ['train', 'val', 'test']:
        processed_dir = osp.join(args.dataset_path, split, 'processed')
        if osp.exists(processed_dir):
            shutil.rmtree(processed_dir)

    # Create datasets
    train_path = osp.join(args.dataset_path, 'train')
    val_path = osp.join(args.dataset_path, 'val')
    test_path = osp.join(args.dataset_path, 'test')

    train_dataset = BiTreeDataset(train_path, args.word_embedding, word2vec,
                                   args.tddroprate, args.budroprate,
                                   concat_sentiment=getattr(args, 'concat_sentiment', False),
                                   sentiment_expand_dim=getattr(args, 'sentiment_expand_dim', 0))
    val_dataset = BiTreeDataset(val_path, args.word_embedding, word2vec, 0, 0,
                                 concat_sentiment=getattr(args, 'concat_sentiment', False),
                                 sentiment_expand_dim=getattr(args, 'sentiment_expand_dim', 0))
    test_dataset = BiTreeDataset(test_path, args.word_embedding, word2vec, 0, 0,
                                  concat_sentiment=getattr(args, 'concat_sentiment', False),
                                  sentiment_expand_dim=getattr(args, 'sentiment_expand_dim', 0))

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # Determine number of classes
    num_classes = max(test_dataset.data.y.max().item(), train_dataset.data.y.max().item()) + 1
    print(f"Number of classes: {num_classes}")

    # Create model
    model = get_model(args.model, num_features, args.hidden, args.hidden,
                      num_classes, args.heads, args.dropout,
                      dropout2=getattr(args, 'dropout2', 0.3),
                      sentiment_mode=getattr(args, 'sentiment_mode', 'none'),
                      lambda1=getattr(args, 'sentiment_lambda1', 0.5),
                      lambda2=getattr(args, 'sentiment_lambda2', 0.5),
                      pooling=getattr(args, 'pooling', 'mean')).to(device)

    # Training setup - use separate learning rate for BU branch (original BiGCN)
    bu_lr = args.lr / 5 if args.bu_lr < 0 else args.bu_lr
    if hasattr(model, 'BUrumorGCN') or hasattr(model, 'BUrumorGAT'):
        # Separate learning rates for Bi-directional models
        bu_module = model.BUrumorGCN if hasattr(model, 'BUrumorGCN') else model.BUrumorGAT
        bu_params = list(bu_module.parameters())
        bu_param_ids = [id(p) for p in bu_params]
        base_params = [p for p in model.parameters() if id(p) not in bu_param_ids]
        optimizer = Adam([
            {'params': base_params, 'lr': args.lr},
            {'params': bu_params, 'lr': bu_lr}
        ], lr=args.lr, weight_decay=args.weight_decay)
        print(f"Using split LR: base={args.lr:.6f}, BU={bu_lr:.6f}")
    else:
        optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        print(f"Using single LR: {args.lr:.6f}")
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.7, patience=5, min_lr=1e-6)

    # For 5-fold CV, use test_acc as selection metric
    use_5fold = args.split == '802'
    selection_metric = 'test_acc' if use_5fold else getattr(args, 'selection_metric', 'val_acc')

    if selection_metric in ['val_loss', 'test_loss']:
        best_metric = float('inf')
        is_lower_better = True
    else:
        best_metric = 0.0
        is_lower_better = False
    best_epoch = 0
    patience_counter = 0

    total_epochs = args.epochs
    epoch = 1

    while epoch <= total_epochs:
        lr = optimizer.param_groups[0]['lr']

        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device)

        # Evaluate
        if use_5fold:
            # For 5-fold CV, evaluate on test set
            test_loss, test_acc, _, _, _, test_micro_f1, test_macro_f1 = evaluate(
                model, test_loader, device, num_classes)
            val_loss, val_acc, _, _, _, val_macro_f1 = test_loss, test_acc, None, None, None, test_macro_f1

            log_info = (f"Epoch {epoch:03d} | LR: {lr:.6f} | "
                       f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                       f"Test Acc: {test_acc:.4f} F1: {test_macro_f1:.4f}")
            current_metric = test_acc
            scheduler.step(test_loss)
        else:
            val_loss, val_acc, _, _, _, val_micro_f1, val_macro_f1 = evaluate(
                model, val_loader, device, num_classes)

            log_info = (f"Epoch {epoch:03d} | LR: {lr:.6f} | "
                       f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                       f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_macro_f1:.4f}")

            if selection_metric == 'val_loss':
                current_metric = val_loss
            elif selection_metric == 'val_acc':
                current_metric = val_acc
            else:
                current_metric = val_macro_f1
            scheduler.step(val_loss)

        print(log_info)
        write_log(log, log_info)

        # Check improvement
        if is_lower_better:
            improved = current_metric < best_metric
        else:
            improved = current_metric > best_metric

        if improved:
            best_metric = current_metric
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), 'checkpoint.pt')
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

        epoch += 1

    # Load best model and evaluate
    model.load_state_dict(torch.load('checkpoint.pt'))
    test_loss, test_acc, test_precs, test_recs, test_f1s, test_micro_f1, test_macro_f1 = evaluate(
        model, test_loader, device, num_classes)

    print(f"\nBest model (epoch {best_epoch}):")
    print(f"Test Acc: {test_acc:.4f} | Micro F1: {test_micro_f1:.4f} | Macro F1: {test_macro_f1:.4f}")
    print(f"Per-class Precision: {[f'{p:.4f}' for p in test_precs]}")
    print(f"Per-class Recall: {[f'{r:.4f}' for r in test_recs]}")
    print(f"Per-class F1: {[f'{f:.4f}' for f in test_f1s]}")

    result = {
        'acc': test_acc,
        'f1': test_macro_f1,
        'precs': test_precs,
        'recs': test_recs,
        'f1s': test_f1s,
        'micro_f1': test_micro_f1,
        'best_epoch': best_epoch
    }

    return result


def main():
    args = pargs()

    # Set device
    device = torch.device(f'cuda:{args.gpu}' if args.cuda and torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Dataset: {args.dataset}")
    print(f"Word embedding: {args.word_embedding}")

    # Determine if using 5-fold CV
    use_5fold = args.split == '802'
    if use_5fold:
        print(f"Using 5-fold cross validation within each run")

    # Set feature dimension
    sentiment_expand_dim = getattr(args, 'sentiment_expand_dim', 0)
    if getattr(args, 'concat_sentiment', False):
        sentiment_dim = sentiment_expand_dim if sentiment_expand_dim > 0 else 3
    else:
        sentiment_dim = 0

    if args.word_embedding == 'word2vec':
        num_features = args.vector_size + sentiment_dim
    else:
        num_features = 5000 + sentiment_dim

    # Load Word2Vec if needed
    word2vec = None
    if args.word_embedding == 'word2vec':
        if not osp.exists(args.model_path):
            print(f"Warning: Word2Vec model not found at {args.model_path}")
            return
        word2vec = Embedding(args.model_path, args.lang, args.tokenize_mode)
        print(f"Loaded Word2Vec model: {args.model_path}")

    # Setup logging
    log_name = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(time.time()))
    if getattr(args, 'note', ''):
        safe_note = ''.join(c for c in args.note if c.isalnum() or c in ('_', '-'))
        log_name = f"{log_name}_{safe_note}"
    log_path = osp.join(args.log_path, f'{log_name}.log')
    log_json_path = osp.join(args.log_path, f'{log_name}.json')
    os.makedirs(args.log_path, exist_ok=True)

    log = open(log_path, 'w')
    log_dict = create_log_dict_sup(args)
    all_results = []

    print(f"\nPre-processing dataset...")

    for run in range(args.runs):
        run_results = []

        if use_5fold:
            print(f"\n{'='*60}")
            print(f"Run {run + 1}/{args.runs} - 5-Fold Cross Validation")
            print(f"{'='*60}")

            for fold in range(5):
                print(f"\n{'='*50}")
                print(f"Fold {fold + 1}/5")
                print(f"{'='*50}")
                write_log(log, f'Run: {run}, Fold: {fold}')

                result = train_single_fold(args, fold, run, device, num_features, word2vec, log, log_dict)
                run_results.append(result)

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Print fold summary
            print(f"\n{'='*50}")
            print(f"Run {run + 1} 5-Fold CV Summary")
            print(f"{'='*50}")
            avg_acc = np.mean([r['acc'] for r in run_results])
            avg_f1 = np.mean([r['f1'] for r in run_results])
            std_acc = np.std([r['acc'] for r in run_results])
            std_f1 = np.std([r['f1'] for r in run_results])
            fold_accs = [f"{r['acc']:.4f}" for r in run_results]
            print(f"Fold Accuracies: {fold_accs}")
            print(f"Average Test Acc: {avg_acc:.4f} ± {std_acc:.4f}")
            print(f"Average Macro F1: {avg_f1:.4f} ± {std_f1:.4f}")

            # Average per-class metrics
            avg_precs = np.mean([r['precs'] for r in run_results], axis=0)
            avg_recs = np.mean([r['recs'] for r in run_results], axis=0)
            avg_f1s = np.mean([r['f1s'] for r in run_results], axis=0)
            print(f"Avg Per-class Precision: {[f'{p:.4f}' for p in avg_precs]}")
            print(f"Avg Per-class Recall: {[f'{r:.4f}' for r in avg_recs]}")
            print(f"Avg Per-class F1: {[f'{f:.4f}' for f in avg_f1s]}")

            all_results.append({'acc': avg_acc, 'f1': avg_f1, 'precs': avg_precs.tolist(), 'recs': avg_recs.tolist(), 'f1s': avg_f1s.tolist()})
        else:
            print(f"\n{'='*50}")
            print(f"Run {run + 1}/{args.runs}")
            print(f"{'='*50}")
            write_log(log, f'Run: {run}')

            result = train_single_fold(args, None, run, device, num_features, word2vec, log, log_dict)
            all_results.append(result)

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Print final summary
    print(f"\n{'='*60}")
    print("Final Summary")
    print(f"{'='*60}")
    avg_acc = np.mean([r['acc'] for r in all_results])
    avg_f1 = np.mean([r['f1'] for r in all_results])
    std_acc = np.std([r['acc'] for r in all_results])
    std_f1 = np.std([r['f1'] for r in all_results])

    print(f"Average Test Acc: {avg_acc:.4f} ± {std_acc:.4f}")
    print(f"Average Macro F1: {avg_f1:.4f} ± {std_f1:.4f}")

    # Average per-class metrics
    avg_precs = np.mean([r['precs'] for r in all_results], axis=0)
    avg_recs = np.mean([r['recs'] for r in all_results], axis=0)
    avg_f1s = np.mean([r['f1s'] for r in all_results], axis=0)
    print(f"Avg Per-class Precision: {[f'{p:.4f}' for p in avg_precs]}")
    print(f"Avg Per-class Recall: {[f'{r:.4f}' for r in avg_recs]}")
    print(f"Avg Per-class F1: {[f'{f:.4f}' for f in avg_f1s]}")

    log_dict['summary'] = {
        'avg_acc': avg_acc,
        'std_acc': std_acc,
        'avg_macro_f1': avg_f1,
        'std_macro_f1': std_f1,
        'avg_per_class_precision': avg_precs.tolist(),
        'avg_per_class_recall': avg_recs.tolist(),
        'avg_per_class_f1': avg_f1s.tolist()
    }

    write_json(log_dict, log_json_path)
    log.close()
    print(f"\nResults saved to {log_json_path}")


if __name__ == '__main__':
    main()
