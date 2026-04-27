# -*- coding: utf-8 -*-
import argparse
import os.path as osp


def pargs():
    str2bool = lambda x: x.lower() == "true"
    parser = argparse.ArgumentParser()

    # Dataset
    parser.add_argument('--dataset', type=str, default='Weibo', choices=['Weibo', 'Twitter15-tfidf', 'Twitter16-tfidf'])
    parser.add_argument('--tokenize_mode', type=str, default='naive')

    # Word embedding
    parser.add_argument('--word_embedding', type=str, default='word2vec', choices=['word2vec', 'tfidf'])
    parser.add_argument('--vector_size', type=int, default=200)

    # Training
    parser.add_argument('--cuda', type=str2bool, default=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.0005)
    parser.add_argument('--bu_lr', type=float, default=0.0005,
                        help='Learning rate for BU branch. -1 means use lr/5 (original BiGCN default)')
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience (default: 10, matching original BiGCN)')

    # Model
    parser.add_argument('--model', type=str, default='BiGCN',
                        choices=['BiGCN', 'BiGAT', 'BiGATv2', 'BiNodeGatedGATv2', 'BiEdgeGatedGATv2',
                                 'RootAwareGAT', 'NodeGatedGATv2', 'EdgeGatedGATv2', 'GATv2',
                                 'BiSentimentGATv2', 'BiSentimentNodeGatedGATv2',
                                 # GraphCL models
                                 'NodeGatedGATv2_graphcl', 'BiNodeGatedGATv2_graphcl',
                                 'EdgeGatedGATv2_graphcl', 'BiEdgeGatedGATv2_graphcl',
                                 'SentimentGATv2_graphcl', 'BiSentimentGATv2_graphcl'])
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout rate (default: 0.5')
    parser.add_argument('--dropout2', type=float, default=0.3,
                        help='Dropout rate after second layer (default: 0.5)')
    parser.add_argument('--heads', type=int, default=8, help='Number of attention heads for GAT models')

    # Data split
    parser.add_argument('--split', type=str, default='721', choices=['622', '721', '802'])
    parser.add_argument('--k', type=int, default=10000)

    # Edge dropout
    parser.add_argument('--tddroprate', type=float, default=0.2)
    parser.add_argument('--budroprate', type=float, default=0.2)

    # Sentiment options
    parser.add_argument('--sentiment_mode', type=str, default='none',
                        choices=['none', 'concat', 'additive', 'multiplicative', 'heuristic'],
                        help='Sentiment integration mode: none (baseline), concat (feature only), '
                             'additive (bias), multiplicative (gating), heuristic (psychology-based)')
    parser.add_argument('--sentiment_lambda1', type=float, default=0.5,
                        help='Lambda1 for heuristic mode (direction consistency weight)')
    parser.add_argument('--sentiment_lambda2', type=float, default=0.5,
                        help='Lambda2 for heuristic mode (intensity weight)')
    parser.add_argument('--concat_sentiment', action='store_true',
                        help='Concatenate sentiment features to node features during preprocessing')
    parser.add_argument('--sentiment_expand_dim', type=int, default=0,
                        help='Expand sentiment from 3-dim to this dimension before concatenation. '
                             '0 means no expansion (use raw 3-dim). Recommended: 56 for 200-dim word2vec')

    # Staged training options
    parser.add_argument('--staged_training', action='store_true',
                        help='Use staged training: first train sentiment, then freeze and train node gate')
    parser.add_argument('--stage1_epochs', type=int, default=100,
                        help='Number of epochs for stage 1 (sentiment training)')
    parser.add_argument('--stage2_epochs', type=int, default=100,
                        help='Number of epochs for stage 2 (node gate training)')

    # Graph Contrastive Learning options (following RAGCL)
    parser.add_argument('--use_unsup_loss', action='store_true',
                        help='Use unsupervised contrastive loss')
    parser.add_argument('--lamda', type=float, default=0.001,
                        help='Weight for unsupervised contrastive loss')
    parser.add_argument('--aug1', type=str, default='DropEdge,mean,0.3,0.7',
                        help='First augmentation strategy (e.g., DropEdge,mean,0.3,0.7)')
    parser.add_argument('--aug2', type=str, default='NodeDrop,0.3,0.7',
                        help='Second augmentation strategy (e.g., NodeDrop,0.3,0.7)')

    # Model selection
    parser.add_argument('--selection_metric', type=str, default='val_acc',
                        choices=['val_loss', 'val_acc', 'val_f1', 'test_acc'],
                        help='Metric to select best model. Use test_acc for 802 split (5-fold CV)')

    # Pooling options
    parser.add_argument('--pooling', type=str, default='mean',
                        choices=['mean', 'attention', 'multihead_attention'],
                        help='Graph pooling method: mean (default), attention, multihead_attention')

    # Experiment note
    parser.add_argument('--note', type=str, default='',
                        help='Note for this experiment, will be included in log filename')

    # Paths
    dirname = osp.dirname(osp.dirname(osp.abspath(__file__)))
    parser.add_argument('--data_path', type=str, default=osp.join(dirname, 'data'))
    parser.add_argument('--model_path', type=str, default=osp.join(dirname, 'word2vec_model', 'w2v_Weibo_naive_20000_200.model'))
    parser.add_argument('--log_path', type=str, default=osp.join(dirname, 'Log'))

    args = parser.parse_args()

    # Set paths based on dataset
    args.source_path = osp.join(args.data_path, args.dataset, 'source')
    args.dataset_path = osp.join(args.data_path, args.dataset, 'dataset')

    # Set language based on dataset
    args.lang = 'ch' if 'Weibo' in args.dataset else 'en'

    return args
