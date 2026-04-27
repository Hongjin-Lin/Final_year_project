# -*- coding: utf-8 -*-
import os
import os.path as osp
import json
import random
import torch
from tqdm import tqdm
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.utils import to_undirected
from torch_geometric.data.data import DataEdgeAttr


class TreeDataset(InMemoryDataset):
    """Dataset for RAGCL with centrality-based augmentation support."""

    def __init__(self, root, word_embedding, word2vec, centrality_metric, undirected, transform=None, pre_transform=None,
                 pre_filter=None):
        self.word_embedding = word_embedding
        self.word2vec = word2vec
        self.centrality_metric = centrality_metric
        self.undirected = undirected
        super().__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return os.listdir(self.raw_dir)

    @property
    def processed_file_names(self):
        return ['data.pt']

    def download(self):
        pass

    def process(self):
        data_list = []
        raw_file_names = self.raw_file_names

        for filename in raw_file_names:
            centrality = None
            y = []
            row = []
            col = []
            no_root_row = []
            no_root_col = []

            filepath = os.path.join(self.raw_dir, filename)
            post = json.load(open(filepath, 'r', encoding='utf-8'))
            if self.word_embedding == 'word2vec':
                x = self.word2vec.get_sentence_embedding(post['source']['content']).view(1, -1)
            elif self.word_embedding == 'tfidf':
                tfidf = post['source']['content']
                indices = [[0, int(index_freq.split(':')[0])] for index_freq in tfidf.split()]
                values = [int(index_freq.split(':')[1]) for index_freq in tfidf.split()]
            if 'label' in post['source'].keys():
                y.append(post['source']['label'])
            for i, comment in enumerate(post['comment']):
                if self.word_embedding == 'word2vec':
                    x = torch.cat(
                        [x, self.word2vec.get_sentence_embedding(comment['content']).view(1, -1)], 0)
                elif self.word_embedding == 'tfidf':
                    indices += [[i + 1, int(index_freq.split(':')[0])] for index_freq in comment['content'].split()]
                    values += [int(index_freq.split(':')[1]) for index_freq in comment['content'].split()]
                if comment['parent'] != -1:
                    no_root_row.append(comment['parent'] + 1)
                    no_root_col.append(comment['comment id'] + 1)
                row.append(comment['parent'] + 1)
                col.append(comment['comment id'] + 1)

            if self.centrality_metric == "Degree":
                centrality = torch.tensor(post['centrality']['Degree'], dtype=torch.float32)
            elif self.centrality_metric == "PageRank":
                centrality = torch.tensor(post['centrality']['Pagerank'], dtype=torch.float32)
            elif self.centrality_metric == "Eigenvector":
                centrality = torch.tensor(post['centrality']['Eigenvector'], dtype=torch.float32)
            elif self.centrality_metric == "Betweenness":
                centrality = torch.tensor(post['centrality']['Betweenness'], dtype=torch.float32)
            edge_index = [row, col]
            no_root_edge_index = [no_root_row, no_root_col]
            y = torch.LongTensor(y)
            edge_index = to_undirected(torch.LongTensor(edge_index)) if self.undirected else torch.LongTensor(edge_index)
            no_root_edge_index = torch.LongTensor(no_root_edge_index)
            if self.word_embedding == 'tfidf':
                x = torch.sparse_coo_tensor(torch.tensor(indices).t(), values, (len(post['comment']) + 1, 5000),
                                            dtype=torch.float32).to_dense()
            one_data = Data(x=x, y=y, edge_index=edge_index, no_root_edge_index=no_root_edge_index,
                            centrality=centrality) if 'label' in post['source'].keys() else \
                Data(x=x, edge_index=edge_index, no_root_edge_index=no_root_edge_index, centrality=centrality)
            data_list.append(one_data)

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]
        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]
        all_data, slices = self.collate(data_list)
        torch.save((all_data, slices), self.processed_paths[0])


class BiTreeDataset(InMemoryDataset):
    """Dataset for BiGCN with TD (top-down) and BU (bottom-up) edge directions.

    Args:
        root: Root directory containing 'raw' and 'processed' subdirectories
        word_embedding: 'word2vec' or 'tfidf'
        word2vec: Embedding instance for word2vec (required if word_embedding='word2vec')
        tddroprate: Dropout rate for TD edges during training
        budroprate: Dropout rate for BU edges during training
        concat_sentiment: If True, concatenate sentiment features to node features
        sentiment_expand_dim: If > 0, expand sentiment from 3-dim to this dimension
    """

    def __init__(self, root, word_embedding, word2vec=None, tddroprate=0, budroprate=0,
                 concat_sentiment=False, sentiment_expand_dim=0,
                 transform=None, pre_transform=None, pre_filter=None):
        self.word_embedding = word_embedding
        self.word2vec = word2vec
        self.tddroprate = tddroprate
        self.budroprate = budroprate
        self.concat_sentiment = concat_sentiment
        self.sentiment_expand_dim = sentiment_expand_dim

        # Check if processed data exists with different config
        processed_path = osp.join(root, 'processed', 'data.pt')
        config_path = osp.join(root, 'processed', 'config.json')

        need_reprocess = False
        if osp.exists(processed_path):
            if osp.exists(config_path):
                saved_config = json.load(open(config_path, 'r'))
                if (saved_config.get('concat_sentiment') != concat_sentiment or
                    saved_config.get('sentiment_expand_dim') != sentiment_expand_dim):
                    print(f"Config changed: concat_sentiment {saved_config.get('concat_sentiment')} -> {concat_sentiment}, "
                          f"sentiment_expand_dim {saved_config.get('sentiment_expand_dim')} -> {sentiment_expand_dim}")
                    print("Re-processing dataset...")
                    need_reprocess = True
            else:
                # No config file, assume need reprocess
                need_reprocess = True

        if need_reprocess:
            import shutil
            if osp.exists(osp.join(root, 'processed')):
                shutil.rmtree(osp.join(root, 'processed'))

        super().__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return os.listdir(self.raw_dir)

    @property
    def processed_file_names(self):
        return ['data.pt']

    def download(self):
        pass

    def process(self):
        """Process raw JSON files into PyG Data objects."""
        data_list = []
        raw_file_names = self.raw_file_names

        print(f"Processing {len(raw_file_names)} files...")

        for filename in tqdm(raw_file_names, desc="Processing dataset"):
            filepath = os.path.join(self.raw_dir, filename)
            try:
                post = json.load(open(filepath, 'r', encoding='utf-8'))
            except Exception as e:
                print(f"Error loading {filepath}: {e}")
                continue

            # Build node features
            if self.word_embedding == 'word2vec':
                # Word2Vec embedding (for Weibo)
                x = self.word2vec.get_sentence_embedding(post['source']['content']).view(1, -1)
                for comment in post['comment']:
                    x = torch.cat(
                        [x, self.word2vec.get_sentence_embedding(comment['content']).view(1, -1)], 0)

            elif self.word_embedding == 'tfidf':
                # TF-IDF embedding (for Twitter)
                tfidf = post['source']['content']
                indices = [[0, int(index_freq.split(':')[0])] for index_freq in tfidf.split()]
                values = [int(index_freq.split(':')[1]) for index_freq in tfidf.split()]

                for i, comment in enumerate(post['comment']):
                    for index_freq in comment['content'].split():
                        indices.append([i + 1, int(index_freq.split(':')[0])])
                        values.append(int(index_freq.split(':')[1]))

                x = torch.sparse_coo_tensor(
                    torch.tensor(indices).t(), values,
                    (len(post['comment']) + 1, 5000),
                    dtype=torch.float32
                ).to_dense()

            # Build edge indices
            row = []  # parent indices
            col = []  # child indices

            for comment in post['comment']:
                # parent: -1 means parent is root (index 0)
                parent_idx = comment['parent'] + 1 if comment['parent'] != -1 else 0
                child_idx = comment['comment id'] + 1
                row.append(parent_idx)
                col.append(child_idx)

            # TD edge_index: parent -> child (top-down propagation)
            edge_index = torch.LongTensor([row, col])
            # BU edge_index: child -> parent (bottom-up propagation)
            BU_edge_index = torch.LongTensor([col, row])

            # Label
            if 'label' in post['source']:
                y = torch.LongTensor([post['source']['label']])
                data = Data(x=x, edge_index=edge_index, BU_edge_index=BU_edge_index, y=y)
            else:
                data = Data(x=x, edge_index=edge_index, BU_edge_index=BU_edge_index)

            # Load centrality for augmentation support
            if 'centrality' in post:
                # Use Degree centrality by default
                if 'Degree' in post['centrality']:
                    data.centrality = torch.tensor(post['centrality']['Degree'], dtype=torch.float32)
                elif 'Pagerank' in post['centrality']:
                    data.centrality = torch.tensor(post['centrality']['Pagerank'], dtype=torch.float32)

            # Load sentiment features if available
            if 'sentiment' in post['source']:
                source_sentiment = torch.tensor(post['source']['sentiment'], dtype=torch.float32).view(1, -1)
                comment_sentiments = [torch.tensor(c['sentiment'], dtype=torch.float32).view(1, -1)
                                      for c in post['comment'] if 'sentiment' in c]
                # Always set sentiment, even if there are no comments
                sentiment = torch.cat([source_sentiment] + comment_sentiments, dim=0)
                data.sentiment = sentiment

            # Concatenate sentiment to node features if enabled
            if self.concat_sentiment and hasattr(data, 'sentiment'):
                # Ensure sentiment has same number of nodes as x
                if data.sentiment.size(0) == data.x.size(0):
                    sentiment_to_concat = data.sentiment
                    # Expand sentiment dimension if specified (using fixed random projection)
                    if self.sentiment_expand_dim > 0:
                        # Use a deterministic random projection for consistency
                        torch.manual_seed(42)  # Fixed seed for reproducibility
                        proj_weight = torch.randn(3, self.sentiment_expand_dim) / (3 ** 0.5)
                        proj_bias = torch.zeros(self.sentiment_expand_dim)
                        sentiment_to_concat = torch.relu(data.sentiment @ proj_weight + proj_bias)
                    data.x = torch.cat([data.x, sentiment_to_concat], dim=-1)

            data_list.append(data)

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]
        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        all_data, slices = self.collate(data_list)
        torch.save((all_data, slices), self.processed_paths[0])
        print(f"Processed {len(data_list)} graphs")

        # Save config for cache invalidation
        config = {
            'concat_sentiment': self.concat_sentiment,
            'sentiment_expand_dim': self.sentiment_expand_dim
        }
        config_path = osp.join(self.processed_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f)

    def __getitem__(self, idx):
        """Get item with optional edge dropout during training."""
        data = super().__getitem__(idx)

        # Apply edge dropout for TD edges
        if self.tddroprate > 0:
            edge_index = data.edge_index
            num_edges = edge_index.size(1)
            keep_mask = torch.rand(num_edges) > self.tddroprate
            data.edge_index = edge_index[:, keep_mask]

        # Apply edge dropout for BU edges
        if self.budroprate > 0:
            BU_edge_index = data.BU_edge_index
            num_edges = BU_edge_index.size(1)
            keep_mask = torch.rand(num_edges) > self.budroprate
            data.BU_edge_index = BU_edge_index[:, keep_mask]

        return data


def evaluate_model(model, test_loader, device):
    """Evaluate model on test set.

    Returns:
        all_predictions: Model predictions
        all_labels: Ground truth labels
    """
    model.eval()
    all_predictions = []
    all_labels = []
    for data in test_loader:
        data = data.to(device)
        pred = model(data)
        all_predictions.append(pred)
        all_labels.append(data.y)
    all_predictions = torch.cat(all_predictions, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    return all_predictions, all_labels
