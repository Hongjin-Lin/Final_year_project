# -*- coding: utf-8 -*-
"""
GAT models with Graph Contrastive Learning support.

Combines NodeGatedGATv2 and SentimentGATv2 with RAGCL-style contrastive learning.

Usage:
    python main_graphcl.py --model BiNodeGatedGATv2_graphcl --use_unsup_loss --lamda 0.5
    python main_graphcl.py --model BiSentimentGATv2_graphcl --sentiment_mode additive --use_unsup_loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean
from torch_geometric.nn import GATv2Conv

from model.Weibo.NodeGatedGATv2Conv import NodeGatedGATv2Conv
from model.Weibo.EdgeGatedGATv2Conv import EdgeGatedGATv2Conv
from model.Weibo.SentimentGATv2Conv import SentimentGATv2Conv


def get_root_indices(batch):
    """Get root indices for each graph in a batch."""
    if batch is None:
        return None
    _, counts = torch.unique_consecutive(batch, return_counts=True)
    root_indices = torch.zeros(len(counts), dtype=torch.long, device=batch.device)
    root_indices[1:] = counts.cumsum(0)[:-1]
    return root_indices


class GraphCLMixin:
    """Mixin class providing Graph Contrastive Learning functionality."""

    def setup_graphcl(self, hidden):
        """Initialize GraphCL components."""
        self.proj_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden)
        )

    def loss_graphcl(self, x1, x2, mean=True):
        """
        Compute Graph Contrastive Learning loss (InfoNCE).

        Args:
            x1: Embeddings from augmented view 1 [batch_size, hidden]
            x2: Embeddings from augmented view 2 [batch_size, hidden]
            mean: Whether to return mean loss

        Returns:
            Contrastive loss
        """
        T = 0.5  # Temperature parameter
        batch_size, _ = x1.size()

        # Compute L2 norms
        x1_abs = x1.norm(dim=1)
        x2_abs = x2.norm(dim=1)

        # Compute cosine similarity matrix
        sim_matrix = torch.einsum('ik,jk->ij', x1, x2) / torch.einsum('i,j->ij', x1_abs, x2_abs)

        # Apply temperature and exponentiate
        sim_matrix = torch.exp(sim_matrix / T)

        # Positive pairs are on the diagonal
        pos_sim = sim_matrix[range(batch_size), range(batch_size)]

        # InfoNCE loss
        loss = pos_sim / (sim_matrix.sum(dim=1) - pos_sim)
        loss = -torch.log(loss)

        if mean:
            loss = loss.mean()
        return loss


# ==================================================================
# NodeGatedGATv2 with GraphCL
# ==================================================================

class NodeGatedGATv2_graphcl(torch.nn.Module, GraphCLMixin):
    """Node-Gated GATv2 with Graph Contrastive Learning for Top-Down propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5):
        super(NodeGatedGATv2_graphcl, self).__init__()
        self.conv1 = NodeGatedGATv2Conv(in_feats, hid_feats, heads=heads, residual=False)
        self.conv2 = NodeGatedGATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False, residual=True)
        self.dropout = dropout
        self.out_feats = out_feats

        # Classification head
        self.fc = nn.Linear(out_feats, num_classes)

        # GraphCL projection head
        self.setup_graphcl(out_feats)

    def forward(self, data, return_embedding=False):
        """Standard forward pass for classification."""
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        x = self.conv1(x.float(), edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)

        if batch is not None:
            x = scatter_mean(x, batch, dim=0)

        if return_embedding:
            return x

        x = self.fc(x)
        return F.log_softmax(x, dim=1)

    def forward_graphcl(self, data):
        """Forward pass for contrastive learning, returns projected embedding."""
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        x = self.conv1(x.float(), edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        if batch is not None:
            x = scatter_mean(x, batch, dim=0)

        return self.proj_head(x)


class BUNodeGatedGATv2_graphcl(torch.nn.Module, GraphCLMixin):
    """Node-Gated GATv2 with GraphCL for Bottom-Up propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5):
        super(BUNodeGatedGATv2_graphcl, self).__init__()
        self.conv1 = NodeGatedGATv2Conv(in_feats, hid_feats, heads=heads, residual=False)
        self.conv2 = NodeGatedGATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False, residual=True)
        self.dropout = dropout
        self.out_feats = out_feats

        self.fc = nn.Linear(out_feats, num_classes)
        self.setup_graphcl(out_feats)

    def forward(self, data, return_embedding=False):
        x, edge_index = data.x, data.BU_edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        x = self.conv1(x.float(), edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)

        if batch is not None:
            x = scatter_mean(x, batch, dim=0)

        if return_embedding:
            return x

        x = self.fc(x)
        return F.log_softmax(x, dim=1)

    def forward_graphcl(self, data):
        x, edge_index = data.x, data.BU_edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        x = self.conv1(x.float(), edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        if batch is not None:
            x = scatter_mean(x, batch, dim=0)

        return self.proj_head(x)


class BiNodeGatedGATv2_graphcl(torch.nn.Module, GraphCLMixin):
    """Bi-directional Node-Gated GATv2 with Graph Contrastive Learning."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5):
        super(BiNodeGatedGATv2_graphcl, self).__init__()
        self.TDrumorGAT = NodeGatedGATv2_graphcl(in_feats, hid_feats, out_feats, num_classes, heads, dropout)
        self.BUrumorGAT = BUNodeGatedGATv2_graphcl(in_feats, hid_feats, out_feats, num_classes, heads, dropout)
        self.fc = nn.Linear(out_feats * 2, num_classes)

        # GraphCL projection head for combined embedding
        self.setup_graphcl(out_feats * 2)

    def forward(self, data):
        TD_x = self.TDrumorGAT(data, return_embedding=True)
        BU_x = self.BUrumorGAT(data, return_embedding=True)
        x = torch.cat((BU_x, TD_x), dim=1)
        x = self.fc(x)
        return F.log_softmax(x, dim=1)

    def forward_graphcl(self, data):
        """Get combined TD+BU embedding and project for contrastive learning."""
        # Get embeddings from both directions (before classification)
        TD_x = self.TDrumorGAT.forward_graphcl(data)
        BU_x = self.BUrumorGAT.forward_graphcl(data)
        x = torch.cat((BU_x, TD_x), dim=1)
        return self.proj_head(x)


# ==================================================================
# SentimentGATv2 with GraphCL
# ==================================================================

class SentimentGATv2_graphcl(torch.nn.Module, GraphCLMixin):
    """Sentiment-Guided GATv2 with GraphCL for Top-Down propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5,
                 sentiment_mode='additive', lambda1=0.5, lambda2=0.5):
        super(SentimentGATv2_graphcl, self).__init__()
        self.sentiment_mode = sentiment_mode
        self.conv1 = SentimentGATv2Conv(in_feats, hid_feats, heads=heads,
                                        sentiment_mode=sentiment_mode, lambda1=lambda1, lambda2=lambda2,
                                        residual=False, use_node_gate=False)
        self.conv2 = SentimentGATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False,
                                        sentiment_mode=sentiment_mode, lambda1=lambda1, lambda2=lambda2,
                                        residual=True, use_node_gate=True)
        self.dropout = dropout
        self.out_feats = out_feats

        self.fc = nn.Linear(out_feats, num_classes)
        self.setup_graphcl(out_feats)

    def forward(self, data, return_embedding=False):
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        sentiment = data.sentiment if hasattr(data, 'sentiment') else None
        root_sentiment = None
        if sentiment is not None and batch is not None:
            root_indices = get_root_indices(batch)
            root_sentiment = sentiment[root_indices]

        x = self.conv1(x.float(), edge_index, sentiment, root_sentiment)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index, sentiment, root_sentiment)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)

        if batch is not None:
            x = scatter_mean(x, batch, dim=0)

        if return_embedding:
            return x

        x = self.fc(x)
        return F.log_softmax(x, dim=1)

    def forward_graphcl(self, data):
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        sentiment = data.sentiment if hasattr(data, 'sentiment') else None
        root_sentiment = None
        if sentiment is not None and batch is not None:
            root_indices = get_root_indices(batch)
            root_sentiment = sentiment[root_indices]

        x = self.conv1(x.float(), edge_index, sentiment, root_sentiment)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index, sentiment, root_sentiment)
        x = F.relu(x)

        if batch is not None:
            x = scatter_mean(x, batch, dim=0)

        return self.proj_head(x)


class BUSentimentGATv2_graphcl(torch.nn.Module, GraphCLMixin):
    """Sentiment-Guided GATv2 with GraphCL for Bottom-Up propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5,
                 sentiment_mode='additive', lambda1=0.5, lambda2=0.5):
        super(BUSentimentGATv2_graphcl, self).__init__()
        self.sentiment_mode = sentiment_mode
        self.conv1 = SentimentGATv2Conv(in_feats, hid_feats, heads=heads,
                                        sentiment_mode=sentiment_mode, lambda1=lambda1, lambda2=lambda2,
                                        residual=False, use_node_gate=False)
        self.conv2 = SentimentGATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False,
                                        sentiment_mode=sentiment_mode, lambda1=lambda1, lambda2=lambda2,
                                        residual=True, use_node_gate=True)
        self.dropout = dropout
        self.out_feats = out_feats

        self.fc = nn.Linear(out_feats, num_classes)
        self.setup_graphcl(out_feats)

    def forward(self, data, return_embedding=False):
        x, edge_index = data.x, data.BU_edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        sentiment = data.sentiment if hasattr(data, 'sentiment') else None
        root_sentiment = None
        if sentiment is not None and batch is not None:
            root_indices = get_root_indices(batch)
            root_sentiment = sentiment[root_indices]

        x = self.conv1(x.float(), edge_index, sentiment, root_sentiment)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index, sentiment, root_sentiment)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)

        if batch is not None:
            x = scatter_mean(x, batch, dim=0)

        if return_embedding:
            return x

        x = self.fc(x)
        return F.log_softmax(x, dim=1)

    def forward_graphcl(self, data):
        x, edge_index = data.x, data.BU_edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        sentiment = data.sentiment if hasattr(data, 'sentiment') else None
        root_sentiment = None
        if sentiment is not None and batch is not None:
            root_indices = get_root_indices(batch)
            root_sentiment = sentiment[root_indices]

        x = self.conv1(x.float(), edge_index, sentiment, root_sentiment)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index, sentiment, root_sentiment)
        x = F.relu(x)

        if batch is not None:
            x = scatter_mean(x, batch, dim=0)

        return self.proj_head(x)


class BiSentimentGATv2_graphcl(torch.nn.Module, GraphCLMixin):
    """Bi-directional Sentiment-Guided GATv2 with Graph Contrastive Learning."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5,
                 sentiment_mode='additive', lambda1=0.5, lambda2=0.5):
        super(BiSentimentGATv2_graphcl, self).__init__()
        self.sentiment_mode = sentiment_mode
        self.TDrumorGAT = SentimentGATv2_graphcl(in_feats, hid_feats, out_feats, num_classes, heads, dropout,
                                                  sentiment_mode, lambda1, lambda2)
        self.BUrumorGAT = BUSentimentGATv2_graphcl(in_feats, hid_feats, out_feats, num_classes, heads, dropout,
                                                    sentiment_mode, lambda1, lambda2)
        self.fc = nn.Linear(out_feats * 2, num_classes)

        # GraphCL projection head for combined embedding
        self.setup_graphcl(out_feats * 2)

    def forward(self, data):
        TD_x = self.TDrumorGAT(data, return_embedding=True)
        BU_x = self.BUrumorGAT(data, return_embedding=True)
        x = torch.cat((BU_x, TD_x), dim=1)
        x = self.fc(x)
        return F.log_softmax(x, dim=1)

    def forward_graphcl(self, data):
        """Get combined TD+BU embedding and project for contrastive learning."""
        TD_x = self.TDrumorGAT.forward_graphcl(data)
        BU_x = self.BUrumorGAT.forward_graphcl(data)
        x = torch.cat((BU_x, TD_x), dim=1)
        return self.proj_head(x)


# ==================================================================
# EdgeGatedGATv2 with GraphCL (optional)
# ==================================================================

class EdgeGatedGATv2_graphcl(torch.nn.Module, GraphCLMixin):
    """Edge-Gated GATv2 with GraphCL for Top-Down propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5):
        super(EdgeGatedGATv2_graphcl, self).__init__()
        self.conv1 = EdgeGatedGATv2Conv(in_feats, hid_feats, heads=heads)
        self.conv2 = EdgeGatedGATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False)
        self.dropout = dropout
        self.out_feats = out_feats

        self.fc = nn.Linear(out_feats, num_classes)
        self.setup_graphcl(out_feats)

    def forward(self, data, return_embedding=False):
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        x = self.conv1(x.float(), edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)

        if batch is not None:
            x = scatter_mean(x, batch, dim=0)

        if return_embedding:
            return x

        x = self.fc(x)
        return F.log_softmax(x, dim=1)

    def forward_graphcl(self, data):
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        x = self.conv1(x.float(), edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        if batch is not None:
            x = scatter_mean(x, batch, dim=0)

        return self.proj_head(x)


class BUEdgeGatedGATv2_graphcl(torch.nn.Module, GraphCLMixin):
    """Edge-Gated GATv2 with GraphCL for Bottom-Up propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5):
        super(BUEdgeGatedGATv2_graphcl, self).__init__()
        self.conv1 = EdgeGatedGATv2Conv(in_feats, hid_feats, heads=heads)
        self.conv2 = EdgeGatedGATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False)
        self.dropout = dropout
        self.out_feats = out_feats

        self.fc = nn.Linear(out_feats, num_classes)
        self.setup_graphcl(out_feats)

    def forward(self, data, return_embedding=False):
        x, edge_index = data.x, data.BU_edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        x = self.conv1(x.float(), edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)

        if batch is not None:
            x = scatter_mean(x, batch, dim=0)

        if return_embedding:
            return x

        x = self.fc(x)
        return F.log_softmax(x, dim=1)

    def forward_graphcl(self, data):
        x, edge_index = data.x, data.BU_edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        x = self.conv1(x.float(), edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        if batch is not None:
            x = scatter_mean(x, batch, dim=0)

        return self.proj_head(x)


class BiEdgeGatedGATv2_graphcl(torch.nn.Module, GraphCLMixin):
    """Bi-directional Edge-Gated GATv2 with Graph Contrastive Learning."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5):
        super(BiEdgeGatedGATv2_graphcl, self).__init__()
        self.TDrumorGAT = EdgeGatedGATv2_graphcl(in_feats, hid_feats, out_feats, num_classes, heads, dropout)
        self.BUrumorGAT = BUEdgeGatedGATv2_graphcl(in_feats, hid_feats, out_feats, num_classes, heads, dropout)
        self.fc = nn.Linear(out_feats * 2, num_classes)

        self.setup_graphcl(out_feats * 2)

    def forward(self, data):
        TD_x = self.TDrumorGAT(data, return_embedding=True)
        BU_x = self.BUrumorGAT(data, return_embedding=True)
        x = torch.cat((BU_x, TD_x), dim=1)
        x = self.fc(x)
        return F.log_softmax(x, dim=1)

    def forward_graphcl(self, data):
        TD_x = self.TDrumorGAT.forward_graphcl(data)
        BU_x = self.BUrumorGAT.forward_graphcl(data)
        x = torch.cat((BU_x, TD_x), dim=1)
        return self.proj_head(x)


# ==================================================================
# Model Registry
# ==================================================================

def get_graphcl_model(model_name, in_feats, hid_feats, out_feats, num_classes, heads, dropout,
                      sentiment_mode='additive', lambda1=0.5, lambda2=0.5):
    """Get GraphCL-enabled model by name."""
    models = {
        'NodeGatedGATv2_graphcl': lambda: NodeGatedGATv2_graphcl(in_feats, hid_feats, out_feats, num_classes, heads, dropout),
        'BiNodeGatedGATv2_graphcl': lambda: BiNodeGatedGATv2_graphcl(in_feats, hid_feats, out_feats, num_classes, heads, dropout),
        'EdgeGatedGATv2_graphcl': lambda: EdgeGatedGATv2_graphcl(in_feats, hid_feats, out_feats, num_classes, heads, dropout),
        'BiEdgeGatedGATv2_graphcl': lambda: BiEdgeGatedGATv2_graphcl(in_feats, hid_feats, out_feats, num_classes, heads, dropout),
        'SentimentGATv2_graphcl': lambda: SentimentGATv2_graphcl(in_feats, hid_feats, out_feats, num_classes, heads, dropout,
                                                                   sentiment_mode, lambda1, lambda2),
        'BiSentimentGATv2_graphcl': lambda: BiSentimentGATv2_graphcl(in_feats, hid_feats, out_feats, num_classes, heads, dropout,
                                                                      sentiment_mode, lambda1, lambda2),
    }
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
    return models[model_name]()
