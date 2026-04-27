# -*- coding: utf-8 -*-
"""
GAT-based models for Weibo rumor detection.

Includes:
- RootAwareGAT: Uses RootAwareGATConv for source-aware attention
- NodeGatedGATv2: Node-level gating mechanism
- EdgeGatedGATv2: Edge-level gating mechanism
- GATv2: Standard GATv2
- SentimentGATv2: Sentiment-guided GATv2 with multiple modes

Pooling options:
- mean: Simple average pooling (default)
- attention: Learnable attention-based pooling
- multihead_attention: Multi-head attention pooling
"""
import torch
import torch.nn.functional as F
from torch_scatter import scatter_mean
from torch_geometric.nn import GATv2Conv

from model.Weibo.RootAwareGATConv import RootAwareGATConv
from model.Weibo.NodeGatedGATv2Conv import NodeGatedGATv2Conv
from model.Weibo.EdgeGatedGATv2Conv import EdgeGatedGATv2Conv
from model.Weibo.SentimentGATv2Conv import SentimentGATv2Conv
from model.pooling import GraphPooling


def get_root_indices(batch):
    """Get root indices for each graph in a batch.

    Args:
        batch: Batch vector [num_nodes] mapping each node to its graph

    Returns:
        root_indices: Tensor [num_graphs] with index of root node for each graph
    """
    if batch is None:
        return None
    _, counts = torch.unique_consecutive(batch, return_counts=True)
    root_indices = torch.zeros(len(counts), dtype=torch.long, device=batch.device)
    root_indices[1:] = counts.cumsum(0)[:-1]
    return root_indices


class RootAwareGAT(torch.nn.Module):
    """Root-Aware GAT using RootAwareGATConv."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5):
        super(RootAwareGAT, self).__init__()
        self.conv1 = RootAwareGATConv(in_feats, hid_feats, heads=heads, S_dim=in_feats)
        self.conv2 = RootAwareGATConv(hid_feats * heads, out_feats, heads=1, S_dim=in_feats)
        self.dropout = dropout
        self.fc = torch.nn.Linear(out_feats, num_classes)

    def forward(self, data):
        x, edge_index = data.x.float(), data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        # Get root indices and root features
        root_indices = get_root_indices(batch)
        if root_indices is not None:
            S_all = x[root_indices]
        else:
            S_all = x[0:1]

        # First layer
        x = self.conv1(x, edge_index, batch, S_all)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Second layer
        x = self.conv2(x, edge_index, batch, S_all)
        x = F.relu(x)

        # Aggregate to graph-level
        if batch is not None:
            x = scatter_mean(x, batch, dim=0)

        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class BURootAwareGAT(torch.nn.Module):
    """Bottom-Up Root-Aware GAT."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5):
        super(BURootAwareGAT, self).__init__()
        self.conv1 = RootAwareGATConv(in_feats, hid_feats, heads=heads, S_dim=in_feats)
        self.conv2 = RootAwareGATConv(hid_feats * heads, out_feats, heads=1, S_dim=in_feats)
        self.dropout = dropout
        self.fc = torch.nn.Linear(out_feats, num_classes)

    def forward(self, data):
        x, edge_index = data.x.float(), data.BU_edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        # Get root indices and root features
        root_indices = get_root_indices(batch)
        if root_indices is not None:
            S_all = x[root_indices]
        else:
            S_all = x[0:1]

        # First layer
        x = self.conv1(x, edge_index, batch, S_all)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Second layer
        x = self.conv2(x, edge_index, batch, S_all)
        x = F.relu(x)

        # Aggregate to graph-level
        if batch is not None:
            x = scatter_mean(x, batch, dim=0)

        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class NodeGatedGATv2(torch.nn.Module):
    """Node-Gated GATv2 for Top-Down propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5, dropout2=0.3, pooling='mean'):
        super(NodeGatedGATv2, self).__init__()
        self.conv1 = NodeGatedGATv2Conv(in_feats, hid_feats, heads=heads, residual=False)
        self.conv2 = NodeGatedGATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False, residual=True)
        self.dropout = dropout
        self.dropout2 = dropout2
        self.out_feats = out_feats
        # fc layer only used when not part of Bi-directional model
        self.fc = torch.nn.Linear(out_feats, num_classes)
        # Graph pooling
        self.pool = GraphPooling(out_feats, pooling_type=pooling)

    def forward(self, data, return_embedding=False):
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        x = self.conv1(x.float(), edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout2, training=self.training)

        if batch is not None:
            x = self.pool(x, batch)

        if return_embedding:
            return x  # Return embedding for Bi-directional model

        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class BUNodeGatedGATv2(torch.nn.Module):
    """Node-Gated GATv2 for Bottom-Up propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5, dropout2=0.3, pooling='mean'):
        super(BUNodeGatedGATv2, self).__init__()
        self.conv1 = NodeGatedGATv2Conv(in_feats, hid_feats, heads=heads, residual=False)
        self.conv2 = NodeGatedGATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False, residual=True)
        self.dropout = dropout
        self.dropout2 = dropout2
        self.out_feats = out_feats
        self.fc = torch.nn.Linear(out_feats, num_classes)
        # Graph pooling
        self.pool = GraphPooling(out_feats, pooling_type=pooling)

    def forward(self, data, return_embedding=False):
        x, edge_index = data.x, data.BU_edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        x = self.conv1(x.float(), edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout2, training=self.training)

        if batch is not None:
            x = self.pool(x, batch)

        if return_embedding:
            return x  # Return embedding for Bi-directional model

        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class EdgeGatedGATv2(torch.nn.Module):
    """Edge-Gated GATv2 for Top-Down propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5, dropout2=0.3, pooling='mean'):
        super(EdgeGatedGATv2, self).__init__()
        self.conv1 = EdgeGatedGATv2Conv(in_feats, hid_feats, heads=heads)
        self.conv2 = EdgeGatedGATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False)
        self.dropout = dropout
        self.dropout2 = dropout2
        self.out_feats = out_feats
        self.fc = torch.nn.Linear(out_feats, num_classes)
        self.pool = GraphPooling(out_feats, pooling_type=pooling)

    def forward(self, data, return_embedding=False):
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        x = self.conv1(x.float(), edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout2, training=self.training)

        if batch is not None:
            x = self.pool(x, batch)

        if return_embedding:
            return x

        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class BUEdgeGatedGATv2(torch.nn.Module):
    """Edge-Gated GATv2 for Bottom-Up propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5, dropout2=0.3, pooling='mean'):
        super(BUEdgeGatedGATv2, self).__init__()
        self.conv1 = EdgeGatedGATv2Conv(in_feats, hid_feats, heads=heads)
        self.conv2 = EdgeGatedGATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False)
        self.dropout = dropout
        self.dropout2 = dropout2
        self.out_feats = out_feats
        self.fc = torch.nn.Linear(out_feats, num_classes)
        self.pool = GraphPooling(out_feats, pooling_type=pooling)

    def forward(self, data, return_embedding=False):
        x, edge_index = data.x, data.BU_edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        x = self.conv1(x.float(), edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout2, training=self.training)

        if batch is not None:
            x = self.pool(x, batch)

        if return_embedding:
            return x

        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class GATv2(torch.nn.Module):
    """Standard GATv2 for Top-Down propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5, dropout2=0.3, pooling='mean'):
        super(GATv2, self).__init__()
        self.conv1 = GATv2Conv(in_feats, hid_feats, heads=heads)
        self.conv2 = GATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False)
        self.dropout = dropout
        self.dropout2 = dropout2
        self.out_feats = out_feats
        self.fc = torch.nn.Linear(out_feats, num_classes)
        self.pool = GraphPooling(out_feats, pooling_type=pooling)

    def forward(self, data, return_embedding=False):
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        x = self.conv1(x.float(), edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout2, training=self.training)

        if batch is not None:
            x = self.pool(x, batch)

        if return_embedding:
            return x

        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class BUGAT(torch.nn.Module):
    """Standard GATv2 for Bottom-Up propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5, dropout2=0.3, pooling='mean'):
        super(BUGAT, self).__init__()
        self.conv1 = GATv2Conv(in_feats, hid_feats, heads=heads)
        self.conv2 = GATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False)
        self.dropout = dropout
        self.dropout2 = dropout2
        self.out_feats = out_feats
        self.fc = torch.nn.Linear(out_feats, num_classes)
        self.pool = GraphPooling(out_feats, pooling_type=pooling)

    def forward(self, data, return_embedding=False):
        x, edge_index = data.x, data.BU_edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        x = self.conv1(x.float(), edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout2, training=self.training)

        if batch is not None:
            x = self.pool(x, batch)

        if return_embedding:
            return x

        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class BiNodeGatedGATv2(torch.nn.Module):
    """Bi-directional Node-Gated GATv2 combining TD and BU propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5, dropout2=0.3, pooling='mean'):
        super(BiNodeGatedGATv2, self).__init__()
        self.TDrumorGAT = NodeGatedGATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout, dropout2, pooling)
        self.BUrumorGAT = BUNodeGatedGATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout, dropout2, pooling)
        self.fc = torch.nn.Linear(out_feats * 2, num_classes)

    def forward(self, data):
        TD_x = self.TDrumorGAT(data, return_embedding=True)
        BU_x = self.BUrumorGAT(data, return_embedding=True)
        x = torch.cat((BU_x, TD_x), dim=1)
        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class BiEdgeGatedGATv2(torch.nn.Module):
    """Bi-directional Edge-Gated GATv2 combining TD and BU propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5, dropout2=0.3, pooling='mean'):
        super(BiEdgeGatedGATv2, self).__init__()
        self.TDrumorGAT = EdgeGatedGATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout, dropout2, pooling)
        self.BUrumorGAT = BUEdgeGatedGATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout, dropout2, pooling)
        self.fc = torch.nn.Linear(out_feats * 2, num_classes)

    def forward(self, data):
        TD_x = self.TDrumorGAT(data, return_embedding=True)
        BU_x = self.BUrumorGAT(data, return_embedding=True)
        x = torch.cat((BU_x, TD_x), dim=1)
        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class BiGATv2(torch.nn.Module):
    """Bi-directional GATv2 combining TD and BU propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5, dropout2=0.3, pooling='mean'):
        super(BiGATv2, self).__init__()
        self.TDrumorGAT = GATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout, dropout2, pooling)
        self.BUrumorGAT = BUGAT(in_feats, hid_feats, out_feats, num_classes, heads, dropout, dropout2, pooling)
        self.fc = torch.nn.Linear(out_feats * 2, num_classes)

    def forward(self, data):
        TD_x = self.TDrumorGAT(data, return_embedding=True)
        BU_x = self.BUrumorGAT(data, return_embedding=True)
        x = torch.cat((BU_x, TD_x), dim=1)
        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


# Alias for backward compatibility
Net = BiGATv2


# ==================================================================
# Sentiment-Guided GAT Models
# ==================================================================

class SentimentGATv2(torch.nn.Module):
    """Sentiment-Guided GATv2 for Top-Down propagation.

    Args:
        in_feats: Input feature dimension
        hid_feats: Hidden dimension
        out_feats: Output dimension
        num_classes: Number of classes
        heads: Number of attention heads
        dropout: Dropout rate
        sentiment_mode: Sentiment integration mode ('none', 'concat', 'additive', 'multiplicative', 'heuristic')
        lambda1: Weight for direction consistency (heuristic mode)
        lambda2: Weight for intensity (heuristic mode)
        pooling: Graph pooling method ('mean', 'attention', 'multihead_attention')
    """

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5,
                 sentiment_mode='none', lambda1=0.5, lambda2=0.5, pooling='mean'):
        super(SentimentGATv2, self).__init__()
        self.sentiment_mode = sentiment_mode
        self.conv1 = SentimentGATv2Conv(in_feats, hid_feats, heads=heads,
                                        sentiment_mode=sentiment_mode, lambda1=lambda1, lambda2=lambda2)
        self.conv2 = SentimentGATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False,
                                        sentiment_mode=sentiment_mode, lambda1=lambda1, lambda2=lambda2)
        self.dropout = dropout
        self.out_feats = out_feats
        self.fc = torch.nn.Linear(out_feats, num_classes)
        self.pool = GraphPooling(out_feats, pooling_type=pooling)

    def forward(self, data, return_embedding=False):
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        # Get sentiment features if available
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
            x = self.pool(x, batch)

        if return_embedding:
            return x

        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class BUSentimentGATv2(torch.nn.Module):
    """Sentiment-Guided GATv2 for Bottom-Up propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5,
                 sentiment_mode='none', lambda1=0.5, lambda2=0.5, pooling='mean'):
        super(BUSentimentGATv2, self).__init__()
        self.sentiment_mode = sentiment_mode
        self.conv1 = SentimentGATv2Conv(in_feats, hid_feats, heads=heads,
                                        sentiment_mode=sentiment_mode, lambda1=lambda1, lambda2=lambda2)
        self.conv2 = SentimentGATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False,
                                        sentiment_mode=sentiment_mode, lambda1=lambda1, lambda2=lambda2)
        self.dropout = dropout
        self.out_feats = out_feats
        self.fc = torch.nn.Linear(out_feats, num_classes)
        self.pool = GraphPooling(out_feats, pooling_type=pooling)

    def forward(self, data, return_embedding=False):
        x, edge_index = data.x, data.BU_edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        # Get sentiment features if available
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
            x = self.pool(x, batch)

        if return_embedding:
            return x

        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class BiSentimentGATv2(torch.nn.Module):
    """Bi-directional Sentiment-Guided GATv2 combining TD and BU propagation.

    Usage:
        python main.py --model BiSentimentGATv2 --sentiment_mode additive
        python main.py --model BiSentimentGATv2 --sentiment_mode multiplicative
        python main.py --model BiSentimentGATv2 --sentiment_mode heuristic --sentiment_lambda1 0.7
        python main.py --model BiSentimentGATv2 --sentiment_mode additive --pooling attention
    """

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5,
                 sentiment_mode='none', lambda1=0.5, lambda2=0.5, pooling='mean'):
        super(BiSentimentGATv2, self).__init__()
        self.sentiment_mode = sentiment_mode
        self.TDrumorGAT = SentimentGATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout,
                                         sentiment_mode, lambda1, lambda2, pooling)
        self.BUrumorGAT = BUSentimentGATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout,
                                           sentiment_mode, lambda1, lambda2, pooling)
        self.fc = torch.nn.Linear(out_feats * 2, num_classes)

    def forward(self, data):
        TD_x = self.TDrumorGAT(data, return_embedding=True)
        BU_x = self.BUrumorGAT(data, return_embedding=True)
        x = torch.cat((BU_x, TD_x), dim=1)
        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


# ==================================================================
# Combined Sentiment + NodeGated Models
# ==================================================================

class SentimentNodeGatedGATv2(torch.nn.Module):
    """Sentiment-Guided GATv2 with Node-level gating for Top-Down propagation.

    Combines:
    - Sentiment-guided attention (additive/multiplicative/heuristic)
    - Node-level residual gating

    Args:
        use_node_gate: Enable node-level gating on top of sentiment
    """

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5,
                 sentiment_mode='additive', lambda1=0.5, lambda2=0.5, pooling='mean'):
        super(SentimentNodeGatedGATv2, self).__init__()
        self.sentiment_mode = sentiment_mode
        # First layer: no residual (input dim != output dim)
        self.conv1 = SentimentGATv2Conv(in_feats, hid_feats, heads=heads,
                                        sentiment_mode=sentiment_mode, lambda1=lambda1, lambda2=lambda2,
                                        residual=False, use_node_gate=False)
        # Second layer: with residual and node gating
        self.conv2 = SentimentGATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False,
                                        sentiment_mode=sentiment_mode, lambda1=lambda1, lambda2=lambda2,
                                        residual=True, use_node_gate=True)
        self.dropout = dropout
        self.out_feats = out_feats
        self.fc = torch.nn.Linear(out_feats, num_classes)

        # Graph pooling
        self.pool = GraphPooling(out_feats, pooling_type=pooling)

    def forward(self, data, return_embedding=False):
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        # Get sentiment features if available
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
            x = self.pool(x, batch)

        if return_embedding:
            return x

        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class BUSentimentNodeGatedGATv2(torch.nn.Module):
    """Sentiment-Guided GATv2 with Node-level gating for Bottom-Up propagation."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5,
                 sentiment_mode='additive', lambda1=0.5, lambda2=0.5, pooling='mean'):
        super(BUSentimentNodeGatedGATv2, self).__init__()
        self.sentiment_mode = sentiment_mode
        self.conv1 = SentimentGATv2Conv(in_feats, hid_feats, heads=heads,
                                        sentiment_mode=sentiment_mode, lambda1=lambda1, lambda2=lambda2,
                                        residual=False, use_node_gate=False)
        self.conv2 = SentimentGATv2Conv(hid_feats * heads, out_feats, heads=1, concat=False,
                                        sentiment_mode=sentiment_mode, lambda1=lambda1, lambda2=lambda2,
                                        residual=True, use_node_gate=True)
        self.dropout = dropout
        self.out_feats = out_feats
        self.fc = torch.nn.Linear(out_feats, num_classes)

        # Graph pooling
        self.pool = GraphPooling(out_feats, pooling_type=pooling)

    def forward(self, data, return_embedding=False):
        x, edge_index = data.x, data.BU_edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        # Get sentiment features if available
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
            x = self.pool(x, batch)

        if return_embedding:
            return x

        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class BiSentimentNodeGatedGATv2(torch.nn.Module):
    """Bi-directional Sentiment-Guided GATv2 with Node-level gating.

    Combines three mechanisms:
    1. Sentiment-guided attention (additive/multiplicative/heuristic)
    2. Node-level residual gating
    3. Bidirectional propagation (TD + BU)

    Usage:
        python main.py --model BiSentimentNodeGatedGATv2 --sentiment_mode additive
        python main.py --model BiSentimentNodeGatedGATv2 --sentiment_mode additive --pooling attention
    """

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5,
                 sentiment_mode='additive', lambda1=0.5, lambda2=0.5, pooling='mean'):
        super(BiSentimentNodeGatedGATv2, self).__init__()
        self.sentiment_mode = sentiment_mode
        self.TDrumorGAT = SentimentNodeGatedGATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout,
                                                   sentiment_mode, lambda1, lambda2, pooling)
        self.BUrumorGAT = BUSentimentNodeGatedGATv2(in_feats, hid_feats, out_feats, num_classes, heads, dropout,
                                                     sentiment_mode, lambda1, lambda2, pooling)
        self.fc = torch.nn.Linear(out_feats * 2, num_classes)

    def forward(self, data):
        TD_x = self.TDrumorGAT(data, return_embedding=True)
        BU_x = self.BUrumorGAT(data, return_embedding=True)
        x = torch.cat((BU_x, TD_x), dim=1)
        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x
