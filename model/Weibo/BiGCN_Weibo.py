# -*- coding: utf-8 -*-
"""
BiGCN model for rumor detection.

Bi-directional Graph Convolutional Network with:
- TD (Top-Down): Information flows from root to leaves
- BU (Bottom-Up): Information flows from leaves to root
"""
import torch
import torch.nn.functional as F
import copy
from torch_scatter import scatter_mean
from torch_geometric.nn import GCNConv, GATConv
from model.Weibo import RootAwareGATConv


class SentimentExpander(torch.nn.Module):
    """Expand sentiment from 3-dim to higher dimension.

    This is a trainable module that can be part of the model.
    """

    def __init__(self, out_dim=56):
        super().__init__()
        self.proj = torch.nn.Sequential(
            torch.nn.Linear(3, out_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(out_dim, out_dim)
        )

    def forward(self, sentiment):
        return self.proj(sentiment)


class TDrumorGCN(torch.nn.Module):
    """Top-Down GCN: Information flows from root to leaves."""

    def __init__(self, in_feats, hid_feats, out_feats, dropout=0.5):
        super(TDrumorGCN, self).__init__()
        self.conv1 = GCNConv(in_feats, hid_feats)
        self.conv2 = GCNConv(hid_feats + in_feats, out_feats)
        self.dropout = dropout

    def forward(self, x, edge_index, batch):
        """
        Args:
            x: Node features [num_nodes, in_feats]
            edge_index: TD edge index [2, num_edges]
            batch: Batch vector [num_nodes]
        Returns:
            Graph-level embedding [num_graphs, out_feats + hid_feats]
        """
        x1 = x.float()
        # First layer
        x = self.conv1(x, edge_index)
        x2 = copy.copy(x)

        # Concatenate root embedding with each node
        # Root is always at index 0 within each graph
        if batch is not None:
            # Find root indices (first node of each graph)
            _, counts = torch.unique_consecutive(batch, return_counts=True)
            root_indices = torch.zeros(len(counts), dtype=torch.long, device=x.device)
            root_indices[1:] = counts.cumsum(0)[:-1]
            root_embed = x1[root_indices]
            root_extend = root_embed[batch]  # Broadcast to all nodes
        else:
            root_extend = x1[0:1].expand(x.size(0), -1)

        x = torch.cat((x, root_extend), dim=1)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Second layer
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        if batch is not None:
            root_embed = x2[root_indices]
            root_extend = root_embed[batch]
        else:
            root_extend = x2[0:1].expand(x.size(0), -1)
        x = torch.cat((x, root_extend), dim=1)

        # Aggregate to graph-level
        if batch is not None:
            x = scatter_mean(x, batch, dim=0)
        return x


class BUrumorGCN(torch.nn.Module):
    """Bottom-Up GCN: Information flows from leaves to root."""

    def __init__(self, in_feats, hid_feats, out_feats, dropout=0.5):
        super(BUrumorGCN, self).__init__()
        self.conv1 = GCNConv(in_feats, hid_feats)
        self.conv2 = GCNConv(hid_feats + in_feats, out_feats)
        self.dropout = dropout

    def forward(self, x, BU_edge_index, batch):
        """
        Args:
            x: Node features [num_nodes, in_feats]
            BU_edge_index: BU edge index [2, num_edges] (child -> parent)
            batch: Batch vector [num_nodes]
        Returns:
            Graph-level embedding [num_graphs, out_feats + hid_feats]
        """
        x1 = x.float()
        # First layer
        x = self.conv1(x, BU_edge_index)
        x2 = copy.copy(x)

        # Concatenate root embedding with each node
        if batch is not None:
            _, counts = torch.unique_consecutive(batch, return_counts=True)
            root_indices = torch.zeros(len(counts), dtype=torch.long, device=x.device)
            root_indices[1:] = counts.cumsum(0)[:-1]
            root_embed = x1[root_indices]
            root_extend = root_embed[batch]
        else:
            root_extend = x1[0:1].expand(x.size(0), -1)

        x = torch.cat((x, root_extend), dim=1)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Second layer
        x = self.conv2(x, BU_edge_index)
        x = F.relu(x)

        if batch is not None:
            root_embed = x2[root_indices]
            root_extend = root_embed[batch]
        else:
            root_extend = x2[0:1].expand(x.size(0), -1)
        x = torch.cat((x, root_extend), dim=1)

        # Aggregate to graph-level
        if batch is not None:
            x = scatter_mean(x, batch, dim=0)
        return x


class BiGCN(torch.nn.Module):
    """Bi-directional GCN for rumor detection."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, dropout=0.5):
        super(BiGCN, self).__init__()
        self.TDrumorGCN = TDrumorGCN(in_feats, hid_feats, out_feats, dropout)
        self.BUrumorGCN = BUrumorGCN(in_feats, hid_feats, out_feats, dropout)
        self.fc = torch.nn.Linear((out_feats + hid_feats) * 2, num_classes)

    def forward(self, data):
        """
        Args:
            data: PyG Data object with:
                - x: Node features
                - edge_index: TD edges
                - BU_edge_index: BU edges
                - batch: Batch vector
        Returns:
            Log-softmax predictions [batch_size, num_classes]
        """
        x = data.x
        edge_index = data.edge_index
        BU_edge_index = data.BU_edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        TD_x = self.TDrumorGCN(x, edge_index, batch)
        BU_x = self.BUrumorGCN(x, BU_edge_index, batch)

        # Concatenate TD and BU embeddings
        x = torch.cat((BU_x, TD_x), dim=1)
        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class BiGCNWithExpandedSentiment(torch.nn.Module):
    """BiGCN with trainable sentiment expansion.

    This model expands sentiment from 3-dim to a higher dimension during forward pass,
    allowing the expansion to be trained jointly with the model.
    """

    def __init__(self, content_dim, sentiment_expand_dim, hid_feats, out_feats,
                 num_classes=2, dropout=0.5):
        super().__init__()
        self.sentiment_expander = SentimentExpander(sentiment_expand_dim)
        self.bicgn = BiGCN(content_dim + sentiment_expand_dim, hid_feats, out_feats,
                          num_classes, dropout)

    def forward(self, data):
        # Expand sentiment and concatenate
        if hasattr(data, 'sentiment'):
            expanded_sentiment = self.sentiment_expander(data.sentiment)
            x = torch.cat([data.x, expanded_sentiment], dim=-1)
        else:
            # Fallback: pad with zeros
            batch_size = data.x.size(0)
            expand_dim = self.sentiment_expander.proj[0].out_features
            x = torch.cat([data.x, torch.zeros(batch_size, expand_dim, device=data.x.device)], dim=-1)

        # Create new data object with expanded features
        from torch_geometric.data import Data
        new_data = Data(x=x, edge_index=data.edge_index, BU_edge_index=data.BU_edge_index)
        if hasattr(data, 'batch'):
            new_data.batch = data.batch
        if hasattr(data, 'y'):
            new_data.y = data.y

        return self.bicgn(new_data)


# Alias for backward compatibility
Net = BiGCN


class SourceAwareGAT(torch.nn.Module):
    """Source-Aware GAT using RootAwareGATConv."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5):
        super(SourceAwareGAT, self).__init__()
        self.conv1 = RootAwareGATConv(in_feats, hid_feats, heads=heads, S_dim=in_feats)
        self.conv2 = RootAwareGATConv(hid_feats * heads, out_feats, heads=1, S_dim=in_feats)
        self.dropout = dropout
        self.fc = torch.nn.Linear(out_feats, num_classes)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        # Root is always at index 0
        S = x[0:1]  # [1, in_feats]

        x = self.conv1(x.float(), edge_index, S)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index, S)
        x = F.relu(x)

        # Aggregate to graph-level
        if hasattr(data, 'batch'):
            x = scatter_mean(x, data.batch, dim=0)

        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class GAT(torch.nn.Module):
    """Standard GAT for rumor detection."""

    def __init__(self, in_feats, hid_feats, out_feats, num_classes=2, heads=8, dropout=0.5):
        super(GAT, self).__init__()
        self.conv1 = GATConv(in_feats, hid_feats, heads=heads)
        self.conv2 = GATConv(hid_feats * heads, out_feats, heads=1)
        self.dropout = dropout
        self.fc = torch.nn.Linear(out_feats, num_classes)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        x = self.conv1(x.float(), edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        # Aggregate to graph-level
        if hasattr(data, 'batch'):
            x = scatter_mean(x, data.batch, dim=0)

        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x
