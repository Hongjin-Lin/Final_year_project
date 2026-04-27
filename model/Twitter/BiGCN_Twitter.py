# -*- coding: utf-8 -*-
"""
BiGCN model for Twitter datasets (Twitter15, Twitter16).

Bi-directional Graph Convolutional Network with:
- TD (Top-Down): Information flows from root to leaves
- BU (Bottom-Up): Information flows from leaves to root

Note:
- Uses TF-IDF embeddings (5000 dim) as input
- 4-class classification: NR, FR, TR, UR
"""
import torch
import torch.nn.functional as F
import copy
from torch_scatter import scatter_mean
from torch_geometric.nn import GCNConv, GATConv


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


class TDrumorGAT(torch.nn.Module):
    """Top-Down GAT: Information flows from root to leaves."""

    def __init__(self, in_feats, hid_feats, out_feats, heads=8, dropout=0.6):
        super(TDrumorGAT, self).__init__()
        self.conv1 = GATConv(in_feats, hid_feats, heads=heads, concat=False)
        self.conv2 = GATConv(hid_feats + in_feats, out_feats, heads=heads, concat=False)
        self.dropout = dropout

    def forward(self, x, edge_index, batch):
        x1 = x.float()
        x = self.conv1(x1, edge_index)
        x2 = x.clone()

        # Root enhancement
        if batch is not None:
            _, counts = torch.unique_consecutive(batch, return_counts=True)
            root_indices = torch.zeros(len(counts), dtype=torch.long, device=x.device)
            root_indices[1:] = counts.cumsum(0)[:-1]
            root_embed = x1[root_indices]
            root_extend = root_embed[batch]
        else:
            root_extend = x1[0:1].expand(x.size(0), -1)

        x = torch.cat((x, root_extend), dim=1)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, edge_index)
        x = F.elu(x)

        if batch is not None:
            root_embed = x2[root_indices]
            root_extend = root_embed[batch]
        else:
            root_extend = x2[0:1].expand(x.size(0), -1)
        x = torch.cat((x, root_extend), dim=1)

        if batch is not None:
            x = scatter_mean(x, batch, dim=0)
        return x


class BUrumorGAT(torch.nn.Module):
    """Bottom-Up GAT: Information flows from leaves to root."""

    def __init__(self, in_feats, hid_feats, out_feats, heads=8, dropout=0.6):
        super(BUrumorGAT, self).__init__()
        self.conv1 = GATConv(in_feats, hid_feats, heads=heads, concat=False)
        self.conv2 = GATConv(hid_feats + in_feats, out_feats, heads=heads, concat=False)
        self.dropout = dropout

    def forward(self, x, BU_edge_index, batch):
        x1 = x.float()
        x = self.conv1(x1, BU_edge_index)
        x2 = x.clone()

        # Root enhancement
        if batch is not None:
            _, counts = torch.unique_consecutive(batch, return_counts=True)
            root_indices = torch.zeros(len(counts), dtype=torch.long, device=x.device)
            root_indices[1:] = counts.cumsum(0)[:-1]
            root_embed = x1[root_indices]
            root_extend = root_embed[batch]
        else:
            root_extend = x1[0:1].expand(x.size(0), -1)

        x = torch.cat((x, root_extend), dim=1)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, BU_edge_index)
        x = F.elu(x)

        if batch is not None:
            root_embed = x2[root_indices]
            root_extend = root_embed[batch]
        else:
            root_extend = x2[0:1].expand(x.size(0), -1)
        x = torch.cat((x, root_extend), dim=1)

        if batch is not None:
            x = scatter_mean(x, batch, dim=0)
        return x


class BiGCN(torch.nn.Module):
    """Bi-directional GCN for Twitter rumor detection (4 classes)."""

    def __init__(self, in_feats=5000, hid_feats=64, out_feats=64, num_classes=4, dropout=0.5):
        super(BiGCN, self).__init__()
        self.TDrumorGCN = TDrumorGCN(in_feats, hid_feats, out_feats, dropout)
        self.BUrumorGCN = BUrumorGCN(in_feats, hid_feats, out_feats, dropout)
        self.fc = torch.nn.Linear((out_feats + hid_feats) * 2, num_classes)

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        BU_edge_index = data.BU_edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        TD_x = self.TDrumorGCN(x, edge_index, batch)
        BU_x = self.BUrumorGCN(x, BU_edge_index, batch)

        x = torch.cat((BU_x, TD_x), dim=1)
        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


class BiGAT(torch.nn.Module):
    """Bi-directional GAT for Twitter rumor detection (4 classes)."""

    def __init__(self, in_feats=5000, hid_feats=64, out_feats=64, num_classes=4, heads=8, dropout=0.6):
        super(BiGAT, self).__init__()
        self.TDrumorGAT = TDrumorGAT(in_feats, hid_feats, out_feats, heads, dropout)
        self.BUrumorGAT = BUrumorGAT(in_feats, hid_feats, out_feats, heads, dropout)
        self.fc = torch.nn.Linear((out_feats + hid_feats) * 2, num_classes)

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        BU_edge_index = data.BU_edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        TD_x = self.TDrumorGAT(x, edge_index, batch)
        BU_x = self.BUrumorGAT(x, BU_edge_index, batch)

        x = torch.cat((BU_x, TD_x), dim=1)
        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


# Alias for backward compatibility
Net = BiGCN
