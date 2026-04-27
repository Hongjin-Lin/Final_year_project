# -*- coding: utf-8 -*-
"""
Graph Pooling Modules for rumor detection.

Supports multiple pooling strategies:
- mean: Simple average pooling (baseline)
- attention: Learnable attention-based pooling
- multihead_attention: Multi-head attention pooling for diverse importance patterns

Usage:
    from model.pooling import GraphPooling

    pool = GraphPooling(hidden_dim, pooling_type='attention')
    graph_emb = pool(node_emb, batch)
"""
import torch
import torch.nn as nn
from torch_scatter import scatter_mean, scatter_softmax, scatter_add


class AttentionPooling(nn.Module):
    """
    Attention-based graph pooling.

    Learns to weight each node's contribution to the graph representation.

    Formula:
        alpha_i = softmax(q^T * h_i)  (within each graph)
        h_G = sum_i(alpha_i * h_i)
    """

    def __init__(self, hidden_dim):
        super().__init__()
        # MLP to compute attention scores
        self.gate_nn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x, batch):
        """
        Args:
            x: [num_nodes, hidden_dim] Node embeddings
            batch: [num_nodes] Batch index for each node
        Returns:
            [num_graphs, hidden_dim] Graph embeddings
        """
        # Compute attention scores
        scores = self.gate_nn(x).squeeze(-1)  # [num_nodes]

        # Softmax within each graph
        alpha = scatter_softmax(scores, batch, dim=0)  # [num_nodes]

        # Weighted sum
        return scatter_add(alpha.unsqueeze(-1) * x, batch, dim=0)


class MultiHeadAttentionPooling(nn.Module):
    """
    Multi-head attention pooling.

    Uses multiple attention heads to capture different importance patterns:
    - Head 1: May focus on root node importance
    - Head 2: May focus on sentiment intensity
    - Head 3: May focus on structural position
    - etc.

    Formula:
        For each head h:
            alpha_i^h = softmax(q_h^T * h_i)
            g^h = sum_i(alpha_i^h * h_i)
        h_G = concat(g^1, g^2, ..., g^H) or mean(g^1, ..., g^H)
    """

    def __init__(self, hidden_dim, num_heads=4, concat=True):
        super().__init__()
        self.num_heads = num_heads
        self.concat = concat
        self.hidden_dim = hidden_dim

        # Each head has its own gate network
        self.gate_nns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                nn.ReLU(),
                nn.Linear(hidden_dim // 4, 1)
            ) for _ in range(num_heads)
        ])

        # Output projection if concatenating
        if concat:
            # Concatenated output: hidden_dim * num_heads -> hidden_dim
            self.out_proj = nn.Linear(hidden_dim * num_heads, hidden_dim)
        else:
            self.out_proj = None

    def forward(self, x, batch):
        """
        Args:
            x: [num_nodes, hidden_dim] Node embeddings
            batch: [num_nodes] Batch index for each node
        Returns:
            [num_graphs, hidden_dim] Graph embeddings
        """
        head_outputs = []

        for gate_nn in self.gate_nns:
            # Compute attention scores for this head
            scores = gate_nn(x).squeeze(-1)  # [num_nodes]

            # Softmax within each graph
            alpha = scatter_softmax(scores, batch, dim=0)  # [num_nodes]

            # Weighted sum
            head_out = scatter_add(alpha.unsqueeze(-1) * x, batch, dim=0)
            head_outputs.append(head_out)

        if self.concat:
            # Concatenate all heads and project
            out = torch.cat(head_outputs, dim=-1)  # [num_graphs, hidden_dim]
            return self.out_proj(out)
        else:
            # Average across heads
            return torch.stack(head_outputs, dim=0).mean(dim=0)


class GraphPooling(nn.Module):
    """
    Unified graph pooling interface.

    Supports multiple pooling strategies with a single interface.

    Args:
        hidden_dim: Dimension of node embeddings
        pooling_type: One of ['mean', 'attention', 'multihead_attention']
        num_heads: Number of attention heads (only for multihead_attention)
        concat: Whether to concatenate heads (only for multihead_attention)
    """

    POOLING_TYPES = ['mean', 'attention', 'multihead_attention']

    def __init__(self, hidden_dim, pooling_type='mean', num_heads=4, concat=True):
        super().__init__()

        if pooling_type not in self.POOLING_TYPES:
            raise ValueError(f"Unknown pooling type: {pooling_type}. "
                           f"Choose from {self.POOLING_TYPES}")

        self.pooling_type = pooling_type
        self.hidden_dim = hidden_dim

        if pooling_type == 'attention':
            self.pool = AttentionPooling(hidden_dim)
        elif pooling_type == 'multihead_attention':
            self.pool = MultiHeadAttentionPooling(hidden_dim, num_heads, concat)
        else:
            self.pool = None  # Use scatter_mean directly

    def forward(self, x, batch):
        """
        Args:
            x: [num_nodes, hidden_dim] Node embeddings
            batch: [num_nodes] Batch index for each node
        Returns:
            [num_graphs, hidden_dim] Graph embeddings
        """
        if self.pool is None:
            return scatter_mean(x, batch, dim=0)
        return self.pool(x, batch)

    def get_attention_weights(self, x, batch):
        """
        Get attention weights for visualization (only for attention pooling).

        Returns:
            alpha: [num_nodes] Attention weights, or None for mean pooling
        """
        if self.pooling_type == 'mean':
            return None

        if self.pooling_type == 'attention':
            scores = self.pool.gate_nn(x).squeeze(-1)
            return scatter_softmax(scores, batch, dim=0)

        # Multi-head: return mean attention across heads
        all_alphas = []
        for gate_nn in self.pool.gate_nns:
            scores = gate_nn(x).squeeze(-1)
            alpha = scatter_softmax(scores, batch, dim=0)
            all_alphas.append(alpha)

        return torch.stack(all_alphas, dim=-1).mean(dim=-1)

    def __repr__(self):
        return f"GraphPooling(hidden_dim={self.hidden_dim}, type={self.pooling_type})"
