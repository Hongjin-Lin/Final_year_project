# -*- coding: utf-8 -*-
"""
Sentiment-Guided GATv2 Convolution with multiple integration modes.

Modes:
- none: Standard GATv2 (no sentiment)
- concat: Sentiment concatenated to node features (handled externally)
- additive: Sentiment bias added to attention computation
- multiplicative: Sentiment gating on attention weights
- heuristic: Psychology-based sentiment modulation

Reference:
- GATv2: https://arxiv.org/abs/2105.14491
- Sentiment modulation inspired by emotional propagation in rumors
"""
import typing
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Parameter

from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.typing import (
    Adj,
    NoneType,
    OptTensor,
    PairTensor,
    SparseTensor,
    torch_sparse,
)
from torch_geometric.utils import (
    add_self_loops,
    is_torch_sparse_tensor,
    remove_self_loops,
    softmax,
)
from torch_geometric.utils.sparse import set_sparse_value

if typing.TYPE_CHECKING:
    from typing import overload
else:
    from torch.jit import _overload_method as overload


class SentimentGATv2Conv(MessagePassing):
    r"""GATv2 with sentiment-guided attention modulation.

    Supports multiple sentiment integration modes:

    1. **none**: Standard GATv2 without sentiment
    2. **concat**: Sentiment concatenated to features (handled in dataset/model)
    3. **additive**: Sentiment bias in attention:
       :math:`e_{ij} = \vec{a}^T \text{LeakyReLU}(\mathbf{W}[h_i \| h_j] + \lambda \mathbf{V}s_j)`
    4. **multiplicative**: Sentiment gating:
       :math:`e_{ij} = \text{GATv2}(h_i, h_j) \times \sigma(\mathbf{U}s_j)`
    5. **heuristic**: Psychology-based modulation:
       :math:`e_{sent} = \lambda_1 A_{dir} + \lambda_2 A_{int}`
       where :math:`A_{dir} = |pol(u) \cdot pol(S)|` and :math:`A_{int} = 1 - p_{neu}(u)`

    Args:
        in_channels: Input feature dimension
        out_channels: Output feature dimension per head
        heads: Number of attention heads
        sentiment_mode: Sentiment integration mode
        lambda1: Weight for direction consistency (heuristic mode)
        lambda2: Weight for intensity (heuristic mode)
    """

    def __init__(
        self,
        in_channels: Union[int, Tuple[int, int]],
        out_channels: int,
        heads: int = 1,
        concat: bool = True,
        negative_slope: float = 0.2,
        dropout: float = 0.0,
        add_self_loops: bool = True,
        edge_dim: Optional[int] = None,
        fill_value: Union[float, Tensor, str] = 'mean',
        bias: bool = True,
        share_weights: bool = False,
        residual: bool = False,
        sentiment_mode: str = 'none',
        lambda1: float = 0.5,
        lambda2: float = 0.5,
        use_node_gate: bool = False,
        **kwargs,
    ):
        super().__init__(node_dim=0, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.add_self_loops = add_self_loops
        self.edge_dim = edge_dim
        self.fill_value = fill_value
        self.residual = residual
        self.share_weights = share_weights
        self.sentiment_mode = sentiment_mode
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.use_node_gate = use_node_gate

        # Standard GATv2 linear layers
        if isinstance(in_channels, int):
            self.lin_l = Linear(in_channels, heads * out_channels, bias=bias,
                                weight_initializer='glorot')
            if share_weights:
                self.lin_r = self.lin_l
            else:
                self.lin_r = Linear(in_channels, heads * out_channels,
                                    bias=bias, weight_initializer='glorot')
        else:
            self.lin_l = Linear(in_channels[0], heads * out_channels,
                                bias=bias, weight_initializer='glorot')
            if share_weights:
                self.lin_r = self.lin_l
            else:
                self.lin_r = Linear(in_channels[1], heads * out_channels,
                                    bias=bias, weight_initializer='glorot')

        # Attention parameter
        self.att = Parameter(torch.empty(1, heads, out_channels))

        # Edge feature projection
        if edge_dim is not None:
            self.lin_edge = Linear(edge_dim, heads * out_channels, bias=False,
                                   weight_initializer='glorot')
        else:
            self.lin_edge = None

        # Sentiment-specific parameters
        # Initialize both to None first
        self.lin_sent = None
        self.lin_gate = None
        self.lin_node_gate = None

        if sentiment_mode == 'additive':
            # Linear projection for sentiment bias
            self.lin_sent = Linear(3, heads * out_channels, bias=False,
                                   weight_initializer='glorot')
        elif sentiment_mode == 'multiplicative':
            # Gate projection: sentiment -> scalar per head
            self.lin_gate = Linear(3, heads, bias=True,
                                   weight_initializer='glorot')

        self.total_out_channels = out_channels * (heads if concat else 1)

        # Node-level gating (combines with residual)
        if use_node_gate and residual:
            self.lin_node_gate = Linear(self.total_out_channels * 2, self.total_out_channels,
                                        bias=True, weight_initializer='glorot')

        if residual:
            self.res = Linear(
                in_channels if isinstance(in_channels, int) else in_channels[1],
                self.total_out_channels,
                bias=False,
                weight_initializer='glorot',
            )
        else:
            self.register_parameter('res', None)

        if bias:
            self.bias = Parameter(torch.empty(self.total_out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        self.lin_l.reset_parameters()
        self.lin_r.reset_parameters()
        if self.lin_edge is not None:
            self.lin_edge.reset_parameters()
        if self.res is not None:
            self.res.reset_parameters()
        if self.lin_sent is not None:
            self.lin_sent.reset_parameters()
        if self.lin_gate is not None:
            self.lin_gate.reset_parameters()
        if self.lin_node_gate is not None:
            self.lin_node_gate.reset_parameters()
        glorot(self.att)
        zeros(self.bias)

    # ------------------------------------------------------------------
    # Forward overloads
    # ------------------------------------------------------------------

    @overload
    def forward(
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Adj,
        sentiment: OptTensor = None,
        root_sentiment: OptTensor = None,
        edge_attr: OptTensor = None,
        return_attention_weights: NoneType = None,
    ) -> Tensor:
        pass

    @overload
    def forward(
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Tensor,
        sentiment: OptTensor = None,
        root_sentiment: OptTensor = None,
        edge_attr: OptTensor = None,
        return_attention_weights: bool = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        pass

    def forward(
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Adj,
        sentiment: OptTensor = None,
        root_sentiment: OptTensor = None,
        edge_attr: OptTensor = None,
        return_attention_weights: Optional[bool] = None,
    ) -> Union[Tensor, Tuple[Tensor, Tuple[Tensor, Tensor]]]:
        r"""Forward pass.

        Args:
            x: Node features
            edge_index: Edge indices
            sentiment: Sentiment features per node (num_nodes, 3)
            root_sentiment: Root sentiment for each graph (num_graphs, 3)
            edge_attr: Edge features
            return_attention_weights: Whether to return attention weights
        """
        H, C = self.heads, self.out_channels

        res: Optional[Tensor] = None

        x_l: OptTensor = None
        x_r: OptTensor = None
        if isinstance(x, Tensor):
            assert x.dim() == 2

            if self.res is not None:
                res = self.res(x)

            x_l = self.lin_l(x).view(-1, H, C)
            if self.share_weights:
                x_r = x_l
            else:
                x_r = self.lin_r(x).view(-1, H, C)
        else:
            x_l, x_r = x[0], x[1]
            assert x[0].dim() == 2

            if x_r is not None and self.res is not None:
                res = self.res(x_r)

            x_l = self.lin_l(x_l).view(-1, H, C)
            if x_r is not None:
                x_r = self.lin_r(x_r).view(-1, H, C)

        assert x_l is not None
        assert x_r is not None

        if self.add_self_loops:
            if isinstance(edge_index, Tensor):
                num_nodes = x_l.size(0)
                if x_r is not None:
                    num_nodes = min(num_nodes, x_r.size(0))
                edge_index, edge_attr = remove_self_loops(edge_index, edge_attr)
                edge_index, edge_attr = add_self_loops(
                    edge_index, edge_attr, fill_value=self.fill_value,
                    num_nodes=num_nodes)
            elif isinstance(edge_index, SparseTensor):
                if self.edge_dim is None:
                    edge_index = torch_sparse.set_diag(edge_index)
                else:
                    raise NotImplementedError

        # Compute attention weights
        alpha = self.edge_updater(edge_index, x=(x_l, x_r),
                                  sentiment=sentiment,
                                  edge_attr=edge_attr)

        # Get edge indices for message passing
        # edge_index[0] = source nodes, edge_index[1] = target nodes
        if isinstance(edge_index, Tensor):
            source_idx = edge_index[0]
        else:
            source_idx = None

        # Propagate with sentiment modulation
        out = self.propagate(edge_index, x=(x_l, x_r), alpha=alpha,
                            sentiment=sentiment, root_sentiment=root_sentiment,
                            source_idx=source_idx)

        if self.concat:
            out = out.view(-1, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)

        # Apply node-level gating if enabled (combines with residual)
        if self.use_node_gate and res is not None:
            # Compute gate: z = sigmoid(W * [res || out])
            gate_input = torch.cat([res, out], dim=-1)
            z = torch.sigmoid(self.lin_node_gate(gate_input))
            # Gated residual: out = (1-z) * res + z * out
            out = (1 - z) * res + z * out
        elif res is not None:
            out = out + res

        if self.bias is not None:
            out = out + self.bias

        if isinstance(return_attention_weights, bool):
            if isinstance(edge_index, Tensor):
                if is_torch_sparse_tensor(edge_index):
                    adj = set_sparse_value(edge_index, alpha)
                    return out, (adj, alpha)
                else:
                    return out, (edge_index, alpha)
            elif isinstance(edge_index, SparseTensor):
                return out, edge_index.set_value(alpha, layout='coo')
        else:
            return out

    def edge_update(
        self,
        x_j: Tensor,
        x_i: Tensor,
        sentiment: OptTensor,
        edge_attr: OptTensor,
        index: Tensor,
        ptr: OptTensor,
        dim_size: Optional[int],
    ) -> Tensor:
        """Compute attention scores with optional sentiment bias.

        Args:
            x_j: Source node features (projected)
            x_i: Target node features (projected)
            sentiment: Sentiment features per node
            edge_attr: Edge features
            index: Target node indices for each edge (for softmax)
        """

        # Base attention computation
        e = x_i + x_j

        if edge_attr is not None:
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.view(-1, 1)
            assert self.lin_edge is not None
            edge_attr = self.lin_edge(edge_attr).view(-1, self.heads, self.out_channels)
            e = e + edge_attr

        # Additive sentiment bias: use target node sentiment (index)
        # In GATv2, we compute attention from target i to source j
        # The sentiment bias is added based on the target node's sentiment
        if self.sentiment_mode == 'additive' and sentiment is not None:
            # index = target node indices for each edge
            sentiment_i = sentiment[index]  # (num_edges, 3)
            sent_bias = self.lin_sent(sentiment_i)  # (num_edges, heads * out_channels)
            sent_bias = sent_bias.view(-1, self.heads, self.out_channels)
            e = e + sent_bias

        e = F.leaky_relu(e, self.negative_slope)
        alpha = (e * self.att).sum(dim=-1)
        alpha = softmax(alpha, index, ptr, dim_size)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        return alpha

    def message(
        self,
        x_j: Tensor,
        x_i: Tensor,
        alpha: Tensor,
        sentiment: OptTensor,
        root_sentiment: OptTensor,
        source_idx: OptTensor,
    ) -> Tensor:
        """Apply sentiment modulation to messages.

        Args:
            x_j: Source node features
            x_i: Target node features
            alpha: Attention weights
            sentiment: Sentiment features per node
            root_sentiment: Root sentiment for each graph
            source_idx: Source node indices for each edge
        """

        if self.sentiment_mode == 'multiplicative' and sentiment is not None and source_idx is not None:
            # Get sentiment for source nodes (the nodes being aggregated from)
            sentiment_j = sentiment[source_idx]  # (num_edges, 3)
            gate = torch.sigmoid(self.lin_gate(sentiment_j))  # (num_edges, heads)
            alpha = alpha * gate

        elif self.sentiment_mode == 'heuristic' and sentiment is not None and root_sentiment is not None and source_idx is not None:
            # Compute sentiment modulation based on source node sentiment
            sentiment_j = sentiment[source_idx]  # (num_edges, 3)

            # Polarity: pos - neg
            pol_j = sentiment_j[:, 2] - sentiment_j[:, 0]  # (num_edges,)

            # Root polarity
            # root_sentiment shape: (num_graphs, 3) or (3,)
            if root_sentiment.dim() == 2:
                # For batched graphs, use mean root sentiment
                root_pol = root_sentiment[:, 2] - root_sentiment[:, 0]  # (num_graphs,)
                root_pol = root_pol.mean()  # scalar
            else:
                root_pol = root_sentiment[2] - root_sentiment[0]

            # Direction consistency: high when aligned OR opposed
            A_dir = torch.abs(pol_j * root_pol)

            # Intensity: 1 - neutral (higher for emotional content)
            A_int = 1 - sentiment_j[:, 1]

            # Combined modulation
            modulation = self.lambda1 * A_dir + self.lambda2 * A_int
            alpha = alpha * modulation.unsqueeze(-1)

        return x_j * alpha.unsqueeze(-1)

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, heads={self.heads}, '
                f'sentiment_mode={self.sentiment_mode})')
