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


class EdgeGatedGATv2Conv(MessagePassing):
    r"""GATv2 with an additional per-edge sigmoid gate (inspired by GatedGCN).

    For each edge (i→j), two independent scores are computed:

    * **Attention** :math:`\alpha_{ij}` — softmax-normalised over the
      neighbourhood of *i*, controls *relative* importance.
    * **Edge gate** :math:`g_{ij} = \sigma\!\left(\mathbf{a}_g^\top
      \mathrm{LeakyReLU}(\mathbf{W}_l\mathbf{x}_i +
      \mathbf{W}_r\mathbf{x}_j)\right)` — sigmoid, *non-normalised*,
      controls *absolute* flow on each edge independently.

    The aggregated message is:

    .. math::
        \mathbf{x}'_i = \sum_{j \in \mathcal{N}(i)}
        g_{ij} \cdot \alpha_{ij} \cdot \mathbf{\Theta}_t \mathbf{x}_j

    This lets the model shut down entire groups of edges (e.g. 1000 noisy
    replies) without redistributing their weight to other edges, which
    softmax attention alone cannot do.

    Args:
        in_channels (int or tuple): Input feature size(s).
        out_channels (int): Output feature size per head.
        heads (int): Number of attention heads. (default: ``1``)
        concat (bool): Concatenate heads if ``True``, average otherwise.
            (default: ``True``)
        negative_slope (float): LeakyReLU slope. (default: ``0.2``)
        dropout (float): Dropout on attention weights. (default: ``0.0``)
        add_self_loops (bool): Add self-loops to the graph. (default: ``True``)
        edge_dim (int, optional): Edge feature dimensionality. (default: ``None``)
        fill_value: Fill value for self-loop edge features. (default: ``'mean'``)
        bias (bool): Learnable output bias. (default: ``True``)
        share_weights (bool): Share ``W_l`` and ``W_r``. (default: ``False``)
        residual (bool): Learnable residual / skip connection. (default: ``False``)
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
        self.share_weights = share_weights

        in_src = in_channels if isinstance(in_channels, int) else in_channels[0]
        in_dst = in_channels if isinstance(in_channels, int) else in_channels[1]

        self.lin_l = Linear(in_src, heads * out_channels, bias=bias,
                            weight_initializer='glorot')
        if share_weights:
            self.lin_r = self.lin_l
        else:
            self.lin_r = Linear(in_dst, heads * out_channels, bias=bias,
                                weight_initializer='glorot')

        # GATv2 attention vector  (1, H, C)
        self.att = Parameter(torch.empty(1, heads, out_channels))

        # Edge gate vector  (1, H, C)  — separate learnable params from att
        self.gate_vec = Parameter(torch.empty(1, heads, out_channels))

        if edge_dim is not None:
            self.lin_edge = Linear(edge_dim, heads * out_channels, bias=False,
                                   weight_initializer='glorot')
        else:
            self.lin_edge = None

        self.total_out_channels = out_channels * (heads if concat else 1)

        if residual:
            self.res = Linear(in_dst, self.total_out_channels, bias=False,
                              weight_initializer='glorot')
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
        glorot(self.att)
        glorot(self.gate_vec)
        zeros(self.bias)

    # ------------------------------------------------------------------
    # forward overloads (mirrors GATv2Conv signature for type checkers)
    # ------------------------------------------------------------------

    @overload
    def forward(
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Adj,
        edge_attr: OptTensor = None,
        return_attention_weights: NoneType = None,
    ) -> Tensor:
        pass

    @overload
    def forward(  # noqa: F811
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Tensor,
        edge_attr: OptTensor = None,
        return_attention_weights: bool = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        pass

    @overload
    def forward(  # noqa: F811
        self,
        x: Union[Tensor, PairTensor],
        edge_index: SparseTensor,
        edge_attr: OptTensor = None,
        return_attention_weights: bool = None,
    ) -> Tuple[Tensor, SparseTensor]:
        pass

    def forward(  # noqa: F811
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Adj,
        edge_attr: OptTensor = None,
        return_attention_weights: Optional[bool] = None,
    ) -> Union[
        Tensor,
        Tuple[Tensor, Tuple[Tensor, Tensor]],
        Tuple[Tensor, SparseTensor],
    ]:
        H, C = self.heads, self.out_channels

        res: Optional[Tensor] = None

        x_l: OptTensor = None
        x_r: OptTensor = None
        if isinstance(x, Tensor):
            assert x.dim() == 2
            if self.res is not None:
                res = self.res(x)
            x_l = self.lin_l(x).view(-1, H, C)
            x_r = self.lin_r(x).view(-1, H, C) if not self.share_weights else x_l
        else:
            x_l, x_r = x[0], x[1]
            assert x_l.dim() == 2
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
                    edge_index, edge_attr,
                    fill_value=self.fill_value, num_nodes=num_nodes)
            elif isinstance(edge_index, SparseTensor):
                if self.edge_dim is None:
                    edge_index = torch_sparse.set_diag(edge_index)
                else:
                    raise NotImplementedError(
                        "edge_attr and add_self_loops simultaneously is not "
                        "supported for SparseTensor edge_index")

        # edge_updater computes softmax attention weights alpha  (E, H)
        # propagate_type: (x: PairTensor, alpha: Tensor)
        alpha = self.edge_updater(edge_index, x=(x_l, x_r), edge_attr=edge_attr)
        out = self.propagate(edge_index, x=(x_l, x_r), alpha=alpha)

        if self.concat:
            out = out.view(-1, H * C)
        else:
            out = out.mean(dim=1)

        if res is not None:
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

    # ------------------------------------------------------------------
    # edge_update: compute softmax attention weights
    # ------------------------------------------------------------------

    def edge_update(
        self,
        x_j: Tensor,   # source projected  (E, H, C)
        x_i: Tensor,   # target projected  (E, H, C)
        edge_attr: OptTensor,
        index: Tensor,
        ptr: OptTensor,
        dim_size: Optional[int],
    ) -> Tensor:
        e = x_i + x_j  # (E, H, C)

        if edge_attr is not None:
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.view(-1, 1)
            assert self.lin_edge is not None
            edge_attr = self.lin_edge(edge_attr).view(-1, self.heads, self.out_channels)
            e = e + edge_attr

        e = F.leaky_relu(e, self.negative_slope)
        alpha = (e * self.att).sum(dim=-1)          # (E, H)
        alpha = softmax(alpha, index, ptr, dim_size)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return alpha  # (E, H)

    # ------------------------------------------------------------------
    # message: apply edge gate (sigmoid) on top of attention
    # ------------------------------------------------------------------

    def message(self, x_j: Tensor, x_i: Tensor, alpha: Tensor) -> Tensor:
        e = x_i + x_j
        e = F.leaky_relu(e, self.negative_slope)
        gate = torch.sigmoid((e * self.gate_vec).sum(dim=-1))  # (E, H)

        # 存储 gate 统计供外部监控
        self._gate_stats = {
            'mean': gate.mean().item(),
            'std':  gate.std().item(),
            'min':  gate.min().item(),
            'max':  gate.max().item(),
        }

        weight = gate * alpha
        return weight.unsqueeze(-1) * x_j

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, heads={self.heads})')
