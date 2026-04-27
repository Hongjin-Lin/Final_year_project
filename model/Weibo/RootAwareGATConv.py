import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Parameter
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.utils import softmax
from typing import Optional, Tuple

class RootAwareGATConv(MessagePassing):
    r"""
    自定义 GAT 卷积层：
    1. 移除二分图逻辑，仅支持单图输入。
    2. 注意力机制修改为LeakyReLU(a_src * x_j + a_root * S)
       其中 S 是全图唯一的根节点特征。
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 1,
        concat: bool = True,
        negative_slope: float = 0.2,
        dropout: float = 0.0,
        bias: bool = True,
        S_dim: int = 5000,
        **kwargs,
    ):
        # 默认聚合方式为 add
        kwargs.setdefault('aggr', 'add')
        super().__init__(node_dim=0, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout

        # 线性变换：节点特征投影
        self.lin = Linear(in_channels, heads * out_channels, bias=False, weight_initializer='glorot')
        
        # 线性变换：根节点特征投影
        self.lin_S = Linear(S_dim, heads * out_channels, bias=False, weight_initializer='glorot')

        # 注意力向量
        self.att_src = Parameter(torch.empty(1, heads, out_channels))
        self.att_root = Parameter(torch.empty(1, heads, out_channels))

        # 输出偏置
        total_out_channels = out_channels * (heads if concat else 1)
        if bias:
            self.bias = Parameter(torch.empty(total_out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        self.lin.reset_parameters()
        self.lin_S.reset_parameters()
        glorot(self.att_src)
        glorot(self.att_root)
        zeros(self.bias)

    def forward(self, x: Tensor, edge_index: Tensor, batch:Tensor, S_all: Tensor) -> Tensor:
        r"""
        Args:
            x: 节点特征 [N, in_channels]
            edge_index: 边索引 [2, E]
            S_all: 一个batch里面所有的root node feature [Tree_num, S_dim]
        """
        H, C = self.heads, self.out_channels

        # 1. 投影节点特征
        # x_transformed: [N, H, C]
        x_transformed = self.lin(x).view(-1, H, C)

        # 2. 投影全图唯一的 Root 特征
        # S_transformed: [1, H, C]
        S_transformed = self.lin_S(S_all).view(-1, H, C)

        # 3. 预计算注意力分值
        # alpha_src: [N, H] (每个节点作为源节点的分值)
        alpha_src = (x_transformed * self.att_src).sum(dim=-1)
        
        # 4. 计算每个 Root 的 alpha_root
        alpha_root_all = (S_transformed * self.att_root).sum(dim=-1) # [Total_Trees, H]

        # 5. 将 alpha_root 映射回每个节点
        # 这样每个节点都拿到了它所属那棵树的 Root 分值
        # data = data.batch is a long tensor tells us which node belongs to which.
        # e.g. data.batch = [0, 0, 0, 1, 1, 2, 2, 2]
        # PyTorch会遍历data.batch里的每个值，把值为0的填入S[0], 值为1的填入 S[1]。
        # 最终S维度变成了[batch_size, feature_dim]，每一行都填充哪个了节点所属于树的特征
        alpha_root_expanded = alpha_root_all[batch] 
        # 6. 传播
        # 传入 alpha_root_expanded，并在 message 中通过 _i (target) 获取
        out = self.propagate(edge_index, x=x_transformed, 
                            alpha=(alpha_src,alpha_root_expanded))


        # 5. 多头整合
        if self.concat:
            out = out.view(-1, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)

        # 6. 偏置
        if self.bias is not None:
            out = out + self.bias

        return out

    def message(self, x_j: Tensor, alpha_j: Tensor, alpha_i: Tensor, index: Tensor, ptr: Optional[Tensor], dim_size: Optional[int]) -> Tensor:
        # x_j 源节点特征，参与传播的素材
        # alpha_j 是源节点对于目标节点注意力的分值
        # alpha_i 是根节点对于源节点的注意力分值
        #index 记录每条边指向的节点
        
        # 计算注意力权重
        alpha = alpha_j + alpha_i
        alpha = F.leaky_relu(alpha, self.negative_slope)
        
        # Softmax 归一化 利用index把只想同一个目标节点的边都找出来
        alpha = softmax(alpha, index, ptr, dim_size)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        # 加权特征，注意力系数 *源节点特征
        return x_j * alpha.unsqueeze(-1)

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, heads={self.heads})')