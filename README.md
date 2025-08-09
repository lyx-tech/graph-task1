# 任务一：节点分类

## 一、实验概述

### 1.1 实验背景

图神经网络(GNN)是处理图结构数据的强大工具，在节点分类、链接预测等任务上表现出色。本实验基于PyTorch Geometric框架，实现了四种主流GNN模型(GCN、GAT、GraphSAGE和GIN)在Cora和Citeseer学术引用网络上的节点分类任务，并对比了全图训练与子图采样的性能差异。

### 1.2 实验目标

（1）实现基于GCN、GAT、GraphSAGE和GIN的节点分类模型

（2）在Cora和Citeseer数据集上进行测试

（3）对比全图训练与子图采样的准确率和训练效率

（4）分析不同GNN模型的性能差异

## 二、实验设计与实现

### 2.1 数据预处理

Cora，CiteSeer是文献引用网络数据集。都是一张无向图，节点代表文件（论文文献），边代表引用关系，标签在节点上，属于多分类任务。Cora数据集包含2708个节点，5429条边，标签共7个类别，特征维度是1433维；CiteSeer数据集包含3312个节点，4723条边，标签共7个类别，特征维度是3703维。原任务还需要Flickr数据集，应获取PyG对其进行图结构转换后的数据集，但由于官方地址打不开，也未找到其它来源，本实验采用Cora和CiteSeer数据集。

使用PyG内置的Planetoid加载器加载数据（自动划分训练集、验证集、测试集），并将图转换为无向图，确保对称的邻接关系

### 2.2 配置参数

训练轮次为200，学习率为0.01，权重衰减5e-4

```
class Config:
    # 数据集配置
    DATASET_NAMES = ['Cora', 'Citeseer']  # 同时运行两个数据集
    DATA_PATH = "D:/VSWorkSpace/Python/graph-task1/data"

    # 模型配置
    MODEL_TYPES = ['gcn', 'gat', 'sage', 'gin']  # 对比所有模型
    HIDDEN_CHANNELS = 128
    NUM_LAYERS = 2
    HEADS = 8
    DROPOUT = 0.5

    # 训练配置
    EPOCHS = 200
    LR = 0.01
    WEIGHT_DECAY = 5e-4

    # 设备配置
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 随机种子
    SEED = 21
```

### 2.3 GNN模型

GNN类实现了四种GNN模型的统一接口：

所有GNN层均来自 `torch_geometric.nn` 模块

```
class GNN(torch.nn.Module):
    def __init__(self, model_type, in_channels, hidden_channels, out_channels, 
                 num_layers=2, heads=8, dropout=0.5):
        super().__init__()
        self.model_type = model_type
        self.dropout = dropout
        self.convs = torch.nn.ModuleList()

        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels
            out_dim = out_channels if i == num_layers - 1 else hidden_channels

            if model_type == 'gcn':
                conv = GCNConv(in_dim, out_dim)
            elif model_type == 'gat':
                if i == num_layers - 1:
                    conv = GATConv(in_dim, out_dim, heads=1, dropout=dropout)
                else:
                    assert hidden_channels % heads == 0
                    conv = GATConv(in_dim, hidden_channels//heads, heads=heads, dropout=dropout)
            elif model_type == 'sage':
                conv = SAGEConv(in_dim, out_dim)
            elif model_type == 'gin':
                nn = torch.nn.Sequential(
                    Linear(in_dim, out_dim),
                    torch.nn.ReLU(),
                    Linear(out_dim, out_dim)
                )
                conv = GINConv(nn)
            else:
                raise ValueError(f"未知模型类型: {model_type}")
            self.convs.append(conv)

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return F.log_softmax(x, dim=-1)
```

#### 2.3.1 GCN

GCN 是对CNN在图论上的自然推广，GCN 是谱图卷积的局部一阶近似，通过邻域节点特征的加权平均传播信息。网络中间的每一个隐藏层可以写成下面的非线性函数，A是邻接矩阵。

$$
H^{(l+1)}=f(H^{l},A)=σ\Big(\hat{D}^{−1/2}\hat{A}\hat{D}^{−1/2}H^{(l)}W^{(l)}\Big)
$$

#### 2.3.2 GAT

GAT 是对传统图卷积的注意力机制扩展，通过动态学习邻居节点的重要性权重，替代GCN中固定的归一化邻接矩阵。每个节点通过注意力机制自适应地聚焦于最相关的邻居。

对于节点 i 和其邻居 j∈N(i)，注意力系数计算为：

$$
α_{ij}​=softmax_j​(LeakyReLU(a^T[Wh_i​∥Wh_j​]))
$$

其中 W 是共享权重矩阵，a 是注意力向量，|| 表示拼接。节点特征更新公式为：

$$
h_i^′​=σ\Big(\sum_{​j∈N(i)}α_{ij}​Wh_j​​\Big)
$$

#### 2.3.3 GraphSAGE

GraphSAGE 是图神经网络的归纳式学习方法，通过对邻居节点采样和聚合（而非全图传播）生成节点嵌入，解决了GCN的直推式限制，适用于动态增长的大规模图。

对于节点v，每层的特征更新分为两步：

1. 聚合邻居：
   
   $h_{N_{(v)}}^k​←AGGREGATE_k​(\lbrace h_u^{k−1}​,∀u∈N(v)\rbrace)$
   其中 AGGREGATE 可以是均值、池化或LSTM。

2. 组合自身与邻居：
   $h_v^k​←σ\Big(W^k⋅[h_v^{k−1}​∥h_{N_{(v)}}^k​]\Big)$

#### 2.3.4 GIN

GIN 是基于图同构测试理论设计的模型，通过多层感知机（MLP）和中心节点加权聚合邻居特征。

每层的更新公式为：

$h_v^k​=MLP^k​\Big((1+ϵ^k)⋅h_v^{k−1}​+\sum_{u∈N(v)}​h_u^{k−1}\Big)​​$

其中 ϵ 是可学习的缩放系数，MLP 是多层感知机。

## 三、实验结果

1. **模型性能对比**：
   
   GCN在两个数据集上表现稳定，训练效率最高；GIN在子图训练模式下表现提升明显，说明其适合批次训练；GraphSAGE在子图训练时速度明显提升。

2. **训练方式对比**：
   
   在Cora上，多数模型子图训练准确率略有提升，但时间开销增加。在更大的Citeseer数据集上，子图训练实现了1.3-2.1倍的速度提升。GIN模型从子图训练中受益最大，准确率提升显著

![e000dfdc-27ce-461c-ac5e-84590ac8bd49](D:\xwechat_files\wxid_ibguko4logw522_e810\temp\InputTemp\e000dfdc-27ce-461c-ac5e-84590ac8bd49.png)
