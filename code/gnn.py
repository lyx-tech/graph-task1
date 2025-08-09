import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GINConv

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