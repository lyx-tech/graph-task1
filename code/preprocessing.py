import os
import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_undirected

class DataPreprocessor:
    def __init__(self, data_path="D:/VSWorkSpace/Python/graph-task1/data"):
        self.data_path = data_path
        
    def load_dataset(self, name):
        """加载并预处理数据集"""
        if name.lower() in ['cora', 'citeseer']:
            dataset = Planetoid(root=self.data_path, name=name)
        else:
            raise ValueError(f"unknown dataset: {name}")
        
        return dataset

    def preprocess_data(self, data):
        """数据预处理"""
        # 确保边是无向的
        data.edge_index = to_undirected(data.edge_index)
        return data