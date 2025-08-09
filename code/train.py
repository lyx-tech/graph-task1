import time
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch_geometric.loader import NeighborLoader
from sklearn.metrics import accuracy_score

class Trainer:
    def __init__(self, model, data, optimizer, criterion, device):
        self.model = model
        self.data = data
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.full_graph_metrics = {
            'train_losses': [],
            'val_accs': [],
            'test_accs': []
        }
        self.subgraph_metrics = {
            'train_losses': [],
            'val_accs': [],
            'test_accs': []
        }
        
    def train_full_graph(self):
        self.model.train()
        self.optimizer.zero_grad()
        out = self.model(self.data.x, self.data.edge_index)
        loss = self.criterion(out[self.data.train_mask], self.data.y[self.data.train_mask])
        loss.backward()
        self.optimizer.step()
        return loss.item()
    
    def train_batch(self, train_loader):
        self.model.train()
        total_loss = 0
        for batch in train_loader:  # batch是一个Data对象
            # 将数据传输到设备
            batch = batch.to(self.device)
            self.optimizer.zero_grad()
            # 使用batch内的节点特征和边信息
            out = self.model(batch.x, batch.edge_index)
            # 计算损失时只需要原始batch节点的预测（排除采样到的邻居节点）
            loss = self.criterion(out[:batch.batch_size], batch.y[:batch.batch_size])
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(train_loader)
    
    def evaluate(self, mask, subgraph_loader=None):
        self.model.eval()
        if subgraph_loader is None:
            # 全图评估
            with torch.no_grad():
                out = self.model(self.data.x, self.data.edge_index)
                pred = out.argmax(dim=-1)
                pred, y = pred[mask], self.data.y[mask]
            return accuracy_score(y.cpu(), pred.cpu())
        else:
            # 批次评估
            y_true, y_pred = [], []
            for batch in subgraph_loader:
                batch = batch.to(self.device)
                out = self.model(batch.x, batch.edge_index)
                pred = out[:batch.batch_size].argmax(dim=-1)
                y_true.append(batch.y[:batch.batch_size].cpu())
                y_pred.append(pred.cpu())
            y_true = torch.cat(y_true)
            y_pred = torch.cat(y_pred)
            return accuracy_score(y_true, y_pred)
    
    def run_comparison(self, epochs=200):
        """同时运行全图和子图训练并进行对比"""
        train_loader = NeighborLoader(
            self.data,
            num_neighbors=[25,10], 
            batch_size=64,
            input_nodes=self.data.train_mask,
            shuffle=True
        )
        subgraph_loader = NeighborLoader(
            self.data,
            num_neighbors=[25,10], 
            batch_size=256, 
            shuffle=False
        )
        
        # 训练两个模式
        print("\n=== Training Full Graph ===")
        full_results = self._train_loop(epochs, batch_training=False)
        
        print("\n=== Training with Subgraph Sampling ===")
        subgraph_results = self._train_loop(epochs, batch_training=True, 
                                          train_loader=train_loader, 
                                          subgraph_loader=subgraph_loader)
        
        return {
            'full': full_results,
            'subgraph': subgraph_results
        }
    
    def _train_loop(self, epochs, batch_training, train_loader=None, subgraph_loader=None):
        """统一的训练循环"""
        best_val_acc = 0
        test_acc = 0
        train_times = []
        metrics = {
            'train_losses': [],
            'val_accs': [],
            'test_accs': []
        }
        
        for epoch in range(1, epochs + 1):
            start_time = time.time()
            
            if batch_training:
                loss = self.train_batch(train_loader)
            else:
                loss = self.train_full_graph()
            
            metrics['train_losses'].append(loss)
            train_time = time.time() - start_time
            train_times.append(train_time)
            
            # 验证和测试
            if batch_training:
                val_acc = self.evaluate(self.data.val_mask, subgraph_loader)
                current_test_acc = self.evaluate(self.data.test_mask, subgraph_loader)
            else:
                val_acc = self.evaluate(self.data.val_mask)
                current_test_acc = self.evaluate(self.data.test_mask)
            
            metrics['val_accs'].append(val_acc)
            metrics['test_accs'].append(current_test_acc)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                test_acc = current_test_acc
            
            if epoch % 10 == 0:
                mode = "Subgraph" if batch_training else "FullGraph"
                print(f'{mode} Epoch: {epoch:03d}, Loss: {loss:.4f}, Val: {val_acc:.4f}, Test: {current_test_acc:.4f}, Time: {train_time:.2f}s')
        
        return {
            'val_acc': best_val_acc,
            'test_acc': test_acc,
            'avg_train_time': np.mean(train_times),
            **metrics
        }