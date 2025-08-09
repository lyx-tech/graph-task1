import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from gnn import GNN
from preprocessing import DataPreprocessor
from train import Trainer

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

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

def plot_model_comparison(results, dataset_name,save_dir):
    """绘制模型对比图"""
    plt.figure(figsize=(15, 5))
    
    # 1. 测试准确率柱状图
    plt.subplot(1, 3, 1)
    for i, (model, res) in enumerate(results.items()):
        plt.bar(i, res['test_acc'], label=model.upper())
    plt.xticks(range(len(results)), [m.upper() for m in results.keys()])
    plt.ylabel('Test Accuracy')
    plt.title(f'{dataset_name} - Test Accuracy Comparison')
    plt.ylim(0, 1)
    
    # 2. 训练损失曲线
    plt.subplot(1, 3, 2)
    for model, res in results.items():
        plt.plot(res['train_losses'], label=model.upper())
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{dataset_name} - Training Loss')
    plt.legend()
    
    # 3. 测试准确率曲线
    plt.subplot(1, 3, 3)
    for model, res in results.items():
        plt.plot(res['test_accs'], label=model.upper())
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title(f'{dataset_name} - Test Accuracy Progress')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir,f'model_comparison_{dataset_name}.png'))
    plt.close()

def plot_training_comparison(full_res, subgraph_res, dataset_name, model_type, save_dir):
    """绘制训练方式对比图"""
    plt.figure(figsize=(15, 5))
    
    # 1. 训练损失对比
    plt.subplot(1, 3, 1)
    plt.plot(full_res['train_losses'], label='Full Graph')
    plt.plot(subgraph_res['train_losses'], label='Subgraph')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Training Loss Comparison\n{model_type.upper()} on {dataset_name}')
    plt.legend()
    
    # 2. 验证准确率对比
    plt.subplot(1, 3, 2)
    plt.plot(full_res['val_accs'], label='Full Graph')
    plt.plot(subgraph_res['val_accs'], label='Subgraph')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy')
    plt.title(f'Validation Accuracy Comparison\n{model_type.upper()} on {dataset_name}')
    plt.legend()
    
    # 3. 测试准确率对比
    plt.subplot(1, 3, 3)
    plt.plot(full_res['test_accs'], label='Full Graph')
    plt.plot(subgraph_res['test_accs'], label='Subgraph')
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy')
    plt.title(f'Test Accuracy Comparison\n{model_type.upper()} on {dataset_name}')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir,f'training_mode_comparison_{model_type}_{dataset_name}.png'))
    plt.close()

class ExperimentRunner:
    def __init__(self):
        self.config = Config()
        set_seed(self.config.SEED)
        self.preprocessor = DataPreprocessor(self.config.DATA_PATH)
        self.results = {}
        self.device = self.config.DEVICE

    def run_all_datasets(self):
        """一次性运行所有数据集的实验"""
        for dataset_name in self.config.DATASET_NAMES:
            print(f"\n{'='*50}")
            print(f"Starting {dataset_name} experiments")
            print(f"{'='*50}")
            
            self.results[dataset_name] = self._run_single_dataset(dataset_name)
        
        self._save_results()
        self._print_final_summary()
        return self.results

    def _run_single_dataset(self, dataset_name):
        """运行单个数据集的完整实验"""
        dataset = self.preprocessor.load_dataset(dataset_name)
        data = dataset[0].to(self.device)
        
        dataset_results = {
            'full_graph': {},
            'subgraph': {},
            'metadata': {
                'num_nodes': data.num_nodes,
                'num_edges': data.num_edges,
                'num_features': dataset.num_features,
                'num_classes': dataset.num_classes
            }
        }

        for model_type in self.config.MODEL_TYPES:
            print(f"\n>> Training {model_type.upper()} on {dataset_name}")
            
            model = self._init_model(model_type, dataset)
            trainer = Trainer(model, data, 
                            *self._init_training_components(model))
            
            # 运行对比实验
            comp_res = trainer.run_comparison(epochs=self.config.EPOCHS)
            
            # 存储结果
            dataset_results['full_graph'][model_type] = comp_res['full']
            dataset_results['subgraph'][model_type] = comp_res['subgraph']
            
            # 生成训练方式对比图
            plot_training_comparison(
                comp_res['full'], 
                comp_res['subgraph'],
                dataset_name=dataset_name,
                model_type=model_type,
                save_dir = "D:/VSWorkSpace/Python/graph-task1/results"
            )
        
        # 生成模型对比图
        for mode in ['full_graph', 'subgraph']:
            plot_model_comparison(
                dataset_results[mode],
                dataset_name=dataset_name,
                save_dir = "D:/VSWorkSpace/Python/graph-task1/results"
            )
        
        return dataset_results

    def _init_model(self, model_type, dataset):
        """初始化模型"""
        return GNN(
            model_type=model_type,
            in_channels=dataset.num_features,
            hidden_channels=self.config.HIDDEN_CHANNELS,
            out_channels=dataset.num_classes,
            num_layers=self.config.NUM_LAYERS,
            heads=self.config.HEADS,
            dropout=self.config.DROPOUT
        ).to(self.config.DEVICE)

    def _init_training_components(self, model):
        """初始化优化器和损失函数"""
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.LR,
            weight_decay=self.config.WEIGHT_DECAY
        )
        criterion = torch.nn.NLLLoss()
        device = self.device
        return optimizer, criterion, device

    def _save_results(self):
        # 保存实验数据
        save_dir = "D:/VSWorkSpace/Python/graph-task1/results"
        data_path = os.path.join(save_dir, "experiment_results.pt")
        torch.save(self.results, data_path)

    def _print_final_summary(self):
        """打印跨数据集的汇总结果"""
        print("\n=== CROSS-DATASET SUMMARY ===")
        
        # 全图训练结果汇总
        print("\n[FULL GRAPH TRAINING]")
        print("Dataset\t\tModel\tTest Acc\tTime(sec/epoch)")
        print("-"*60)
        for dataset, res in self.results.items():
            for model, metrics in res['full_graph'].items():
                print(f"{dataset}\t{model.upper()}\t{metrics['test_acc']:.4f}\t\t{metrics['avg_train_time']:.4f}")
        
        # 子图训练结果汇总
        print("\n[SUBGRAPH TRAINING]")
        print("Dataset\t\tModel\tTest Acc\tTime(sec/epoch)\tSpeedup")
        print("-"*70)
        for dataset, res in self.results.items():
            for model, metrics in res['subgraph'].items():
                speedup = res['full_graph'][model]['avg_train_time'] / metrics['avg_train_time']
                print(f"{dataset}\t{model.upper()}\t{metrics['test_acc']:.4f}\t\t{metrics['avg_train_time']:.4f}\t\t{speedup:.1f}x")

if __name__ == '__main__':
    runner = ExperimentRunner()
    final_results = runner.run_all_datasets()