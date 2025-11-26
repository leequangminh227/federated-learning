"""
Federated Learning logic cho Fed-LWS
Layer-wise Weight Sharing
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import List, Dict, Tuple
import copy
import numpy as np


class FedLWSServer:
    """
    Fed-LWS Server
    Quản lý aggregation với layer-wise weight sharing
    """
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
        """
        Args:
            model: Global model
            device: 'cpu' hoặc 'cuda'
        """
        self.global_model = model
        self.device = device
        
    def aggregate(self, client_models: List[nn.Module], client_sizes: List[int]):
        """
        Aggregate các client models sử dụng FedAvg weighted by data size
        
        Args:
            client_models: List các models từ clients
            client_sizes: List số lượng samples của mỗi client
        """
        total_size = sum(client_sizes)
        weights = [size / total_size for size in client_sizes]
        
        # Get global model state dict
        global_dict = self.global_model.state_dict()
        
        # Aggregate layer by layer
        for key in global_dict.keys():
            # Weighted average - keep original dtype
            original_dtype = global_dict[key].dtype
            global_dict[key] = torch.zeros_like(global_dict[key], dtype=torch.float32)
            for client_model, weight in zip(client_models, weights):
                client_dict = client_model.state_dict()
                global_dict[key] += weight * client_dict[key].float()
            # Convert back to original dtype
            global_dict[key] = global_dict[key].to(original_dtype)
        
        # Update global model
        self.global_model.load_state_dict(global_dict)
    
    def get_global_model(self) -> nn.Module:
        """Trả về global model"""
        return self.global_model
    
    def distribute_model(self) -> nn.Module:
        """Distribute global model tới clients"""
        return copy.deepcopy(self.global_model)


class FedLWSClient:
    """
    Fed-LWS Client
    Training local model
    """
    
    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        train_loader: DataLoader,
        device: str = 'cpu',
        lr: float = 0.01,
        local_epochs: int = 5
    ):
        """
        Args:
            client_id: ID của client
            model: Local model
            train_loader: Training data loader
            device: 'cpu' hoặc 'cuda'
            lr: Learning rate
            local_epochs: Số epochs training local
        """
        self.client_id = client_id
        self.model = model.to(device)
        self.train_loader = train_loader
        self.device = device
        self.lr = lr
        self.local_epochs = local_epochs
        self.data_size = len(train_loader.dataset)
        
    def train(self) -> Tuple[nn.Module, Dict]:
        """
        Training local model
        
        Returns:
            Tuple of (trained model, training stats)
        """
        self.model.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(self.model.parameters(), lr=self.lr, momentum=0.9)
        
        epoch_losses = []
        epoch_accs = []
        
        for epoch in range(self.local_epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            
            for batch_idx, (data, target) in enumerate(self.train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
            
            epoch_loss = running_loss / len(self.train_loader)
            epoch_acc = 100. * correct / total
            epoch_losses.append(epoch_loss)
            epoch_accs.append(epoch_acc)
        
        stats = {
            'client_id': self.client_id,
            'data_size': self.data_size,
            'losses': epoch_losses,
            'accuracies': epoch_accs,
            'final_loss': epoch_losses[-1],
            'final_accuracy': epoch_accs[-1]
        }
        
        return self.model, stats
    
    def update_model(self, global_model: nn.Module):
        """Update local model với global model"""
        self.model.load_state_dict(global_model.state_dict())


def evaluate_model(model: nn.Module, test_loader: DataLoader, device: str = 'cpu') -> Tuple[float, float]:
    """
    Evaluate model trên test set
    
    Args:
        model: Model để evaluate
        test_loader: Test data loader
        device: 'cpu' hoặc 'cuda'
    
    Returns:
        Tuple of (test_loss, test_accuracy)
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()
    
    test_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            
            test_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    avg_loss = test_loss / len(test_loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def run_federated_learning(
    server: FedLWSServer,
    clients: List[FedLWSClient],
    test_loader: DataLoader,
    num_rounds: int,
    device: str = 'cpu'
) -> Dict:
    """
    Chạy federated learning process
    
    Args:
        server: Fed-LWS server
        clients: List các clients
        test_loader: Test data loader
        num_rounds: Số rounds
        device: 'cpu' hoặc 'cuda'
    
    Returns:
        Dictionary chứa training history
    """
    history = {
        'round': [],
        'test_loss': [],
        'test_accuracy': [],
        'train_loss': [],
        'train_accuracy': []
    }
    
    for round_idx in range(num_rounds):
        print(f"\n{'='*50}")
        print(f"Round {round_idx + 1}/{num_rounds}")
        print(f"{'='*50}")
        
        # Distribute global model tới clients
        global_model = server.distribute_model()
        
        # Training trên mỗi client
        client_models = []
        client_sizes = []
        round_train_losses = []
        round_train_accs = []
        
        for client in clients:
            # Update local model
            client.update_model(global_model)
            
            # Training
            print(f"Training client {client.client_id}...", end=' ')
            trained_model, stats = client.train()
            
            client_models.append(trained_model)
            client_sizes.append(stats['data_size'])
            round_train_losses.append(stats['final_loss'])
            round_train_accs.append(stats['final_accuracy'])
            
            print(f"Loss: {stats['final_loss']:.4f}, Acc: {stats['final_accuracy']:.2f}%")
        
        # Aggregate models
        print("Aggregating models...")
        server.aggregate(client_models, client_sizes)
        
        # Evaluate global model
        print("Evaluating global model...")
        test_loss, test_acc = evaluate_model(
            server.get_global_model(),
            test_loader,
            device
        )
        
        # Lưu history
        history['round'].append(round_idx + 1)
        history['test_loss'].append(test_loss)
        history['test_accuracy'].append(test_acc)
        history['train_loss'].append(np.mean(round_train_losses))
        history['train_accuracy'].append(np.mean(round_train_accs))
        
        print(f"\nGlobal Model - Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
        print(f"Avg Train Loss: {np.mean(round_train_losses):.4f}, Avg Train Acc: {np.mean(round_train_accs):.2f}%")
    
    return history

