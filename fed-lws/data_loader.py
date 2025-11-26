"""
Data loader cho Fed-LWS
Hỗ trợ MNIST và CIFAR-10 với 2 cases: chia đều và chia random
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
from typing import List, Tuple, Dict


class FederatedDataset:
    """Class để tạo và quản lý federated datasets"""
    
    def __init__(self, dataset_name: str, num_clients: int, data_dir: str = './data'):
        """
        Args:
            dataset_name: 'mnist' hoặc 'cifar10'
            num_clients: Số lượng clients
            data_dir: Thư mục chứa data
        """
        self.dataset_name = dataset_name.lower()
        self.num_clients = num_clients
        self.data_dir = data_dir
        
        # Load dataset
        self.train_dataset, self.test_dataset = self._load_dataset()
        
    def _load_dataset(self) -> Tuple[Dataset, Dataset]:
        """Load MNIST hoặc CIFAR-10"""
        if self.dataset_name == 'mnist':
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
            train_dataset = datasets.MNIST(
                self.data_dir, train=True, download=True, transform=transform
            )
            test_dataset = datasets.MNIST(
                self.data_dir, train=False, download=True, transform=transform
            )
        elif self.dataset_name == 'cifar10':
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
            train_dataset = datasets.CIFAR10(
                self.data_dir, train=True, download=True, transform=transform_train
            )
            test_dataset = datasets.CIFAR10(
                self.data_dir, train=False, download=True, transform=transform_test
            )
        else:
            raise ValueError(f"Dataset {self.dataset_name} không được hỗ trợ")
        
        return train_dataset, test_dataset
    
    def split_uniform(self) -> List[Subset]:
        """
        Chia data đều cho các clients
        Mỗi client nhận số lượng samples bằng nhau
        """
        total_samples = len(self.train_dataset)
        samples_per_client = total_samples // self.num_clients
        
        # Shuffle indices
        indices = np.random.permutation(total_samples)
        
        client_datasets = []
        for i in range(self.num_clients):
            start_idx = i * samples_per_client
            if i == self.num_clients - 1:
                # Client cuối cùng nhận tất cả samples còn lại
                end_idx = total_samples
            else:
                end_idx = (i + 1) * samples_per_client
            
            client_indices = indices[start_idx:end_idx]
            client_dataset = Subset(self.train_dataset, client_indices)
            client_datasets.append(client_dataset)
            
        return client_datasets
    
    def split_random(self, min_samples: int = 100) -> List[Subset]:
        """
        Chia data random cho các clients
        Mỗi client nhận số lượng samples khác nhau (random)
        
        Args:
            min_samples: Số lượng samples tối thiểu mỗi client
        """
        total_samples = len(self.train_dataset)
        
        # Tạo random proportions cho mỗi client
        proportions = np.random.dirichlet(np.ones(self.num_clients))
        
        # Đảm bảo mỗi client có ít nhất min_samples
        client_sizes = (proportions * (total_samples - min_samples * self.num_clients)).astype(int)
        client_sizes = client_sizes + min_samples
        
        # Điều chỉnh để tổng = total_samples
        diff = total_samples - client_sizes.sum()
        client_sizes[0] += diff
        
        # Shuffle indices
        indices = np.random.permutation(total_samples)
        
        client_datasets = []
        start_idx = 0
        for size in client_sizes:
            end_idx = start_idx + size
            client_indices = indices[start_idx:end_idx]
            client_dataset = Subset(self.train_dataset, client_indices)
            client_datasets.append(client_dataset)
            start_idx = end_idx
            
        return client_datasets
    
    def get_test_loader(self, batch_size: int = 128) -> DataLoader:
        """Trả về test dataloader"""
        return DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
    
    def get_client_loaders(
        self, 
        client_datasets: List[Subset], 
        batch_size: int = 32
    ) -> List[DataLoader]:
        """Tạo dataloaders cho các clients"""
        client_loaders = []
        for dataset in client_datasets:
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=0
            )
            client_loaders.append(loader)
        return client_loaders
    
    def get_dataset_info(self) -> Dict:
        """Trả về thông tin về dataset"""
        return {
            'name': self.dataset_name,
            'num_train': len(self.train_dataset),
            'num_test': len(self.test_dataset),
            'num_clients': self.num_clients,
            'input_shape': self.train_dataset[0][0].shape,
            'num_classes': 10
        }

