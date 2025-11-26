"""
Model architectures cho Fed-LWS
Hỗ trợ MNIST và CIFAR-10
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTNet(nn.Module):
    """CNN cho MNIST dataset"""
    
    def __init__(self):
        super(MNISTNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, 10)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(-1, 64 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class CIFAR10Net(nn.Module):
    """CNN cho CIFAR-10 dataset"""
    
    def __init__(self):
        super(CIFAR10Net, self).__init__()
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        
        # Fully connected layers
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, 10)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        # Block 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        
        # Block 2
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        
        # Block 3
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)
        
        # Fully connected
        x = x.view(-1, 256 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def get_model(dataset_name: str, device: str = 'cpu') -> nn.Module:
    """
    Tạo model dựa trên tên dataset
    
    Args:
        dataset_name: 'mnist' hoặc 'cifar10'
        device: 'cpu' hoặc 'cuda'
    
    Returns:
        Model PyTorch
    """
    dataset_name = dataset_name.lower()
    
    if dataset_name == 'mnist':
        model = MNISTNet()
    elif dataset_name == 'cifar10':
        model = CIFAR10Net()
    else:
        raise ValueError(f"Dataset {dataset_name} không được hỗ trợ")
    
    return model.to(device)


def count_parameters(model: nn.Module) -> int:
    """Đếm số lượng parameters trong model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

