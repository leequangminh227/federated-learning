"""
Fed-LWS: Federated Learning with Layer-wise Sharing
"""

__version__ = "1.0.0"
__author__ = "Fed-LWS Team"

from .data_loader import FederatedDataset
from .models import get_model, MNISTNet, CIFAR10Net, count_parameters
from .federated import FedLWSServer, FedLWSClient, run_federated_learning, evaluate_model

__all__ = [
    'FederatedDataset',
    'get_model',
    'MNISTNet',
    'CIFAR10Net',
    'count_parameters',
    'FedLWSServer',
    'FedLWSClient',
    'run_federated_learning',
    'evaluate_model'
]

