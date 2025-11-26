"""
Demo script cho Fed-LWS
Chạy experiments với MNIST và CIFAR-10
Với 2 cases: chia đều và chia random
Vẽ charts kết quả
"""
import torch
import matplotlib.pyplot as plt
import numpy as np
import os
import json
from datetime import datetime

from data_loader import FederatedDataset
from models import get_model, count_parameters
from federated import FedLWSServer, FedLWSClient, run_federated_learning


def setup_experiment(
    dataset_name: str,
    num_clients: int,
    split_type: str,
    num_rounds: int = 20,
    local_epochs: int = 5,
    lr: float = 0.01,
    batch_size: int = 32,
    device: str = 'cpu'
):
    """
    Setup và chạy một experiment
    
    Args:
        dataset_name: 'mnist' hoặc 'cifar10'
        num_clients: Số lượng clients
        split_type: 'uniform' hoặc 'random'
        num_rounds: Số rounds federated learning
        local_epochs: Số epochs training local
        lr: Learning rate
        batch_size: Batch size
        device: 'cpu' hoặc 'cuda'
    
    Returns:
        Dictionary chứa history và metadata
    """
    print(f"\n{'='*70}")
    print(f"EXPERIMENT: {dataset_name.upper()} - {split_type.upper()}")
    print(f"{'='*70}")
    
    # Tạo federated dataset
    print(f"\nĐang load {dataset_name.upper()} dataset...")
    fed_dataset = FederatedDataset(dataset_name, num_clients)
    dataset_info = fed_dataset.get_dataset_info()
    
    print(f"Dataset info:")
    print(f"  - Training samples: {dataset_info['num_train']}")
    print(f"  - Test samples: {dataset_info['num_test']}")
    print(f"  - Input shape: {dataset_info['input_shape']}")
    print(f"  - Num classes: {dataset_info['num_classes']}")
    
    # Chia data theo split_type
    print(f"\nĐang chia data theo phương thức: {split_type}...")
    if split_type == 'uniform':
        client_datasets = fed_dataset.split_uniform()
    elif split_type == 'random':
        client_datasets = fed_dataset.split_random()
    else:
        raise ValueError(f"Split type {split_type} không hợp lệ")
    
    # In thông tin phân chia
    print(f"\nThông tin phân chia data:")
    for i, dataset in enumerate(client_datasets):
        print(f"  - Client {i}: {len(dataset)} samples")
    
    # Tạo dataloaders
    client_loaders = fed_dataset.get_client_loaders(client_datasets, batch_size)
    test_loader = fed_dataset.get_test_loader(batch_size=128)
    
    # Tạo models
    print(f"\nĐang khởi tạo models...")
    global_model = get_model(dataset_name, device)
    num_params = count_parameters(global_model)
    print(f"Model parameters: {num_params:,}")
    
    # Tạo server
    server = FedLWSServer(global_model, device)
    
    # Tạo clients
    clients = []
    for i, loader in enumerate(client_loaders):
        client = FedLWSClient(
            client_id=i,
            model=get_model(dataset_name, device),
            train_loader=loader,
            device=device,
            lr=lr,
            local_epochs=local_epochs
        )
        clients.append(client)
    
    print(f"Đã tạo {len(clients)} clients")
    
    # Chạy federated learning
    print(f"\nBắt đầu training Fed-LWS...")
    print(f"  - Num rounds: {num_rounds}")
    print(f"  - Local epochs: {local_epochs}")
    print(f"  - Learning rate: {lr}")
    print(f"  - Batch size: {batch_size}")
    
    history = run_federated_learning(
        server=server,
        clients=clients,
        test_loader=test_loader,
        num_rounds=num_rounds,
        device=device
    )
    
    # Metadata
    metadata = {
        'dataset': dataset_name,
        'split_type': split_type,
        'num_clients': num_clients,
        'num_rounds': num_rounds,
        'local_epochs': local_epochs,
        'learning_rate': lr,
        'batch_size': batch_size,
        'num_parameters': num_params,
        'dataset_info': dataset_info,
        'client_sizes': [len(ds) for ds in client_datasets],
        'final_test_accuracy': history['test_accuracy'][-1],
        'final_test_loss': history['test_loss'][-1]
    }
    
    return {
        'history': history,
        'metadata': metadata
    }


def plot_results(results_dict, save_dir='results'):
    """
    Vẽ charts cho kết quả experiments
    
    Args:
        results_dict: Dictionary chứa kết quả các experiments
        save_dir: Thư mục để lưu charts
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Tạo figure lớn với nhiều subplots
    fig = plt.figure(figsize=(20, 12))
    
    # Lấy danh sách datasets và split types
    datasets = list(set([r['metadata']['dataset'] for r in results_dict.values()]))
    split_types = list(set([r['metadata']['split_type'] for r in results_dict.values()]))
    
    plot_idx = 1
    
    for dataset in datasets:
        # Filter results cho dataset này
        dataset_results = {
            k: v for k, v in results_dict.items() 
            if v['metadata']['dataset'] == dataset
        }
        
        # Plot 1: Test Accuracy
        plt.subplot(len(datasets), 4, plot_idx)
        for exp_name, result in dataset_results.items():
            history = result['history']
            split_type = result['metadata']['split_type']
            plt.plot(
                history['round'], 
                history['test_accuracy'], 
                marker='o',
                label=f"{split_type.capitalize()}"
            )
        plt.xlabel('Round')
        plt.ylabel('Test Accuracy (%)')
        plt.title(f'{dataset.upper()} - Test Accuracy')
        plt.legend()
        plt.grid(True)
        plot_idx += 1
        
        # Plot 2: Test Loss
        plt.subplot(len(datasets), 4, plot_idx)
        for exp_name, result in dataset_results.items():
            history = result['history']
            split_type = result['metadata']['split_type']
            plt.plot(
                history['round'], 
                history['test_loss'], 
                marker='o',
                label=f"{split_type.capitalize()}"
            )
        plt.xlabel('Round')
        plt.ylabel('Test Loss')
        plt.title(f'{dataset.upper()} - Test Loss')
        plt.legend()
        plt.grid(True)
        plot_idx += 1
        
        # Plot 3: Train Accuracy
        plt.subplot(len(datasets), 4, plot_idx)
        for exp_name, result in dataset_results.items():
            history = result['history']
            split_type = result['metadata']['split_type']
            plt.plot(
                history['round'], 
                history['train_accuracy'], 
                marker='s',
                label=f"{split_type.capitalize()}"
            )
        plt.xlabel('Round')
        plt.ylabel('Train Accuracy (%)')
        plt.title(f'{dataset.upper()} - Train Accuracy')
        plt.legend()
        plt.grid(True)
        plot_idx += 1
        
        # Plot 4: Data Distribution
        plt.subplot(len(datasets), 4, plot_idx)
        width = 0.35
        x = np.arange(len(split_types))
        for i, split_type in enumerate(split_types):
            exp_name = f"{dataset}_{split_type}"
            if exp_name in dataset_results:
                result = dataset_results[exp_name]
                client_sizes = result['metadata']['client_sizes']
                num_clients = result['metadata']['num_clients']
                
                plt.bar(
                    np.arange(num_clients) + i * width,
                    client_sizes,
                    width,
                    label=f"{split_type.capitalize()}"
                )
        plt.xlabel('Client ID')
        plt.ylabel('Number of Samples')
        plt.title(f'{dataset.upper()} - Data Distribution')
        plt.legend()
        plt.grid(True, axis='y')
        plot_idx += 1
    
    plt.tight_layout()
    
    # Lưu figure
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(save_dir, f'fed_lws_results_{timestamp}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nĐã lưu chart tại: {save_path}")
    
    # Hiển thị
    plt.show()
    
    # Tạo comparison chart
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Final accuracies comparison
    ax = axes[0]
    datasets_labels = []
    uniform_accs = []
    random_accs = []
    
    for dataset in datasets:
        datasets_labels.append(dataset.upper())
        uniform_exp = f"{dataset}_uniform"
        random_exp = f"{dataset}_random"
        
        if uniform_exp in results_dict:
            uniform_accs.append(results_dict[uniform_exp]['metadata']['final_test_accuracy'])
        else:
            uniform_accs.append(0)
        
        if random_exp in results_dict:
            random_accs.append(results_dict[random_exp]['metadata']['final_test_accuracy'])
        else:
            random_accs.append(0)
    
    x = np.arange(len(datasets_labels))
    width = 0.35
    
    ax.bar(x - width/2, uniform_accs, width, label='Uniform Split', alpha=0.8)
    ax.bar(x + width/2, random_accs, width, label='Random Split', alpha=0.8)
    ax.set_ylabel('Final Test Accuracy (%)')
    ax.set_title('Final Test Accuracy Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets_labels)
    ax.legend()
    ax.grid(True, axis='y')
    
    # Add value labels on bars
    for i, (u, r) in enumerate(zip(uniform_accs, random_accs)):
        ax.text(i - width/2, u + 1, f'{u:.2f}%', ha='center', va='bottom')
        ax.text(i + width/2, r + 1, f'{r:.2f}%', ha='center', va='bottom')
    
    # Summary statistics
    ax = axes[1]
    ax.axis('off')
    
    summary_text = "SUMMARY STATISTICS\n" + "="*50 + "\n\n"
    
    for exp_name, result in results_dict.items():
        metadata = result['metadata']
        summary_text += f"{metadata['dataset'].upper()} - {metadata['split_type'].upper()}\n"
        summary_text += f"  Final Test Acc: {metadata['final_test_accuracy']:.2f}%\n"
        summary_text += f"  Final Test Loss: {metadata['final_test_loss']:.4f}\n"
        summary_text += f"  Num Clients: {metadata['num_clients']}\n"
        summary_text += f"  Total Rounds: {metadata['num_rounds']}\n"
        summary_text += f"  Client Sizes: min={min(metadata['client_sizes'])}, "
        summary_text += f"max={max(metadata['client_sizes'])}, "
        summary_text += f"avg={np.mean(metadata['client_sizes']):.1f}\n\n"
    
    ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, 
            fontfamily='monospace', fontsize=10, verticalalignment='top')
    
    plt.tight_layout()
    
    # Lưu comparison
    save_path_comp = os.path.join(save_dir, f'fed_lws_comparison_{timestamp}.png')
    plt.savefig(save_path_comp, dpi=300, bbox_inches='tight')
    print(f"Đã lưu comparison chart tại: {save_path_comp}")
    
    plt.show()


def save_results(results_dict, save_dir='results'):
    """Lưu kết quả ra file JSON"""
    os.makedirs(save_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(save_dir, f'fed_lws_results_{timestamp}.json')
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)
    
    print(f"Đã lưu kết quả JSON tại: {save_path}")


def main():
    """Main function để chạy tất cả experiments"""
    import sys
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Đang sử dụng device: {device}")
    
    # Hyperparameters
    num_clients = 5
    num_rounds = 20
    local_epochs = 5
    lr = 0.01
    batch_size = 32
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        dataset_arg = sys.argv[1].lower()
        if dataset_arg in ['mnist', 'cifar10']:
            datasets = [dataset_arg]
            print(f"\n🎯 Chạy chỉ dataset: {dataset_arg.upper()}")
        else:
            print(f"⚠️  Dataset '{sys.argv[1]}' không hợp lệ. Chạy tất cả datasets.")
            datasets = ['mnist', 'cifar10']
    else:
        # Datasets và split types
        datasets = ['mnist', 'cifar10']
        print(f"\n🎯 Chạy tất cả datasets: MNIST & CIFAR-10")
    
    split_types = ['uniform', 'random']
    
    # Chạy tất cả experiments
    results = {}
    
    for dataset in datasets:
        for split_type in split_types:
            exp_name = f"{dataset}_{split_type}"
            print(f"\n\n{'#'*70}")
            print(f"# Running: {exp_name}")
            print(f"{'#'*70}")
            
            result = setup_experiment(
                dataset_name=dataset,
                num_clients=num_clients,
                split_type=split_type,
                num_rounds=num_rounds,
                local_epochs=local_epochs,
                lr=lr,
                batch_size=batch_size,
                device=device
            )
            
            results[exp_name] = result
            
            print(f"\n✓ Hoàn thành {exp_name}")
            print(f"  Final Test Accuracy: {result['metadata']['final_test_accuracy']:.2f}%")
            print(f"  Final Test Loss: {result['metadata']['final_test_loss']:.4f}")
    
    # Vẽ và lưu kết quả
    print(f"\n\n{'#'*70}")
    print("# Đang tạo visualizations...")
    print(f"{'#'*70}")
    
    plot_results(results)
    save_results(results)
    
    print(f"\n\n{'#'*70}")
    print("# HOÀN THÀNH TẤT CẢ EXPERIMENTS!")
    print(f"{'#'*70}")
    
    # In tổng kết
    print("\nTỔNG KẾT KẾT QUẢ:")
    print("="*70)
    for exp_name, result in results.items():
        metadata = result['metadata']
        print(f"\n{exp_name.upper()}")
        print(f"  - Final Test Accuracy: {metadata['final_test_accuracy']:.2f}%")
        print(f"  - Final Test Loss: {metadata['final_test_loss']:.4f}")


if __name__ == "__main__":
    main()

