"""
Quick Demo - Chạy nhanh với ít rounds hơn để test
"""
import torch
from demo import setup_experiment, plot_results, save_results


def main():
    """Quick demo với ít rounds hơn"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Đang sử dụng device: {device}")
    
    # Hyperparameters - giảm số rounds để test nhanh
    num_clients = 3
    num_rounds = 5  # Giảm từ 20 xuống 5
    local_epochs = 3  # Giảm từ 5 xuống 3
    lr = 0.01
    batch_size = 64  # Tăng batch size để nhanh hơn
    
    results = {}
    
    # Chỉ chạy MNIST để test nhanh
    print("\n" + "="*70)
    print("QUICK DEMO - Chỉ chạy MNIST để test nhanh")
    print("="*70)
    
    for split_type in ['uniform', 'random']:
        exp_name = f"mnist_{split_type}"
        print(f"\n{'#'*70}")
        print(f"# Running: {exp_name}")
        print(f"{'#'*70}")
        
        result = setup_experiment(
            dataset_name='mnist',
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
    
    # Vẽ kết quả
    print("\n" + "="*70)
    print("Đang tạo visualizations...")
    print("="*70)
    plot_results(results)
    save_results(results)
    
    print("\n" + "="*70)
    print("HOÀN THÀNH QUICK DEMO!")
    print("="*70)


if __name__ == "__main__":
    main()

