# Fed-LWS Demo

Demo implementation của Federated Learning with Layer-wise Sharing (Fed-LWS) trên MNIST và CIFAR-10.

## Tính năng

- ✅ Hỗ trợ 2 datasets: **MNIST** và **CIFAR-10**
- ✅ Hai phương thức phân chia dữ liệu:
  - **Uniform Split**: Chia đều data cho các clients
  - **Random Split**: Chia random data cho các clients
- ✅ Federated Learning với Layer-wise Weight Sharing
- ✅ Tự động vẽ charts và visualization
- ✅ Lưu kết quả dưới dạng JSON

## Cấu trúc Project

```
fed-lws/
├── data_loader.py      # Data loading và splitting logic
├── models.py           # CNN models cho MNIST và CIFAR-10
├── federated.py        # Federated learning logic (Server + Client)
├── demo.py             # Main demo script
├── requirements.txt    # Dependencies
└── README.md          # File này
```

## Cài đặt

1. Cài đặt dependencies:

```bash
pip install -r requirements.txt
```

**Lưu ý**: Nếu máy có GPU, cần cài PyTorch với CUDA support:
```bash
# Gỡ phiên bản CPU-only
pip uninstall torch torchvision

# Cài phiên bản CUDA (ví dụ CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

2. Chạy demo:

**Chạy tất cả datasets:**
```bash
python demo.py
```

**Chạy chỉ MNIST:**
```bash
python demo.py mnist
```

**Chạy chỉ CIFAR-10:**
```bash
python demo.py cifar10
```

**Quick demo (nhanh hơn):**
```bash
python quick_demo.py          # Mặc định MNIST
python quick_demo.py mnist    # Chỉ MNIST
python quick_demo.py cifar10  # Chỉ CIFAR-10
```

## Demo Script

Demo sẽ tự động:

1. **Chạy 4 experiments**:
   - MNIST với Uniform Split
   - MNIST với Random Split
   - CIFAR-10 với Uniform Split
   - CIFAR-10 với Random Split

2. **Mỗi experiment bao gồm**:
   - Tải và chuẩn bị dataset
   - Phân chia data cho clients
   - Training federated learning qua nhiều rounds
   - Evaluate global model sau mỗi round

3. **Tạo visualizations**:
   - Test Accuracy theo rounds
   - Test Loss theo rounds
   - Train Accuracy theo rounds
   - Data Distribution giữa các clients
   - Comparison charts giữa các experiments
   - Summary statistics

4. **Lưu kết quả**:
   - Charts (PNG files) trong thư mục `results/`
   - Kết quả chi tiết (JSON) trong thư mục `results/`

## Hyperparameters Mặc định

- **Số clients**: 5
- **Số rounds**: 20
- **Local epochs**: 5
- **Learning rate**: 0.01
- **Batch size**: 32

## Kết quả

Sau khi chạy xong, bạn sẽ thấy:

### Console Output
- Progress của từng round
- Training loss và accuracy của từng client
- Test accuracy và loss của global model
- Tổng kết cuối cùng

### Visualizations
- `fed_lws_results_TIMESTAMP.png`: Charts chi tiết cho tất cả experiments
- `fed_lws_comparison_TIMESTAMP.png`: So sánh kết quả giữa các experiments
- `fed_lws_results_TIMESTAMP.json`: Kết quả chi tiết dạng JSON

## Ví dụ Kết quả

```
MNIST - UNIFORM
  - Final Test Accuracy: 98.45%
  - Final Test Loss: 0.0521

MNIST - RANDOM
  - Final Test Accuracy: 98.12%
  - Final Test Loss: 0.0634

CIFAR10 - UNIFORM
  - Final Test Accuracy: 72.34%
  - Final Test Loss: 0.8123

CIFAR10 - RANDOM
  - Final Test Accuracy: 70.89%
  - Final Test Loss: 0.8567
```

## Tùy chỉnh

Bạn có thể tùy chỉnh hyperparameters trong file `demo.py`:

```python
# Thay đổi số clients, rounds, epochs, etc.
num_clients = 10
num_rounds = 50
local_epochs = 10
lr = 0.001
batch_size = 64
```

## Models

### MNIST Model
- 2 Convolutional layers
- 2 Fully connected layers
- Dropout regularization

### CIFAR-10 Model
- 3 Convolutional layers với Batch Normalization
- 2 Fully connected layers
- Dropout regularization

## Fed-LWS Algorithm

1. **Initialization**: Server khởi tạo global model
2. **Distribution**: Server gửi global model cho các clients
3. **Local Training**: Mỗi client train model trên local data
4. **Aggregation**: Server aggregate các client models (FedAvg)
5. **Repeat**: Quay lại bước 2 cho round tiếp theo

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Torchvision
- NumPy
- Matplotlib

## License

MIT License

