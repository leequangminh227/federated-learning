# Hướng Dẫn Sử Dụng Fed-LWS

## 🚀 Cách Chạy

### 1. Full Demo (Tất cả datasets)

```bash
# Chạy tất cả: MNIST + CIFAR-10 với cả 2 cases (uniform + random)
python demo.py

# Hoặc với Python 3.11
py -3.11 demo.py
```

**Thời gian**: ~30-60 phút (GPU), ~1-2 giờ (CPU)  
**Kết quả**: 4 experiments (mnist_uniform, mnist_random, cifar10_uniform, cifar10_random)

---

### 2. Chạy Riêng Từng Dataset

```bash
# Chỉ MNIST (2 cases: uniform + random)
python demo.py mnist
py -3.11 demo.py mnist

# Chỉ CIFAR-10 (2 cases: uniform + random)
python demo.py cifar10
py -3.11 demo.py cifar10
```

**Thời gian**: ~15-30 phút (GPU), ~30-60 phút (CPU) mỗi dataset

---

### 3. Quick Demo (Test Nhanh)

```bash
# Quick demo với MNIST (mặc định)
python quick_demo.py

# Quick demo với MNIST (rõ ràng)
python quick_demo.py mnist

# Quick demo với CIFAR-10
python quick_demo.py cifar10
```

**Settings**: 3 clients, 5 rounds, 3 local epochs  
**Thời gian**: ~5-10 phút (GPU), ~10-20 phút (CPU)

---

## 📊 Ví Dụ Commands

### PowerShell (Windows)
```powershell
# Full demo tất cả
py -3.11 .\demo.py

# Chỉ MNIST
py -3.11 .\demo.py mnist

# Chỉ CIFAR-10
py -3.11 .\demo.py cifar10

# Quick test với MNIST
py -3.11 .\quick_demo.py

# Quick test với CIFAR-10
py -3.11 .\quick_demo.py cifar10
```

### Bash/Terminal (Linux/Mac)
```bash
# Full demo tất cả
python demo.py

# Chỉ MNIST
python demo.py mnist

# Chỉ CIFAR-10
python demo.py cifar10

# Quick test
python quick_demo.py mnist
python quick_demo.py cifar10
```

---

## 🔧 Sửa Lỗi GPU

Nếu thấy `Đang sử dụng device: cpu` nhưng máy có GPU:

```bash
# Kiểm tra GPU
python check_gpu.py

# Gỡ PyTorch CPU-only
python -m pip uninstall -y torch torchvision

# Cài PyTorch với CUDA (cho GPU NVIDIA)
# CUDA 11.8
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## 📈 Kết Quả

Sau khi chạy xong, các file kết quả sẽ được lưu trong thư mục `results/`:

- `fed_lws_results_TIMESTAMP.png` - Charts chi tiết
- `fed_lws_comparison_TIMESTAMP.png` - So sánh kết quả
- `fed_lws_results_TIMESTAMP.json` - Dữ liệu JSON

---

## ⚙️ Tùy Chỉnh Hyperparameters

Sửa trong file `demo.py` hoặc `quick_demo.py`:

```python
# Trong hàm main()
num_clients = 5      # Số lượng clients
num_rounds = 20      # Số rounds federated learning
local_epochs = 5     # Số epochs training local mỗi round
lr = 0.01           # Learning rate
batch_size = 32     # Batch size
```

---

## 💡 Tips

1. **Test nhanh trước**: Dùng `quick_demo.py` để test setup trước khi chạy full demo
2. **Chạy từng dataset**: Nếu thời gian hạn chế, chạy riêng từng dataset
3. **Sử dụng GPU**: Cài PyTorch với CUDA để tăng tốc 5-10x
4. **Theo dõi progress**: Console sẽ hiển thị progress real-time

---

## 📝 Example Output

```
Đang sử dụng device: cuda

🎯 Chạy chỉ dataset: MNIST

######################################################################
# Running: mnist_uniform
######################################################################

Round 1/20
Training client 0... Loss: 0.0358, Acc: 99.01%
Training client 1... Loss: 0.0365, Acc: 98.86%
...
Global Model - Test Loss: 0.0483, Test Acc: 98.79%

✓ Hoàn thành mnist_uniform
  Final Test Accuracy: 99.52%
```

