import torch

print("="*50)
print("KIỂM TRA GPU")
print("="*50)
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda if torch.version.cuda else 'None'}")

if torch.cuda.is_available():
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
else:
    print("\n⚠️  CUDA không khả dụng!")
    print("\nNguyên nhân có thể:")
    print("1. PyTorch được cài đặt bản CPU-only")
    print("2. CUDA drivers chưa được cài đặt")
    print("3. GPU không tương thích với phiên bản CUDA")
    print("\nĐể cài PyTorch với CUDA support:")
    print("Visit: https://pytorch.org/get-started/locally/")
    print("\nVí dụ (CUDA 11.8):")
    print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
    print("\nVí dụ (CUDA 12.1):")
    print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")

