# Section 1 · GPU Software & Hardware Stack (`STACK.md`)

## 1. Chuỗi stack của máy đo (`results/env.json`)

```text
[ Phần cứng GPU ]     NVIDIA Tesla T4 · 15,360 MiB VRAM · kiến trúc Turing · Compute Capability 7.5 (sm_75)
        │
[ Host / OS / CPU ]   Linux 6.6.159+ (x86_64) · 8 vCPU · Google Colab High-RAM
        │
[ GPU Driver ]        NVIDIA Driver 580.82.07 (kernel driver + libcuda.so)
        │
[ CUDA / cuDNN ]      CUDA Runtime 13.0 · cuDNN 92800 (v9.2.8)
        │
[ Framework ]         PyTorch 2.14.1+cu130 · Python 3.13.16
        │
[ Ứng dụng ]          ResNet-18 (lab/s1/pipeline.py) trên 10,000 ảnh train + 2,000 ảnh test (64×64)
```

## 2. Trả lời hai câu hỏi về tương thích tầng

1. **Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?**
   - Khi khởi tạo CUDA (VD `torch.cuda.is_available()` hoặc chuyển tensor `.to("cuda")`), PyTorch sẽ báo lỗi **`RuntimeError: The NVIDIA driver on your system is too old (found version ...)`** (hoặc `cudaErrorInsufficientDriver` — mã lỗi CUDA `35` từ `cudaGetDeviceCount`).
   - Lỗi này nằm ở **ranh giới giữa CUDA Runtime (đi kèm trong wheel PyTorch) và GPU Driver (kernel module + `libcuda.so` trên máy host)**: CUDA Runtime yêu cầu phiên bản driver tối thiểu để gọi các API mức thấp; driver cũ không hiểu ABI/tính năng của CUDA Runtime mới hơn (ngược lại driver mới có tính tương thích ngược với CUDA Runtime cũ hơn).

2. **Một image chỉ build cho `sm_90` chạy trên GPU của bạn (`Tesla T4`, `sm_75`) sẽ ra sao?**
   - `sm_90` là kiến trúc **Hopper (H100)**, trong khi GPU đo là **Tesla T4 (`sm_75`, Turing)**.
   - Khi chạy kernel CUDA từ image đó trên T4, PyTorch sẽ báo lỗi **`RuntimeError: CUDA error: no kernel image is available for execution on the device`** (mã lỗi `cudaErrorNoKernelImageForDevice`).
   - Nguyên nhân: mã máy GPU (SASS) biên dịch riêng cho `sm_90` không tương thích ngược xuống `sm_75`; nếu image không nhúng kèm mã trung gian PTX cho kiến trúc thấp hơn để driver JIT-compile lúc chạy, GPU `sm_75` không thể thực thi kernel đó.
