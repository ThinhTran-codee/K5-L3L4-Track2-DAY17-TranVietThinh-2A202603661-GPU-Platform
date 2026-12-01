# Section 1 · GPU Optimisation Log (`OPTIMISE.md`)

> Môi trường đo: **NVIDIA Tesla T4 (15,360 MiB, `sm_75`)**, Driver `580.82.07`, CUDA `13.0`, PyTorch `2.14.1+cu130`, 8 vCPU (`results/env.json`).
> Tag được chọn xuất ra `results/s1.json`: **`amp_fp16`** (`X_gpu_img_s = 25,720.3 img/s`, `p95 = 7.51 ms`, `T_cold_s = 0.435 s`, `agreement = 99.65%`).

## 0. Chẩn đoán Baseline trước khi sửa (`profile_baseline_summary.json` & `bench_baseline.json`)

- **Kết quả profile (`python run.py s1 profile --tag baseline`):**
  - `data_wait_ms` (chờ DataLoader): **7.09 ms/step** (~26.8% thời gian bước)
  - `compute_ms` (chuyển dữ liệu + tính + sync): **19.37 ms/step** (~73.2% thời gian bước)
- **Kết quả đo `baseline`:**
  - Train: **787.8 img/s**, `loss_tail_mean = 1.940`
  - Infer: **1,696.8 img/s**, `p95 = 3.91 ms`, `cold = 0.21 s`, `agreement = 100.0%`
- **Nút thắt quan sát được:**
  1. `BATCH_SIZE = 16`, `INFER_BATCH = 16` quá nhỏ so với 15 GB VRAM của T4 → GPU bị đói việc (launch overhead lớn hơn thời gian tính kernel).
  2. `NUM_WORKERS = 0`, không `pin_memory`, không `non_blocking` + resize ảnh bằng PIL trên CPU ở main thread.
  3. Gọi `loss.item()` mỗi step trong `train_one_epoch` buộc CPU đồng bộ chờ GPU sau từng batch 16 ảnh.
  4. Chạy thuần `fp32` nên chưa tận dụng được Tensor Core FP16 của Turing (`sm_75`).

---

## 1. Bảng tổng hợp các lượt đo

| Tag | Thay đổi chính | Train (img/s) | Speed-up Train | `loss_tail` | Infer (img/s) | Speed-up Infer | Infer p95 (ms) | Cold (s) | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | Code gốc (`bs=16`, `nw=0`, fp32, PIL) | 788 | 1.00× | 1.940 | 1,697 | 1.00× | 3.91 | 0.21 | 100.0% |
| `workers8` | Chỉ đổi `NUM_WORKERS = 8` | 919 | 1.17× | 1.866 | 2,146 | 1.26× | 5.66 | 0.35 | 100.0% |
| `batch_pin` | `bs=128/256`, `lr=0.1`, `nw=2`, `pin_memory`, bỏ `.item()` sync | **2,486** | **3.16×** | 1.944 | 4,889 | 2.88× | 23.95 | 0.41 | 100.0% |
| `gpu_preproc` | Truyền `uint8` + resize/normalize trên GPU | 2,057 | 2.61× | 1.992 | 9,099 | 5.36× | 25.94 | 0.27 | 99.75% |
| `amp_fp16` | + AMP FP16 (`autocast`+`GradScaler`), `half()`, `channels_last`, `cudnn.benchmark` | 2,138 | 2.71× | 1.900 | **25,720** | **15.16×** | **7.51** | 0.43 | **99.65%** |

---

## 2. Phân tích từng lượt (Nút thắt → Thay đổi → Số trước/sau → Vì sao)

### Lượt 1: `workers8` *(Thay đổi gần như không giúp ích)*
- **Nút thắt thấy ở baseline:** `data_wait_ms = 7.09 ms` (chờ DataLoader đơn luồng `NUM_WORKERS = 0`).
- **Thay đổi:** Chỉ tăng `NUM_WORKERS = 8`, giữ nguyên `BATCH_SIZE = 16`, `INFER_BATCH = 16`.
- **Số trước → sau:** Train `788 → 919 img/s` (`1.17×`); Infer `1,697 → 2,146 img/s` (`1.26×`), nhưng Infer `p95` **tăng xấu hơn** từ `3.91 → 5.66 ms` và `cold` tăng từ `0.21 → 0.35 s`.
- **Vì sao không hiệu quả:** Profile baseline đã chỉ ra **73.2% thời gian nằm ở `compute_ms`**, không phải `data_wait_ms`. Khi giữ batch 16 và `.item()` sync mỗi step, GPU vẫn bị nghẽn bởi kernel launch + đồng bộ CPU–GPU, trong khi tạo tới 8 tiến trình DataLoader lại tốn thêm chi phí khởi tạo worker và IPC queue.

### Lượt 2: `batch_pin`
- **Nút thắt:** Batch 16 quá nhỏ không lấp đầy SM của T4, truyền pageable memory chặn CPU, và `loss.item()` sync mỗi bước.
- **Thay đổi:** Tăng `BATCH_SIZE = 128` (kèm `lr = 0.1` để giữ hội tụ trong 1 epoch), `INFER_BATCH = 256`, `NUM_WORKERS = 2`, bật `pin_memory=True`, `persistent_workers=True`, `non_blocking=True`, `opt.zero_grad(set_to_none=True)` và gom `loss.detach()` rồi mới `.item()` cuối epoch.
- **Số trước → sau:** Train `919 → 2,486 img/s` (**3.16× so với baseline**, `loss_tail = 1.944` giữ nguyên chất lượng); Infer `2,146 → 4,889 img/s` (**2.88×**), `p95` tăng lên `23.95 ms` do mỗi batch xử lý 256 ảnh thay vì 16 ảnh.
- **Vì sao:** Batch lớn hơn 8×–16× giảm mạnh số lần launch kernel và số lần đồng bộ, lấp đầy các SM trên T4 và truyền bộ nhớ bất đồng bộ qua DMA (`pin_memory`).

### Lượt 3: `gpu_preproc` *(Cải thiện mạnh Infer, nhưng hơi giảm Train — giải thích bằng số)*
- **Nút thắt:** Ở `batch_pin`, CPU vẫn phải `Image.fromarray().resize((64, 64))` và `ToTensor` từng ảnh thành `float32` rồi đẩy qua PCIe (gấp 4× kích thước `uint8`).
- **Thay đổi:** `ParcelImages` trả thẳng tensor `uint8` `(32, 32, 3)`; toàn bộ bước `permute`, chia `255.0`, `F.interpolate(..., size=(64, 64), mode="bilinear", antialias=True)` và normalize chạy song song trên GPU.
- **Số trước → sau:**
  - Infer tăng vọt `4,889 → 9,099 img/s` (**5.36× baseline**, `+86%` so với `batch_pin`), `agreement = 99.75%`.
  - Train **giảm nhẹ** `2,486 → 2,057 img/s` (`-17%`).
- **Vì sao:** Ở inference, forward rất nhanh nên CPU PIL resize trước đó là nút thắt cổ chai thực sự — đẩy lên GPU giải phóng hoàn toàn DataLoader. Ngược lại ở training trên máy Colab Pro **8 vCPU**, 2 CPU worker đã chuẩn bị kịp batch trong lúc GPU làm forward+backward fp32, nên đưa thêm kernel `F.interpolate(antialias=True)` lên GPU làm tăng nhẹ tổng thời gian tính của GPU.

### Lượt 4: `amp_fp16` *(Lượt tối ưu tốt nhất — xuất ra `results/s1.json`)*
- **Nút thắt:** Toàn bộ phép tích chập ResNet-18 vẫn chạy ở `fp32` nên chưa dùng Tensor Core FP16 trên T4 (`sm_75`).
- **Thay đổi:** Bật `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` khi train; chuyển model sang `half()` + `memory_format=torch.channels_last` + `torch.backends.cudnn.benchmark = True` khi inference.
- **Số trước → sau:**
  - Infer tăng bùng nổ `9,099 → 25,720 img/s` (**15.16× baseline**), `p95` giảm sâu từ `25.94 → 7.51 ms` (**giảm 3.45× độ trễ mỗi batch 256 ảnh**), `agreement = 99.65%` (vượt chuẩn `>= 98%`).
  - Train tăng lại `2,057 → 2,138 img/s` (`2.71× baseline`, `loss_tail = 1.900` tốt hơn baseline `1.940`).
- **Vì sao:** Tensor Core FP16 trên Tesla T4 có thông lượng tính toán gấp nhiều lần FP32, đồng thời bố cục `channels_last` (NHWC) giúp cuDNN chọn được kernel Tensor Core tối ưu nhất; giảm băng thông đọc/ghi activation xuống một nửa giúp cả throughput lẫn p95 latency cải thiện vượt bậc.
