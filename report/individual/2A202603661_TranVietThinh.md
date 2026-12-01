# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Trần Việt Thịnh
- MSSV: 2A202603661
- Lớp: K5 · L3/L4 · Track 2
- Email: thinhkesat@gmail.com
- Link repo bài nộp: https://github.com/ThinhTran-codee/K5-L3L4-Track2-DAY17-TranVietThinh-2A202603661-GPU-Platform
- Ngày học Day17 theo lịch lớp: 2026-12-01
- Môi trường S1 và laptop S2:
  - **S1 (GPU):** Google Colab Pro — NVIDIA Tesla T4 (15,360 MiB, `sm_75`), Driver `580.82.07`, CUDA `13.0`, cuDNN `92800`, PyTorch `2.14.1+cu130`, Python `3.13.16`, 8 vCPU (`results/env.json`).
  - **S2 & S3 (Laptop):** Windows, Python `3.12.0`, 8 logical workers (`results/local.json`).
- Nguồn S1: **Số đo GPU thật của bản thân trên NVIDIA Tesla T4** (không dùng fixture dự phòng).

## 2. Tóm tắt cách làm

Bài lab đi theo chuỗi liên kết số đo từ phần trước sang phần sau:
1. **CP1 (Chuẩn bị):** Khai báo MSSV `2A202603661` vào `submission/student.txt`, kiểm tra môi trường laptop (`results/local.json`) và môi trường GPU T4 (`results/env.json`), tải dataset 10k ảnh (`data/cifar10k.npz`).
2. **CP2 / S1 (Một GPU):** Profile baseline trên Tesla T4 cho thấy 73.2% thời gian bước nằm ở compute/sync (`19.37 ms`) và 26.8% ở chờ dữ liệu (`7.09 ms`). Từ đó thực hiện tuần tự 4 lượt đo (`workers8`, `batch_pin`, `gpu_preproc`, `amp_fp16`), giữ nguyên độ khớp dự đoán `>= 99.65%` và xuất `results/s1.json` (`X_gpu_img_s = 25,720.3 img/s`, `T_cold_s = 0.435 s`).
3. **CP3–CP4 / S2 (Cụm trên laptop):** Ghi và commit dự đoán (`submission/s2/predictions.yaml`) trước khi đo matrix; sửa lỗi `spawn` và `pickle` ở `demo_spawn.py` và `executors.py`, viết `run_async` dùng `asyncio.Semaphore`; đo đủ 12/12 ô matrix và đường scaling W1 (`n = 1, 2, 4, 8`) fit định luật Amdahl (`s ≈ 0.23`); sửa 2 lỗi shard (`blake2b` + full `parcel_id`) đạt `imbalance = 1.02×`; viết `policy_queue` và chạy so sánh với `policy_cpu` theo đúng `T_cold = 0.435 s` từ S1.
4. **CP5 / S3 (Thiết kế scale 100×):** Chọn hệ thống **LogiX-VN Parcel Classifier** mở rộng lên 100 làn băng chuyền (`peak_rps = 2,000`, SLO `p95 ≤ 200 ms`), sizing 3 tầng (`api-gateway`, `preprocess-worker`, `resnet-inference`), viết 3 manifest Kubernetes/KEDA và kiểm tra nhất quán bằng `python run.py s3 check` (đạt 22/22).

## 3. Kết quả và bằng chứng

### S1 — GPU
- Phân tích stack: [STACK.md](../../submission/s1/STACK.md)
- Nhật ký tối ưu & phân tích bước không giúp ích: [OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- Kết quả xuất chuẩn: [s1.json](../../results/s1.json) (`valid: true`, Tesla T4, tag `amp_fp16`: `25,720.3 img/s`, `p95 = 7.51 ms`, `T_cold_s = 0.435 s`, `agreement = 99.65%`)
- Bằng chứng môi trường & raw benchmark/profile:
  - [env.json](../../results/env.json)
  - [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)
  - [bench_baseline.json](../../results/s1/bench_baseline.json) (Train `788 img/s`, Infer `1,697 img/s`)
  - [bench_workers8.json](../../results/s1/bench_workers8.json) (thay đổi ít hiệu quả: Train `919 img/s` `1.17×`, Infer `2,146 img/s` `1.26×`, p95 tệ hơn `3.91 → 5.66 ms`)
  - [bench_batch_pin.json](../../results/s1/bench_batch_pin.json) (Train đạt đỉnh `2,486 img/s` `3.16×`, Infer `4,889 img/s` `2.88×`)
  - [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json) (Infer `9,099 img/s` `5.36×`, Train `2,057 img/s` — giải thích vì sao giảm nhẹ train trên máy 8 vCPU)
  - [bench_amp_fp16.json](../../results/s1/bench_amp_fp16.json) (tag export: Infer `25,720 img/s` `15.16×`, Train `2,138 img/s` `2.71×`, `loss_tail = 1.900`)

### S2 — Cụm worker
- Dự đoán ban đầu (lưu và commit **trước** matrix tại commit `5987768`): [predictions.yaml](../../submission/s2/predictions.yaml)
- Phân tích dự đoán vs đo, Amdahl `s` và so sánh policy: [FINDINGS.md](../../submission/s2/FINDINGS.md)
- Kết quả tổng hợp: [s2.json](../../results/s2.json)
- Bằng chứng chi tiết:
  - [local.json](../../results/local.json)
  - [matrix.json](../../results/s2/matrix.json) (12/12 ô thành công)
  - [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (`S(1)=1.00`, `S(2)=2.00`, `S(4)=2.68`, `S(8)=2.84`, Amdahl `s ≈ 0.23`)
  - [shard.json](../../results/s2/shard.json) (`6000/6000` xử lý đúng 1 lần, `duplicates = 0`, `missing = 0`, `imbalance = 1.02×`)
  - [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`p95_wait = 187.0 s`, `cost = 39,141.4`) vs [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`p95_wait = 2.0 s`, `cost = 500.0`, `0%` vi phạm SLO)

### S3 — Thiết kế scale
- Chủ đề: **LogiX-VN Parcel Classifier (100× Scale)**
- Đặc tả máy kiểm: [design.yaml](../../submission/s3/design.yaml)
- Tài liệu thiết kế trả lời đủ 8 câu hỏi: [DESIGN.md](../../submission/s3/DESIGN.md)
- Manifests Kubernetes & KEDA (3 file):
  - [01-gateway-deployment.yaml](../../submission/s3/manifests/01-gateway-deployment.yaml)
  - [02-inference-deployment.yaml](../../submission/s3/manifests/02-inference-deployment.yaml)
  - [03-keda-scaledobject.yaml](../../submission/s3/manifests/03-keda-scaledobject.yaml)

## 4. Quyết định kỹ thuật

- **S1 — Kết hợp `uint8` GPU preprocessing + FP16 `channels_last`:** Giảm 4× dung lượng truyền PCIe và kích hoạt Tensor Core Turing trên T4, nâng throughput inference từ `1,697` lên `25,720 img/s` (`15.16×`) và kéo `p95` batch 256 từ `25.94 ms` xuống `7.51 ms` trong khi giữ `agreement = 99.65%`.
- **S2 — Thiết kế `policy_queue` theo EMA tốc độ đến + backlog + cửa sổ ổn định:** Khắc phục hoàn toàn điểm mù của HPA theo CPU trên workload IO-bound (CPU tối đa chỉ 15%). Trên 6 public seeds (với `T_cold` 10s–40s), chi phí đạt `0.71× – 1.04×` so với policy tham chiếu (đạt 8/8 điểm).
- **Con số bảo vệ trong vấn đáp:** **`replicas_peak = 3` ở tầng `resnet-inference`** (`submission/s3/design.yaml`).
  - *Nguồn & công thức:* `ceil(λ_peak × load_share / (X × ρ)) = ceil(2000 × 1.0 / (1000 × 0.7)) = ceil(2.857) = 3` replica (đơn vị: pod, mỗi pod 1 GPU NVIDIA T4).
  - *Tác động khi đầu vào đổi:* Nếu tăng `peak_rps` lên 3,000 RPS (tăng 1.5×), số replica đỉnh tăng lên `ceil(3000 / 700) = 5` GPU; hoặc nếu tối ưu thêm TensorRT INT8 nâng `X` lên `1,500 RPS/GPU`, số replica đỉnh giảm xuống `ceil(2000 / 1050) = 2` GPU (tiết kiệm 33% chi phí GPU giờ cao điểm).

## 5. Khó khăn và cách xử lý

1. **Tải dữ liệu CIFAR-10 chậm trên Colab:** `torchvision` tải đơn luồng từ `cs.toronto.edu` chỉ đạt ~23% sau 10 phút và làm Colab hiện cảnh báo tắt GPU. *Xử lý:* dùng `aria2c -x 16 -s 16` tải song song 16 luồng vào `data/raw/` rồi chạy `python run.py s1 data` (không sửa file `FROZEN`), rút thời gian tải xuống ~15 giây.
2. **Colab tự chuyển về runtime CPU trong lần chạy đầu:** Phát hiện qua `results/env.json` báo `"cuda_available": false` nên đã loại bỏ bản đo lỗi, kết nối lại đúng runtime `Tesla T4` và chạy lại toàn bộ 5 tag hợp lệ.
3. **Lỗi `spawn` và `pickle` trên Windows ở S2:** `demo_spawn.py` thiếu guard `if __name__ == "__main__":` và `run_processes` dùng `lambda` không pickle được. *Xử lý:* thêm guard `__main__` và tách hàm top-level `_apply_task`.

## 6. Tự đánh giá

- **Tiến độ Checkpoints:** Hoàn thành đủ **CP1, CP2, CP3, CP4, CP5** (`python run.py status` đạt **14/14**, `python run.py s3 check` đạt **22/22**, không có cảnh báo `FROZEN`).
- **Điểm tự kiểm công khai (`python run.py grade`):** **67/67 điểm script ước tính** (S1: 25/25, S2: 30/30, S3: 12/12). Phần 33 điểm TA chấm nội dung + vấn đáp 2 phút chưa tính trong script; các ngưỡng GPU S1 vẫn là mục tiêu thực hành tạm thời theo `RUBRIC.md`.
- **Sử dụng công cụ AI:** Có sử dụng trợ lý AI (Antigravity) để giải thích khái niệm, chẩn đoán lỗi môi trường Colab/Windows, gợi ý cấu trúc code tối ưu (`pipeline.py`, `executors.py`, `shard.py`, `policy.py`) và kiểm tra công thức nhất quán S3. Toàn bộ số đo trong `results/` đều được tự chạy thật trên Tesla T4 (Colab) và laptop Windows cá nhân, đã tự kiểm chứng lại bằng `status`, `s3 check` và `grade`.

## 7. Tài liệu tham khảo

- Tài liệu đề bài và hướng dẫn trong repo: `README.md`, `docs/setup.md`, `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`, `RUBRIC.md`, `RULES.md`.
- Tài liệu chính thức PyTorch AMP (`torch.amp.autocast`, `GradScaler`), `channels_last`, Python `multiprocessing` (`spawn`), `asyncio.Semaphore`, `hashlib.blake2b` và KEDA `ScaledObject`.
