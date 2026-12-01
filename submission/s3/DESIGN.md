# LogiX-VN Parcel Classifier — Thiết kế Scale 100×

> Bằng chứng dẫn chiếu trực tiếp từ số đo thực tế: `results/s1.json` (Tesla T4, `amp_fp16`: `X_gpu_img_s = 25,720.3 img/s`, `p95 = 7.51 ms`, `T_cold_s = 0.435 s`) và `results/s2.json` (`queue_policy_p95_wait_s = 2.0 s` vs `cpu_policy_p95_wait_s = 187.0 s`).

## 1. Ứng dụng và tải
- **Ứng dụng:** Dịch vụ phân loại ảnh kiện hàng theo thời gian thực cho băng chuyền phân loại tự động của **LogiX-VN** (10 lớp loại kiện hàng, dùng model ResNet-18 từ Phần ①).
- **Luồng 1 request:** Camera trạm quét chụp ảnh kiện hàng → `api-gateway` nhận HTTP request, kiểm tra kích thước/format → `preprocess-worker` giải mã, gắn metadata/shard theo `parcel_id` và đẩy tensor `uint8` vào Redis queue → `resnet-inference` gom dynamic batch trên GPU, suy luận FP16 và trả nhãn về bộ điều khiển cần gạt băng chuyền.
- **Giả định tải (100×):**
  - 1 làn băng chuyền thử nghiệm xử lý tối đa ~20 kiện/giây ở giờ cao điểm → mở rộng **100 làn** cho tải đỉnh **`λ_peak = 2,000 RPS`** (2,000 ảnh/giây).
  - Mức chênh cao điểm / trung bình: **`peak_to_avg = 4`** (trung bình ~500 RPS cả ngày, vọt lên 2,000 RPS khung 18:00–22:00 giờ cắt đơn flash-sale).
  - **SLO:** **`p95 ≤ 200 ms`** (kiện hàng cần được phân loại trước khi trôi tới cần gạt phân làn).

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào
- **`api-gateway` (IO-bound):** Chờ socket/network tới Redis và client camera. Theo kết quả S2 (`w3`), `async`/`threads` đạt speed-up ~8× trên 8 worker với overhead rất thấp nên dùng async server (uvicorn/FastAPI hoặc Envoy) cho tầng này.
- **`preprocess-worker` (CPU-bound):** Decode ảnh/validate metadata bằng Python & thư viện C. Theo S2 (`w1`/`w2` và đường scaling Amdahl `s ≈ 0.22–0.26`), code Python thuần bị nghẽn GIL ở ~1.1× khi dùng threads và chỉ đạt ~2.84× trên 8 process do overhead `spawn`; ngược lại thư viện C (`w2`) đạt ~4.72× với threads. Vì vậy tầng này đẩy bước resize/normalize sang GPU (truyền `uint8` nhỏ hơn 4× qua mạng/PCIe) và dùng C-backed decode + multi-worker.
- **`resnet-inference` (GPU-bound):** Chạy forward ResNet-18 trên GPU T4. Dẫn số từ S1 (`X_gpu_img_s = 25,720.3 img/s`, `T_cold_s = 0.435 s` cho bước load model + batch đầu) và S2 (`queue_policy_p95_wait_s = 2.0s` so với `cpu_policy_p95_wait_s = 187.0s`): khi workload chờ queue/IO, CPU utilization của worker rất thấp (~15%), nên scale theo CPU thất bại hoàn toàn — bắt buộc scale theo **độ dài hàng đợi (`queue_depth`)** kết hợp pre-warm theo lịch.

## 3. Sizing
Công thức cho từng tầng:
- Số replica đỉnh: `replicas_peak = ceil(λ · load_share / (X · ρ))` với `ρ = 0.7`
- Số request đang xử lý đồng thời (Little's Law): `L = λ · W`

| Tầng | Bound | λ (RPS) | X (RPS/replica) | ρ | `replicas_peak` | `replicas_min` | W (s) | L = λW | `T_cold` (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `api-gateway` | IO | 2,000 | 400 | 0.7 | **8** | 2 | 0.015 | 30.0 | 3.0 |
| `preprocess-worker` | CPU | 2,000 | 500 | 0.7 | **6** | 2 | 0.025 | 50.0 | 5.0 |
| `resnet-inference` | GPU | 2,000 | 1,000 | 0.7 | **3** | 1 | 0.065 | 130.0 | 20.0 |

- **Giải thích chọn `X = 1,000 RPS/GPU` cho `resnet-inference`:** Dù offline throughput tối đa của T4 (batch 256, FP16 `channels_last`) đạt **`25,720 img/s`** (`p95 = 7.51 ms` trong S1), trong hệ thống serving trực tuyến cần tính thêm network serialization, dynamic batching wait (`MAX_BATCH_WAIT_MS = 25 ms`), batch nhỏ hơn (`MAX_BATCH_SIZE = 64`) và biên độ an toàn cho tổng SLO `p95 ≤ 200 ms` (15 ms gateway + 25 ms preprocess + ~65 ms queue+infer = ~105 ms < 200 ms), nên lấy mức phục vụ bảo thủ `1,000 RPS/T4`.
- **Headroom cho cold start (`λ · T_cold`):** Dù bước load trọng số ResNet-18 + batch đầu trong S1 chỉ mất `0.435s`, thời gian cold start thực tế của một pod GPU Kubernetes (schedule pod + khởi động container/CUDA + load model `0.435s`) khoảng `T_cold = 20s`. Với `λ_peak = 2,000 RPS`, trong 20s sẽ có `2,000 × 20 = 40,000` request đổ tới. Nếu đang có sẵn 1 replica (phục vụ 20,000 request trong 20s), hàng đợi có thể tích tới ~20,000 request và vỡ SLO 200 ms. Giải pháp: **pre-warm theo lịch** (`cron` trigger trong KEDA bật sẵn `3` replica trước 17:50) + **queue-depth trigger** để ứng phó đột biến ngoài giờ.

## 4. Kiến trúc
```mermaid
flowchart LR
  Cam["100 Sorting Lane Cameras<br/>(peak 2,000 RPS)"] --> GW["api-gateway<br/>(Deployment · IO · 2–8 pods)<br/>scale: concurrency"]
  GW --> Pre["preprocess-worker<br/>(Deployment · CPU · 2–6 pods)<br/>shard: blake2b(parcel_id)"]
  Pre --> Q[("Redis Queue<br/>parcel_infer_queue")]
  Q --> KEDA["KEDA ScaledObject<br/>(queue_depth + 17:50 cron)"]
  KEDA -. scale 1..6 .-> GPU["resnet-inference<br/>(Deployment · 1× T4/pod · 1–3 peak)<br/>readinessProbe: model loaded"]
  Q --> GPU
  GPU --> Div["Conveyor Diverter Controller<br/>(SLO p95 ≤ 200 ms)"]
```

- **Vì sao không scale tầng GPU theo CPU:** Như đã chứng minh ở S2 (`autoscale --policy cpu` cho `p95 wait = 187.0s` trong khi `policy queue` giảm xuống `2.0s`), CPU của pod GPU/IO-bound không phản ánh độ dài hàng đợi. Dùng KEDA `ScaledObject` theo `listLength` của Redis kết hợp `cron` trước giờ cao điểm tránh hoàn toàn trễ do cold start.

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào
- **Loại & số lượng:** **NVIDIA T4 (16 GB VRAM)**, tối thiểu 1 GPU (off-peak), đỉnh 3 GPU (peak), giới hạn tối đa 6 GPU (khi đột biến vượt dự báo).
- **Chế độ chia sẻ:** **`dedicated` (1 GPU/replica)** thay vì time-slicing hay MIG vì:
  - T4 (Turing `sm_75`) **không hỗ trợ MIG** (MIG chỉ có từ Ampere A100/A30/H100).
  - Ở peak 2,000 RPS, mỗi replica đã chạy ở ~67–70% công suất (667–1,000 RPS), nên time-slicing sẽ gây tranh chấp context-switch và kéo đuôi p95 vượt 200 ms.
- **Quota giữa các team:** Nếu dùng chung cluster với team huấn luyện (training batch jobs), dùng **Kueue** tạo 2 ClusterQueue: `serving-cq` (priority cao, đảm bảo quota cố định 3 T4 không bị preempt) và `training-cq` (priority thấp, có thể mượn GPU rảnh ngoài khung 18:00–22:00 và bị preempt khi `serving-cq` scale lên).

## 6. Manifest
Đặt tại `submission/s3/manifests/` (3 file YAML hợp lệ):
- `01-gateway-deployment.yaml`: `Deployment` + `Service` cho `api-gateway` (có giới hạn `MAX_IMAGE_BYTES`, `readinessProbe`, `livenessProbe`).
- `02-inference-deployment.yaml`: `Deployment` + `Service` cho `resnet-inference` (`nvidia.com/gpu: 1` số nguyên, `startupProbe` + `readinessProbe` chỉ Ready khi model đã load xong vào VRAM).
- `03-keda-scaledobject.yaml`: `KEDA ScaledObject` (scale theo `redis listLength` + `cron` pre-warm 17:50–22:00) + `PodDisruptionBudget`.

## 7. Khi nó hỏng (Failure Modes)
1. **Bão cold start lúc 18:00 (Flash-sale surge):** Hàng đợi tăng nhanh hơn 20s load model của GPU pod mới.
   - *Phát hiện:* Cảnh báo Prometheus khi `parcel_queue_depth > 2000` hoặc `p95_e2e_latency_ms > 150 ms` trong 15s khi `ready_gpu_pods < desired_gpu_pods`.
   - *Phản ứng:* Pre-warm tự động lúc 17:50 (`minReplicaCount=3`), giữ `cooldownPeriod=60s` tránh scale-down sớm, giới hạn `MAX_BATCH_WAIT_MS=25`.
2. **Ảnh lỗi / kích thước quá lớn từ camera làm treo batch hoặc CUDA OOM:**
   - *Phát hiện:* Sự kiện `OOMKilled` ở container inference, tỷ lệ `decode_error_rate > 0.5%`, hoặc tăng đột biến HTTP 422/500.
   - *Phản ứng:* Chặn ảnh > 2 MB ngay tại `api-gateway`, đẩy frame lỗi sang Dead-Letter Queue (DLQ) và điều hướng kiện hàng vào làn kiểm tra thủ công thay vì làm sập cả batch.
3. **Lệch tải theo kho (Depot skew — VD kho HCM chiếm 45% lưu lượng):**
   - *Phát hiện:* Độ lệch consumer lag giữa các partition > 1.25× hoặc độ dài queue 1 worker > 3× trung vị.
   - *Phản ứng:* Shard theo toàn bộ `parcel_id` bằng hash tất định `blake2b` (đã chứng minh ở S2 đạt imbalance `1.02×`, 0 mất/trùng kiện) thay vì shard theo mã kho.

## 8. Chi phí và phương án rẻ hơn
- **Đơn giá tham chiếu:** T4 on-demand ≈ **\$0.53 / GPU-giờ** (tương đương AWS `g4dn.xlarge`).
- **GPU-giờ / ngày:**
  - Mức tối thiểu (1 T4 × 24h): **24 GPU-giờ/ngày** (~\$12.72/ngày).
  - Mức đỉnh tối đa (3 T4 × 24h): **72 GPU-giờ/ngày** (~\$38.16/ngày).
  - Mức thực tế có autoscale (4h peak × 3 GPU + 20h off-peak × 1 GPU): **32 GPU-giờ/ngày** (~\$16.96/ngày).
- **Chi phí / 1,000 request:** Với trung bình 500 RPS = 43.2 triệu request/ngày → `\$16.96 / 43,200 ≈ \$0.0004 / 1,000 requests`.
- **Phương án rẻ hơn & đánh đổi:**
  - Dùng **Spot/Preemptible T4** (giảm ~60–70% giá, còn ~\$0.18/GPU-giờ) cho 2 replica tăng cường giờ cao điểm, chỉ giữ 1 replica On-Demand nền; hoặc xuất model sang **TensorRT INT8** giúp tăng gấp đôi throughput (chỉ cần 2 T4 ở peak thay vì 3).
  - *Cái giá phải trả:* Spot GPU có nguy cơ bị thu hồi đột ngột (cần chịu được 20s cold start khi thay thế pod); TensorRT INT8 cần bộ dữ liệu calibration và thêm bước kiểm tra độ khớp dự đoán (`agreement >= 98%`) mỗi khi cập nhật model.
