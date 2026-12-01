# Section 2 · Findings (`FINDINGS.md`)

> Dự đoán ban đầu được lưu và commit trước khi đo tại commit `5987768` (`submission/s2/predictions.yaml`, `n_workers: 8`).

## 1. So sánh dự đoán và số đo Matrix (`n_workers = 8`)

| Workload | Chế độ | Dự đoán | Thực đo (speed-up) | Thời gian (s) | Nhận xét / Giải thích ô đoán lệch |
|---|---|---:|---:|---:|---|
| **W1** (`route_cost`, Python thuần) | `sequential` | 1.00× | 1.00× | 2.71s | Baseline |
| | `threads` | 1.00× | **1.12×** | 2.43s | Khớp (nhiễu đo nhẹ; GIL giữ Python bytecode tuần tự) |
| | `processes` | 5.50× | **2.32×** | 1.17s | **Đoán cao hơn thực tế:** trên Windows dùng `spawn`, khởi động 8 tiến trình + import lại module tốn overhead đáng kể so với tổng thời gian việc chỉ 2.71s, đồng thời máy có 4 nhân vật lý (8 luồng logic) nên không thể đạt 5.5× |
| | `async` | 1.00× | **1.05×** | 2.59s | Khớp (CPU-bound chặn event loop đơn luồng) |
| **W2** (`checksum`, `sha256` C) | `sequential` | 1.00× | 1.00× | 1.54s | Baseline |
| | `threads` | 5.50× | **4.72×** | 0.33s | Khá sát: `hashlib.sha256` nhả GIL trong C nên threads chạy song song thực sự với chi phí tạo thread rất nhỏ |
| | `processes` | 5.00× | **2.17×** | 0.71s | **Đoán cao hơn thực tế:** việc gốc chỉ mất 1.54s, nên chi phí `spawn` 8 process trên Windows chiếm gần một nửa tổng thời gian chạy (0.71s vs 0.33s của threads) |
| | `async` | 1.00× | **0.98×** | 1.57s | Khớp (hàm C blocking vẫn chạy tuần tự trong event loop) |
| **W3** (`remote_call`, IO 60 ms) | `sequential` | 1.00× | 1.00× | 7.23s | Baseline |
| | `threads` | 7.50× | **8.41×** | 0.86s | Khá sát (~8× nhờ chồng lấp chờ socket IO trên 8 luồng; >8× nhẹ do dao động timer/loopback) |
| | `processes` | 6.50× | **5.58×** | 1.29s | Khá sát: chồng lấp IO tốt nhưng mất thêm ~0.4s overhead `spawn` 8 process |
| | `async` | 7.80× | **8.00×** | 0.90s | Rất sát: `asyncio.Semaphore(8)` giữ đúng 8 request song song trên 1 tiến trình |

## 2. Đường cong Scaling W1 (`processes`) và Định luật Amdahl

Số đo từ `results/s2/scale_w1_processes.json`:

| Số process `n` | Thời gian (s) | Speed-up `S(n)` | Hiệu suất `S(n)/n` |
|---:|---:|---:|---:|
| 1 | 3.36s | 1.00× | 100% |
| 2 | 1.68s | 2.00× | 100% |
| 4 | 1.25s | 2.68× | 67% |
| 8 | 1.18s | 2.84× | 35% |

Áp dụng định luật Amdahl $S(n) = \frac{1}{s + (1 - s)/n}$:
- Tại `n = 4`: $s = \frac{1/2.68 - 1/4}{1 - 1/4} \approx 0.164$
- Tại `n = 8`: $s = \frac{1/2.84 - 1/8}{1 - 1/8} \approx 0.260$
- Fit tổng thể trên 4 điểm cho **`s ≈ 0.23`** (khoảng 23% tổng thời gian không song song hóa được).
- **Ý nghĩa:** Phần không song song hóa được đến từ chi phí khởi tạo `ProcessPoolExecutor` theo chế độ `spawn` (tạo tiến trình mới, import module, pickle/unpickle tham số và kết quả) cùng giới hạn nhân vật lý của CPU laptop (tăng từ 4 lên 8 process chỉ tăng thêm ~6% speed-up từ 2.68× lên 2.84× trong khi hiệu suất rơi từ 67% xuống 35%).

## 3. Chia dữ liệu (`shard`)

Sửa hai lỗi trong `lab/s2/shard.py`:
1. **Hash không ổn định giữa các tiến trình:** `hash(key)` thay đổi theo `PYTHONHASHSEED` ngẫu nhiên ở mỗi tiến trình `spawn`, gây mất và trùng kiện. Thay bằng `hashlib.blake2b` tất định.
2. **Lệch tải theo mã kho:** chia theo prefix kho (`HCM` chiếm 45%, `HN` chiếm 25%) làm một worker gánh quá tải. Đổi khóa sang toàn bộ `parcel_id`.

Kết quả (`results/s2/shard.json`): `processed_once = 6000/6000`, `duplicates = 0`, `missing = 0`, phân bổ `[1495, 1526, 1502, 1477]`, **`imbalance = 1.02×`** (đạt yêu cầu `≤ 1.25×`).

## 4. So sánh Autoscaler: Policy CPU (A) vs Policy Queue (B)

> Ghi chú: Lần chạy hiện tại dùng `cold_s = 20.0s` (fallback từ `fixtures/s1_example.json`, seed `1617`). Cần chạy lại `s2 autoscale` + `s2 export` và cập nhật bảng này sau khi có `results/s1.json` từ Colab/Kaggle.

| Chỉ số (seed 1617, `cold_s = 20.0s`) | Policy A (`cpu`) | Policy B (`queue`) | Chênh lệch |
|---|---:|---:|---:|
| `p95_wait_s` | 187.0 s | **12.0 s** | Giảm **15.6×** |
| `worker_seconds` | 272.0 | 795.0 | Tăng 2.9× tài nguyên |
| `late_task_seconds` (quá SLO 2s) | 194,347.0 | **11,668.0** | Giảm **16.7×** |
| **Tổng `cost`** (`worker_s + 0.2 × late`) | 39,141.4 | **3,128.6** | Giảm **12.5×** |
| Tỷ lệ vi phạm SLO (`> 2s`) | 93.8% | 84.3% | Giảm 9.5 điểm % |

- **Vì sao Policy A (`cpu`) thất bại:** Workload là IO-bound nên ngay cả khi worker bận 100%, mức CPU chỉ đạt ~15% (thấp xa ngưỡng target 60% của HPA). Do đó Policy A giữ nguyên 1 worker suốt cả phiên, để hàng đợi phình lên >1,500 việc và `p95 wait = 187s`.
- **Cách Policy B (`queue`) cải thiện:** Ước lượng tốc độ đến bằng EMA từ `running + Δwaiting/Δt`, tính số worker theo cả tốc độ đến lẫn backlog cần xả, tính đến số worker `starting` đang khởi động để tránh đếm trùng, và giữ cửa sổ ổn định khi scale-down (tránh tắt sớm rồi phải trả lại `T_cold`). Trên 6 bài kiểm tra public seeds của grader, tỷ lệ chi phí so với policy tham chiếu đạt `0.71× – 1.04×` (đạt 8/8 điểm, dưới ngưỡng `1.25×`).
