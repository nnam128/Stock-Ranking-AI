# Thử thêm OHLCV và cross-sectional rank vào bản final

Ngày 25/11/2026. Đã chạy 16 lượt trên Modal, tải về đủ 48 checkpoint và đánh giá
trên CPU. **Chưa có bằng chứng rằng các đầu vào bổ sung cải thiện q NDCG@10** theo
protocol này. Giữ nguyên bản final trong decision016, config, weights và ZIP cũ.
Root README vẫn để trống.

## Phạm vi và cách tạo đầu vào

| Biến thể | Temporal | Snapshot | Tổng features | Tham số |
|---|---:|---:|---:|---:|
| base47 | 10 | 37 | 47 | 598.017 |
| ohlcv52 | 15 | 37 | 52 | 599.937 |
| ranks57 | 10 | 47 | 57 | 599.297 |
| both62 | 15 | 47 | 62 | 601.217 |

- P01–P04 là log của open/high/low/close đang lưu trong bảng features; P05 là
  log1p(volume). Chuẩn hóa tiếp bằng mean/scale chỉ fit trên train. Đây là mức
  giá/volume, chưa phải một thử nghiệm riêng về giá chia cho previous close.
- R01–R10 là percentile rank hiện tại của T01–T10 giữa các cổ phiếu cùng market
  và ngày. Công thức `(average_rank - 1)/(n - 1)`, ascending; singleton/constant
  tie có giá trị trung tính 0,5. Không xếp hạng future return hoặc q để làm input.
- T01–T10 lần lượt là ret1, ret5, ret20, vol20, log dollar volume, volume ratio20,
  distance MA20, intraday range, candle body và drawdown20.
- Loại các peer có input flags không hợp lệ; giữ NaN của input không hợp lệ.
  Target availability/masks không tham gia xây rank hoặc lọc inference dates.
- P thêm vào lịch sử GRU; R thêm vào snapshot Transformer. Default feature schema
  vẫn là 47; chỉ config opt-in mới nhận P/R.

## So sánh được giữ cố định

Hai encoder, concat fusion và return head như bản final: GRU128×2,
Transformer128×2/8 attention heads/FF512, fusion128, head `[64,32]`, dropout0,1.
Lookback20, horizon20; batch32; Huber delta1, tail weight1, không loss rank phụ.
Fine-tune AdamW, LR encoder3e-5/head3e-4, weight decay1e-4, clip1,
max20 epochs/patience5. Chọn **best_finetuned.pt** bằng q NDCG@10 trong các epoch
đã train, không chọn checkpoint epoch0 để lẫn với fine-tune.

Mỗi biến thể dùng hai seed7/42 và hai fold:

| Validation | Train | Train queries | Labeled validation queries | Input-only validation sessions |
|---|---|---:|---:|---:|
| 2022 | 2020–2021 | 404 | 230 | 251 |
| 2023 | 2020–2022 | 655 | 229 | 250 |

Tất cả biến thể trong cùng fold dùng cùng ngày train/validation của đối chứng.
Scalers của 47 feature cũ và target transforms được kiểm tra giữ nguyên.

Khởi tạo từ cùng checkpoint SSL 47 feature của từng fold/seed, widen đúng hai
input matrices khi cần và đặt cột mới bằng 0. Nhờ vậy hàm dự báo ban đầu được
giữ nguyên, thay vì khởi tạo lại toàn bộ encoder. Sau đó fine-tune toàn bộ model;
các cột mới nhận gradient. **Chưa pretrain bổ sung trên P/R**. Kết luận chỉ áp
dụng cách mở rộng rồi fine-tune này; chưa kết luận mọi cách dùng OHLCV/rank đều
không hiệu quả.

Hai job plan được commit trước khi chạy:

- `configs/experiments/us47_ohlcv_rank_2022.json`
- `configs/experiments/us47_ohlcv_rank_2023.json`

Quy tắc chọn bộ input: mean q NDCG@10 trên 2 fold × 2 seed, trọng số bằng nhau;
tie thì chọn ít feature hơn. Giữ seed7 là bản chính, seed42 là kiểm tra độ nhạy.
Không chọn lại seed, policy portfolio hoặc input bằng kết quả 2024–2026.

## Kết quả ranking

Các số dưới là replay CPU của checkpoint đã tải về, mean của 4 lượt mỗi biến
thể. Native GPU cũng cho cùng thứ tự chọn bộ input. NDCG@10=0,6402 từng chốt là
một lượt seed7/validation2023; không so trực tiếp với mean bốn lượt như cùng mẫu.

| Input | q NDCG@10 | q NDCG@5 | q Spearman IC | Return Spearman IC |
|---|---:|---:|---:|---:|
| **47 gốc** | **0,63781** | **0,58143** | **0,06493** | **0,04035** |
| +OHLCV | 0,63518 | 0,57885 | 0,05778 | 0,03724 |
| +rank | 0,63763 | 0,57831 | 0,06321 | 0,03951 |
| +OHLCV+rank | 0,63562 | 0,57903 | 0,05835 | 0,03770 |

Paired circular block bootstrap 20 phiên, 2.000 draws: average hai seed trên từng
ngày trước, bootstrap riêng từng năm rồi average hai năm. CI95% của chênh lệch
q NDCG@10 so với base:

| Input | Delta | CI95% |
|---|---:|---|
| +OHLCV | −0,00263 | [−0,01022; +0,00501] |
| +rank | −0,00018 | [−0,00395; +0,00368] |
| +OHLCV+rank | −0,00219 | [−0,01001; +0,00585] |

Các khoảng đều chứa 0: chưa phân biệt rõ bằng mẫu này; đây là CI thăm dò cho từng
so sánh, không phải bằng chứng đã hiệu chỉnh toàn bộ các thử nghiệm trước đây.
Protocol chọn base47 vì mean cao nhất và cấu trúc đơn giản hơn. Quyết định đã ghi
vào `protocol_selection.json` trước khi chạy đánh giá các năm sau.

## Backtest lịch sử: có tăng lợi nhuận, nhưng không đồng đều

Portfolio giữ đúng bản final: Top5 theo rank, decay0,5, cap35%, H=R20,
cash100.000, commission5bps + slippage5bps mỗi chiều. Input-only signals đủ toàn
bộ calendar, không lọc các ngày cuối năm theo nhãn tương lai.

Bảng là **mean hai seed của từng backtest năm chạy độc lập**. Mỗi năm reset vốn
và phase; không ghép hoặc cộng các cột thành lợi nhuận liên tục.

| Input | Return 2022 | Return 2023 | Sharpe 2022 | Sharpe 2023 | DD 2022 | DD 2023 |
|---|---:|---:|---:|---:|---:|---:|
| 47 gốc | −40,45% | +105,04% | −1,22 | 2,51 | 42,21% | 14,42% |
| +OHLCV | −47,94% | +126,28% | −1,49 | 2,76 | 49,61% | 14,76% |
| +rank | −37,10% | +110,33% | −1,04 | 2,61 | 39,13% | 12,50% |
| +OHLCV+rank | −45,78% | +127,27% | −1,41 | 2,77 | 47,48% | 15,02% |

Rank có kết quả portfolio lịch sử đáng quan tâm: giảm lỗ năm2022 và tăng nhẹ
năm2023 trong cả hai seed. Tuy nhiên ranking metric ưu tiên chưa tăng. Không
đổi tiêu chí lựa chọn sau khi thấy bảng portfolio; ranks57 được giữ như ứng viên
nghiên cứu, chưa thay model final.

## Replay các năm sau và độ nhạy

Vì lựa chọn historical là base47, selected và control trong phần later là **cùng
model**, không phải một chiến thắng của model có thêm feature. Không chạy thêm
ba biến thể bị loại trên later để chọn bằng lợi nhuận sau khi xem dữ liệu.

| Checkpoint base47 | Continuous Jan2024–Aug2026 | Sharpe | Max DD |
|---|---:|---:|---:|
| Seed7 | +216,50% | 1,45 | 30,07% |
| Seed42 | +145,31% | 1,29 | 28,03% |

Seed7 tái lập đúng đường NAV của bản final cũ. Giữ toàn bộ calendar, chờ thêm
0/5/10/15 phiên trước khi bắt đầu tín hiệu theo offsets đã khai báo trong plan:
return seed7 dao động +70,78% đến +216,50%; seed42 +44,81% đến +145,31%.
Không chọn offset tốt nhất. Điều này cho thấy hiệu quả phụ thuộc đáng kể vào
seed và phase tái cân bằng, dù weights không đổi.

Các giai đoạn 2022/2023 đã được dùng làm development folds; 2024–Aug2026 đã được
xem trong các vòng trước và khi chốt final. Đây là nghiên cứu thăm dò trên
universe cố định20 mã, không phải xác nhận trên holdout chưa từng xem. Giá khớp
adjusted-open/fractional, chưa mô phỏng tác động thị trường hoặc giới hạn thanh khoản.

## Artifacts và kiểm tra

Kết quả đầy đủ:
`artifacts/analysis/us47-ohlcv-rank-inputs-20261125/`.

- `historical_comparison.csv`: 16 lượt, epoch, dimensions, metrics, checkpoint path/hash.
- `historical_protocol_means.csv`, `historical_daily_metrics.csv`,
  `historical_ndcg10_delta_ci.csv`: số tổng hợp, theo ngày và bootstrap.
- `historical/*/`: dự báo, daily ranking metrics, net/gross NAV, lệnh và holdings.
- `later_comparison.csv`, `later/*/`, `phase_checks.csv`, `phase_summary.csv`.
- `checkpoint_inventory.json`: 48 checkpoint đã tải, hash, size và verified load.
- `historical_audit.json`: CPU/GPU replay, zero columns và đối chứng tái lập
  bitwise weights cho đủ 4 fold/seed. Max CPU/GPU NDCG error dưới0,001.
- `selected_input_strategy.zip`: bundle experimental của input được chọn (base47),
  seed7 và seed42, preprocessing JSON, metadata, rule và bảng kết quả. Không phải
  ZIP thay thế bản final. Dữ liệu gốc/feature vẫn cần từ repo.
- `zip_replay_audit.json`: giải nén ZIP, load lại cả hai seed, tính mới668 ngày
  dự báo/seed và backtest; không dùng cached predictions. Max NAV errors:
  seed7 `5,82e-11`, seed42 `2,91e-11`.

Hai nhóm checkpoint gốc, mỗi nhóm8 lượt và mỗi lượt3 checkpoint:

```text
artifacts/modal/us47-improve-custom-20261125T093136Z-33a264/  # validation2023
artifacts/modal/us47-improve-custom-20261125T093135Z-33b635/  # validation2022
```

Tên thư mục con: `{base47|ohlcv52|ranks57|both62}_{2022|2023}_seed{7|42}`.
Đọc `best_finetuned.pt` để dùng model sau train; `best.pt` có thể là epoch0 ở
một số lượt seed42, do runner còn lưu cả checkpoint tốt nhất tính từ khởi tạo.
`backbone_pretrained.pt` lưu trạng thái trước fine-tune cho audit.

Tests: **440 passed**. Có kiểm tra as-of ranks, invalid peers, ties, không đổi
quá khứ khi sửa OHLCV tương lai, cohort/scalers cũ, preserved initial outputs,
gradient cột mới và checkpoint round trip. Full README vẫn0 bytes.

Tái chạy tổng hợp và replay từ repo root, sau khi có đủ artifacts:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/evaluate_input_ablations.py \
  artifacts/modal/us47-improve-custom-20261125T093136Z-33a264 \
  artifacts/modal/us47-improve-custom-20261125T093135Z-33b635 \
  --output artifacts/analysis/<new-output>
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/replay_input_ablation.py \
  artifacts/analysis/<new-output>
```

Feature implementation và plans: commit `5779329`.
