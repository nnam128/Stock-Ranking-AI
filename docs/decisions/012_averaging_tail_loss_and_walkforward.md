# EMA/SWA, Huber ưu tiên Top-5, chọn checkpoint và walk-forward

Ngày 25/11/2026. Đã chạy xong **20 lượt train trên Modal T4**, tải về **88 file
checkpoint .pt**, đánh giá **72 backtest chính** và **288 lượt gồm kiểm tra lịch**.
Không sửa feature/data pipeline hoặc README; không dùng test 2024–2025/reserve.

## Thiết kế trước khi chạy

Giữ backbone parallel GRU128×2 + Transformer128×2, concat projection128, một
return head `[64,32]`, 598.017 tham số, 47 features, L20/H20. Mỗi seed 7/42 dùng
đúng cùng checkpoint pretrained trong train của fold tương ứng, copy cả fusion
và return head ban đầu. Không tải một backbone pretrained từ dữ liệu bên ngoài.

- Fold 2023: train 2020–2022, 655 queries; validation 229 ngày có nhãn và 250 ngày
  input-only để backtest đủ cuối năm.
- Fold 2022: train 2020–2021, 404 queries; validation 230 ngày có nhãn và 251 ngày
  input-only. Không dùng model đã thấy 2022/2023 để chạy ngược về 2022.
- Giá/execution/cost giữ nguyên decision 007/011: signal close t, khớp adjusted-open
  t+1, H=R=20, fractional shares, commission 5 bps + slippage 5 bps mỗi chiều,
  net lệnh giữ lại, initial cash 100.000. Không có market impact/liquidity model.
- Mỗi checkpoint chạy riêng equal Top-5 và rank Top-5 d=0,5 cap35%. Đây là policy
  đã thử từ trước, không tìm thêm tham số phân bổ trong lượt này.

Ba plan đã commit trước khi khởi chạy:

- `configs/experiments/us47_weight_averaging_2023.json`: 8 jobs.
- `configs/experiments/us47_weight_averaging_2022.json`: 8 jobs.
- `configs/experiments/us47_walkforward_updates.json`: 4 jobs.

16 jobs thông thường = 2 năm × 2 seed × (control, EMA, SWA, tail2). LR fusion/head
3e-4, encoder3e-5; tối đa20 epochs, patience5, chọn theo q NDCG@10 như control.
Chỉ so checkpoint đã qua supervised training, không chọn epoch0 có head ngẫu nhiên.

1. **EMA**: decay0,99, bắt đầu epoch5, cập nhật sau từng optimizer step. Khi sang
   giai đoạn averaging, reset patience để đủ cơ hội đo trọng số trung bình.
2. **SWA**: trung bình cộng các trạng thái sau optimizer step từ epoch5, giữ LR
   gốc để tách tác động averaging; không thêm SWALR/cyclical LR. EMA/SWA dùng
   `best_averaged.pt`, không vô tình báo checkpoint raw trước epoch5. Checkpoint
   vẫn dùng serializer và format version hiện có. Adam moments bị xóa nếu restore
   trọng số trung bình vì không có optimizer state tương ứng để resume chính xác.
3. **tail2**: trong mỗi ngày train, Huber của 5 true future returns cao nhất có
   trọng số2, các mã khác1; normalize theo tổng trọng số rồi mean theo ngày. Có
   mask trước phép toán, bao gồm tất cả ties ở ngưỡng Top-5, không truyền gradient
   qua lựa chọn nhãn. `return_tail_weight=1` chạy chính xác code path Huber cũ.
4. **Checkpoint selection**: chỉ trên quỹ đạo train của control, lưu riêng best
   q NDCG10, return NDCG5, portfolio return và portfolio Sharpe. Return relevance
   là dense rank0..19 của true return; không nhầm với q risk-adjusted relevance.
   Portfolio selection dùng đúng rank Top-5, cùng phí, đủ lịch input-only. Test có
   dropout xác nhận bật selection audit không đổi bất kỳ loss/validation nào trên
   quỹ đạo train; 4 control thực tế khớp từng tensor với checkpoint cũ.

## Kết quả chính: seed42, rank Top-5

Tất cả là total return sau phí của lịch gốc, không lấy offset tốt nhất.

| Phương pháp | Epoch | Return 2023 | Sharpe 2023 | Max DD 2023 | Return 2022 |
|---|---:|---:|---:|---:|---:|
| Control | 8 / 16 | +133,45% | 2,998 | 14,34% | -41,88% |
| EMA | 14 / 20 | +97,36% | 2,524 | 15,79% | -50,47% |
| SWA | 13 / 20 | +106,96% | 2,733 | 14,85% | -49,00% |
| Huber tail2 | 2 / 1 | **+154,30%** | 2,962 | **10,74%** | -47,69% |

Epoch cột đầu lần lượt là checkpoint chọn cho 2023/2022, không dùng chung weights.
tail2 seed42 tăng return thêm20,85 điểm %, giảm drawdown3,60 điểm %, nhưng Sharpe
giảm nhẹ và annual volatility tăng30,15% →33,85%. Equal Top-5 của cùng model mới
đạt+115,35%, Sharpe2,724, DD12,72%, so với control+112,89%, 3,151, DD9,67%.
Phần lợi nhuận tăng mạnh xuất hiện khi dùng policy rank weights đã có.

Seed7 cũng tăng return2023 với tail2: +76,63% → +120,53%; Sharpe2,025 →2,348,
nhưng DD14,50% →20,29%. Năm2022 của seed7 xấu đi: -39,01% → -47,51%.
EMA/SWA giúp seed7 năm2023 nhưng làm seed42 kém hơn; cả hai đều kém control năm2022.

Mean của hai lượt seed riêng biệt với rank weights:

| Phương pháp | Mean return 2023 | Mean return 2022 |
|---|---:|---:|
| Control q NDCG10 | +105,04% | -40,45% |
| EMA | +96,81% | -47,78% |
| SWA | +94,08% | -47,27% |
| Huber tail2 | +137,41% | -47,60% |

Các mean này không phải return của danh mục ensemble. Universe20 chia đều cùng
engine đạt+69,61% năm2023 và-34,95% năm2022. tail2 vẫn thua universe trong năm2022.

### Ranking metrics không cải thiện đồng đều

Seed42, control →tail2, metric chỉ dùng229 ngày có nhãn, sau khi chốt rank:

- q NDCG10: 0,63618 →0,65016.
- q NDCG5: 0,59282 →0,57312, giảm.
- Full-universe Spearman IC với q: 0,01321 →0,11278.
- Spearman IC@10 với q: 0,11388 →-0,02872, giảm.
- Full Spearman IC với true return: 0,01883 →0,16629.

Không diễn giải return+154,30% là chứng cứ Top-5/Top-10 risk-adjusted ranking đã
tốt đồng đều; các metric này đo những thuộc tính khác nhau.

### Đổi tiêu chí chọn checkpoint

Trên seed42 năm2023, cả ba tiêu chí mới đều chọn epoch8 giống q NDCG10, không tăng
return. Seed7: return NDCG5 chọn epoch9, đạt+87,75%; chọn portfolio return/Sharpe
chọn epoch13, đạt+105,35%, so với q chọn epoch10 đạt+76,63%.

Năm2022, chọn portfolio return giúp seed42 -41,88% →-37,35% và seed7 -39,01%
→-35,33%. Chọn Sharpe seed42 chọn epoch20, return-37,84%. Return NDCG5 chọn cùng
epoch với q NDCG10 ở cả hai seed2022. Mọi lượt vẫn được lưu, không chỉ tiêu chí thắng.

Mean hai seed của portfolio-return selection tốt hơn q selection ở cả2022/2023,
nhưng đây là chọn trực tiếp theo kết quả portfolio trên validation đang báo cáo,
có selection bias. Chưa chứng minh quy tắc này tổng quát tốt hơn trên holdout mới.

## Walk-forward theo quý: đối chứng riêng, không chọn epoch bằng năm đánh giá

Khởi tạo từ cùng train-only SSL checkpoint, train cố định10 supervised epochs;
đối chứng frozen giữ nguyên model này suốt năm. Vào đầu Q2/Q3/Q4, model adapted
train5 epochs trên252 queries gần nhất có đủ20 nhãn return đã đáo hạn; LR×0,1,
reset Adam ở mỗi cập nhật, scaler/target transforms giữ fit ở train ban đầu.

Cutoff là phiên cuối trước quý. Kiểm tra `max_training_label_end <= cutoff <
first_deployment_signal`; không dùng nhãn chưa đáo hạn cuối quý. Quarter checkpoint
có data config chỉ cho interval triển khai của quý đó, tránh backtest nhầm Q2
weights trên Q1. Artifacts ghi timeline/training_asof, window và snapshot từng quý.

Ghép forecasts của4 quarter checkpoints rồi **backtest cả năm một lần**; không
reset NAV hoặc thanh lý vị thế cưỡng bức ở ranh giới quý. Q1 frozen/adapted khớp nhau.

| Năm / seed | Frozen return | Adapted return | Chênh lệch |
|---|---:|---:|---:|
| 2023 / 42 | +87,48% | +85,83% | -1,65 điểm % |
| 2023 / 7 | +76,63% | +77,14% | +0,51 điểm % |
| 2022 / 42 | -51,58% | -37,54% | +14,04 điểm % |
| 2022 / 7 | -49,99% | -40,26% | +9,73 điểm % |

Walk-forward giúp2022 so với **đối chứng frozen10 epochs**, không giúp rõ2023.
Không so directly +85,83% với q-selected +133,45% rồi kết luận tác động adaptation,
vì hai cách chọn initial epoch khác nhau. Chọn kiến trúc/window trước đây vẫn đã
tham khảo validation: không gọi toàn bộ quy trình là một outer holdout mới.

## Độ nhạy lịch, audit và cách chốt

Chạy offsets0/5/10/15 trên mọi72 trường hợp (288 lượt). Giữ tiền mặt đến lúc bắt
đầu offset; không tạo vị thế giả trước kỳ đánh giá. Không chọn max offset làm số chính.

- tail2 hơn control2023 ở4/4 offsets cho cả hai seed.
- Seed42 mean return qua4 lịch: control88,35% →tail2 115,37%; seed7:76,46% →110,53%.
- Năm2022: tail2 chỉ hơn control0/4 offsets ở seed42 và1/4 ở seed7. Kết quả vẫn
  phụ thuộc giai đoạn thị trường.
- Liên kết NAV hai fold bằng tái đầu tư cuối năm, seed42 control+35,67%, tail2
  +33,03%. Đây không phải CAGR hoặc test độc lập; tail2 không thắng xuyên hai fold.

Đã tải về, kiểm kê hash/size và load thành công88 checkpoint; mọi tensor hữu hạn,
đúng kiến trúc598.017 tham số. Selected-checkpoint CPU/GPU
q NDCG10 sai khác tối đa0,000303. Các forecast walk-forward CPU/GPU có sai khác
score tối đa khoảng3,6e-5 và2–8 vị trí rank/stream do kernel/batching; **NAV của cả
16 policy/stream replay khớp**, sai số0, vì không đổi lệnh thực thi ở các lần rebalance.
Không che những khác biệt numerical này bằng khẳng định mọi prediction bitwise bằng nhau.

Candidate ZIP đã giải nén vào thư mục tạm, load model/preprocessing từ ZIP, chạy
inference và backtest lại từ dữ liệu repo, không dùng predictions cache. NAV sai
khác tối đa2,91e-11. Root README vẫn0 bytes. 424 tests pass, gồm average thực trên
optimizer steps, gradients/mask/ties của weighted Huber, giữ quỹ đạo dropout khi
audit selection, matured-label guard và quarter deployment.

Giữ ứng viên tail2 seed42 như một **candidate validation2023 có return cao hơn**,
không tự thay bản đã chốt85%/113%/133% hoặc tuyên bố tổng quát tốt hơn. Muốn lựa
chọn cuối cùng cần khóa protocol rồi đánh giá holdout còn nguyên, không search
thêm trên test. Các lượt hiện tại chưa đụng test/reserve.

## Artifacts và chạy lại

- Normal2023: `artifacts/modal/us47-improve-custom-20261125T013328Z-639867`.
- Normal2022: `artifacts/modal/us47-improve-custom-20261125T013326Z-5b3ea9`.
- Walk-forward: `artifacts/modal/us47-improve-custom-20261125T013329Z-5bc172`.
- Tổng hợp: `artifacts/analysis/us47-training-adaptations-20261125`.
- ZIP: `candidate_strategy.zip`; model bên trong `models/model/best.pt`.
- CSV: `comparison.csv`, `seed_means.csv`, `phase_checks.csv`,
  `phase_summary.csv`, `linked_two_fold_returns.csv`, `universe_benchmarks.csv`.
- Audit: `checkpoint_inventory.json`, `checkpoint_replay_audit.csv`,
  `checkpoint_load_audit.json`, `walkforward_replay_audit.csv`, `control_reproduction_audit.json`,
  `candidate_zip_replay_audit.json`.

Mỗi lượt có input-only predictions, ranking metrics theo ngày, NAV, trades,
positions, cohorts, events, config/metrics. Quarterly checkpoints được tải đủ,
không chỉ giữ checkpoint quý cuối. Metadata/run plan ghi source revision và
hashes; incomplete outputs do đánh giá sớm trước download/replay tolerance được
giữ riêng, không dùng trong bảng tổng hợp cuối.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m modal run scripts/train_modal.py \
  --job-plan configs/experiments/us47_weight_averaging_2023.json --search-top-k 10 --epochs 20
# Tương tự cho plan2022 và walkforward.
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/evaluate_training_adaptations.py \
  artifacts/modal/us47-improve-custom-20261125T013328Z-639867 \
  artifacts/modal/us47-improve-custom-20261125T013326Z-5b3ea9 \
  artifacts/modal/us47-improve-custom-20261125T013329Z-5bc172 \
  --output artifacts/analysis/new-training-adaptations
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/report_training_adaptations.py \
  artifacts/analysis/new-training-adaptations
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/search_top5_strategies.py \
  --replay artifacts/analysis/new-training-adaptations/candidate_strategy/strategy.json \
  --output artifacts/backtests/new-training-candidate-replay
```
