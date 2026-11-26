# Backtest nhiều năm với cấu hình Huber Top-5 đã khóa

Ngày 25/11/2026. Theo yêu cầu giữ cấu hình +154,30% và kiểm tra các năm khác,
đã khóa plan và commit `f66842f` **trước khi xem kết quả test/reserve**. Không train,
fine-tune, chọn seed/epoch mới, thay scaler, policy hoặc chỉnh tham số sau khi xem
kết quả. Các package và báo cáo validation trước đây giữ nguyên.

**Cập nhật trạng thái dữ liệu:** test2024–2025 và reserve01–08/2026 đã được đánh
giá trong lượt này theo yêu cầu của người dùng. Chúng không còn là tập chưa được
quan sát cho những adaptive search tiếp theo. Các dòng `test_evaluated=false` trong
artifact/decision cũ mô tả trạng thái lúc tạo các run đó, không phải trạng thái
toàn dự án hiện tại. Xem `data_usage.json` của lượt backtest mới.

## Cấu hình cố định và phạm vi

- Checkpoint: candidate của decision012, `tail2_2023_seed42/best_finetuned.pt`,
  epoch2, train2020–2022, chọn trên validation2023. SHA256:
  `80f6362daad211b036a87e7f15c83ff88a50e6f59d88d5e1c0031bddbf3f95cd`.
- Parallel GRU + Transformer, concat fusion, một return head; 598.017 tham số.
  47 features; lookback20/horizon20; Huber delta1, true-return Top-5 weight2.
- Danh mục Top-5, H=R=20, trọng số theo rank d=0,5, cap35%; initial100.000,
  commission5bps + slippage5bps mỗi chiều. Các mã đứng đầu nhận khoảng35%,
  34,67%,17,33%,8,67%,4,33% lúc tái cân bằng. Không thêm filter/risk model.
- Giữ nguyên checkpoint và input/target transforms cho tất cả2023–2026.
  Loader tái dựng đúng retained train dates rồi so với artifacts đã lưu; không
  fit preprocessing trên test/reserve. Mọi tensor model và SHA checkpoint giữ nguyên.
- Dữ liệu local có2020–31/08/2026; không tải thêm giá. 2026 chỉ là8 tháng,
  không phải kết quả cả năm. Năm2020–2021 nằm trong train nên không dùng các
  backtest đó để khẳng định hiệu quả ngoài mẫu.
- 2022 báo riêng bằng **checkpoint lịch sử khác**, cùng phương pháp tail2 seed42,
  train2020–2021, epoch1 đã chọn trên validation2022; hash
  `7eac792af379176eaece52994a10e8a711004da8f5349ed2dc77222e76ac5b76`.
  Không chạy ngược checkpoint đã học2022 về năm2022. Đây vẫn là reused validation,
  không phải fold holdout mới được chọn hoàn toàn trước2022.
- Benchmark: chia đều20 mã tái cân bằng mỗi20 phiên; thêm mua và giữ20 mã.
  Cùng calendar, vốn đầu và phí. Fixed historical universe, fractional adjusted-open
  proxy như decision007; chưa có market impact/liquidity model.

Plan: `configs/experiments/us47_tail2_frozen_multiyear.json`.
Runner: `scripts/backtest_frozen_multiyear.py`.

## Kết quả chạy độc lập từng năm

Mỗi năm bắt đầu100.000 tiền mặt, lịch rebalance neo từ signal đầu năm và thanh lý
ở phiên cuối kỳ. Đây là cách so sánh từng năm với bảng +154,30% ban đầu.
Không nhân các return này để gọi là một danh mục chạy xuyên năm.

| Năm | Model return | Sharpe | Max DD | Chia đều20 return | Chia đều20 Sharpe | Chia đều20 Max DD |
|---|---:|---:|---:|---:|---:|---:|
| 2022, checkpoint lịch sử riêng | -47,69% | -1,36 | 47,95% | -34,95% | -1,17 | 39,26% |
| 2023, reused validation | +154,30% | 2,96 | 10,74% | +69,61% | 2,76 | 8,37% |
| 2024, test | +12,40% | 0,51 | 27,27% | +33,52% | 1,67 | 16,45% |
| 2025, test | +46,05% | 1,08 | 40,23% | +26,82% | 1,08 | 24,61% |
| 01–08/2026, reserve | +20,94% | 0,93 | 20,73% | +17,48% | 1,44 | 10,49% |

Model có lãi ở2024–2026, nhưng2023 là giai đoạn nổi bật. Năm2024 thua benchmark
cả return, Sharpe và drawdown; năm2025/2026 hơn về return nhưng chịu drawdown cao
hơn. Không kết luận cấu hình này có chất lượng rủi ro tương đương mức Sharpe2,96
của validation2023. Các số đều sau phí, không lấy năm/phase/seed cao nhất thay cho
toàn bộ kết quả đã khóa.

Ranking diagnostics dùng nhãn sau khi đã chốt dự báo input-only; purge cuối từng
năm theo `label_end_date <= last_session_of_year`. Không loại21 ngày cuối ra khỏi
inference/backtest vì thiếu nhãn.

| Năm | q NDCG5 | q NDCG10 | Full q Spearman IC | q IC@10 | Full return IC | Ngày có nhãn |
|---|---:|---:|---:|---:|---:|---:|
| 2022, reference | 0,5111 | 0,5808 | -0,1023 | -0,0387 | -0,1015 | 230 |
| 2023 | 0,5731 | 0,6502 | 0,1128 | -0,0287 | 0,1663 | 229 |
| 2024 | 0,5403 | 0,6073 | 0,0283 | 0,0030 | 0,0498 | 231 |
| 2025 | 0,5772 | 0,6370 | 0,0665 | 0,0399 | 0,1024 | 229 |
| 2026 đến08 | 0,5647 | 0,6207 | 0,0180 | 0,0427 | 0,0055 | 145 |

## Danh mục liên tục ngoài giai đoạn chọn model

Chạy thêm hai khoảng đã định trước. Mỗi khoảng gọi engine **một lần**; giữ nguyên
vốn, vị thế và phase rebalance qua năm/split, chỉ thanh lý ở cuối toàn khoảng.
Không train/chọn lại weights khi chuyển sang2025 hoặc reserve2026.

| Khoảng / chiến lược | Total return | CAGR | Sharpe | Max DD |
|---|---:|---:|---:|---:|
| 2024–2025 / model | +77,54% | 33,47% | 0,95 | 33,20% |
| 2024–2025 / chia đều20 | +68,58% | 30,04% | 1,31 | 24,40% |
| 2024–2025 / mua giữ20 | +70,32% | 30,72% | 1,26 | 26,32% |
| 2024–08/2026 / model | **+122,51%** | 35,28% | 0,98 | 33,20% |
| 2024–08/2026 / chia đều20 | +98,62% | 29,60% | 1,34 | 24,40% |
| 2024–08/2026 / mua giữ20 | +92,94% | 28,18% | 1,20 | 26,32% |

CAGR dùng convention252 sessions/năm như engine hiện có. Total return mới là
mức tăng vốn toàn khoảng. Model tăng return hơn chia đều20 khoảng23,89 điểm %
trong khoảng dài, đồng thời annual volatility38,63% so với21,05%, Sharpe thấp hơn
và drawdown cao hơn. Chưa có kiểm định ý nghĩa thống kê cho chênh lệch này.

Phân bổ theo năm của **cùng đường NAV liên tục2024–08/2026**:

| Năm | NAV đầu kỳ | NAV cuối kỳ | Model return | Chia đều20 return |
|---|---:|---:|---:|---:|
| 2024 | 100.000,00 | 112.507,82 | +12,51% | +33,65% |
| 2025 | 112.507,82 | 177.497,02 | +57,76% | +26,25% |
| 01–08/2026 | 177.497,02 | 222.506,30 | +25,36% | +17,71% |

Các số khác backtest độc lập vì không thanh lý/reset cuối năm và phase20 phiên
tiếp tục xuyên năm. Lượt kết thúc2025 còn khác nhẹ đoạn2025 trong lượt dài vì phí
thanh lý ở31/12/2025 chỉ có ở lượt kết thúc tại đó. Không chọn cách tính nào cao
hơn sau khi chạy; hai cách đều được khóa và báo riêng từ đầu.

`annual_metrics` trong `backtesting/metrics.py` lấy NAV cuối năm trước làm base,
đưa cả return phiên đầu năm vào Sharpe/drawdown, không đếm phí năm trước lần nữa.
Các annual contributions nhân lại khớp đúng total return của engine; commission,
slippage và số lệnh cộng lại khớp run liên tục. Có2 cohorts đi qua cuối năm trong
lượt2024–08/2026, không bị thanh lý cưỡng bức khi đổi năm.

## Lưu trữ và kiểm chứng

Kết quả: `artifacts/backtests/us47-tail2-frozen-multiyear-20261125`.

- `annual_comparison.csv`:15 trường hợp, 5 năm ×3 chiến lược, gồm2022 reference.
- `continuous_comparison.csv`:6 trường hợp, 2 khoảng ×3 chiến lược.
- `continuous_annual_attribution.csv`: số liệu theo năm của từng run liên tục.
- `annual_standalone/<year>` và `continuous/<period>`: NAV gross/net, trades,
  positions, cohorts, events, configs và metrics. Forecasts input-only đầy đủ918
  ngày2023–2026, cộng251 ngày của checkpoint2022 riêng, không lọc theo target masks.
- `locked_plan.json`, `manifest.json`, `data_usage.json`, `audit.json` ghi hashes,
  preprocessing/provenance, mốc train/evaluate và trạng thái sử dụng test/reserve.
- `frozen_setup.zip` chứa checkpoint bản sao không đổi, artifacts preprocessing,
  experiment/summary, strategy và plan đã khóa. `evaluation_data_usage.json`
  ghi rõ test/reserve đã được xem trong lượt này.
- `holdout_equity_and_drawdown.png`: NAV và drawdown liên tục2024–08/2026.

2023+154,30% và2022-47,69% tái lập khớp return ban đầu. Mọi tensor checkpoint chính
khớp bitwise trước/sau evaluation. ZIP mới đã giải nén sang thư mục tạm, chạy lại
inference từ dữ liệu repo cho cả test2024–2025 và reserve2026, không dùng forecasts
cache. NAV của hai replay sai số tối đa khoảng2,91e-11; xem `zip_replay_audit.json`.

426 tests pass, gồm tests mới cho first-session loss, drawdown từ NAV đầu năm,
phí không tính trùng, giữ cohort xuyên năm và reconciliation với toàn đường NAV.
README vẫn0 bytes; không push hoặc đưa thay đổi có sẵn của người dùng vào commit.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/backtest_frozen_multiyear.py \
  --plan configs/experiments/us47_tail2_frozen_multiyear.json \
  --output artifacts/backtests/new-frozen-tail2-multiyear
```
