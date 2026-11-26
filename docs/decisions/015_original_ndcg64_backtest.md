# Backtest lại checkpoint NDCG@10 khoảng0,64 ban đầu

Ngày 25/11/2026. Người dùng hỏi checkpoint ban đầu đạt NDCG khoảng0,64 sẽ có
backtest bao nhiêu. Đã đối chiếu đúng package đã chốt ở decision009, chạy inference
và backtest lại từ dữ liệu repo, không train hoặc chọn epoch/seed mới.

## Đúng checkpoint và đúng metric

- `artifacts/selected/us47-return-only-top5-20261124/best.pt`.
- SHA256: `a24c3e147fb515aed21161056bb2f71e10009207e8678aa4abc3a804f6090706`.
- Model gốc `return_direct_full_seed7`, seed7, supervised epoch10, train2020–2022.
- Native validation2023 **q NDCG@10 =0,6402209748**. Replay CPU khoảng0,640219,
  khác biệt numerical nhỏ. Cùng replay có q NDCG5 khoảng0,59012 và return NDCG5
  khoảng0,59682.
- GRU128×2 + Transformer128×2, concat128, một return head `[64,32]`, 598.017 tham số,
  47 features, lookback20/horizon20. Huber regression gốc, không tail weighting hoặc
  soft Spearman.
- Package chỉ đổi inference cutoff10 thành5 từ lúc chốt Top-5; giữ nguyên tensor
  model. Metric chọn epoch được lưu theo training cutoff10, không gắn nhầm thành@5.

Số0,5816 trong decision014 là **mean return NDCG@5 của4 trường hợp lịch sử**,
gồm2 seeds ×2 năm2022/2023. Không cùng cutoff, nhãn relevance hoặc kỳ đánh giá với
q NDCG@10 năm2023 của checkpoint0,64. Không thể so trực tiếp hai con số như cùng
metric rồi kết luận model mới giảm từ0,64 xuống0,58.

## Hai policy cố định, cùng dự báo

1. Original Top-5 equal:5 mã, target20% mỗi mã, đúng config trong package gốc.
2. Rank Top-5: d=0,5, cap35%, cùng policy đã dùng cho các ứng viên gần đây.

Cùng H=R=20, initial100.000, phí5bps + slippage5bps mỗi chiều, signal close t và
khớp adjusted-open t+1. Thêm chia đều20 mã làm benchmark cùng calendar/costs.
Tất cả2023–2026 giữ nguyên checkpoint, scalers, schema và target transforms đã
fit trong train. Không sửa package gốc. Chưa chạy ngược checkpoint đã học2022
về2020–2022 để gọi đó là hiệu quả ngoài mẫu.

Runner `scripts/backtest_original_ndcg64.py` ghi `locked_plan.json` gồm identity,
hash và policies trước khi suy luận. Dự báo đủ918 ngày2023–08/2026 độc lập với
availability của target. Metric ranking dùng nhãn sau khi chốt rank và purge
cuối từng năm; backtest vẫn đủ những ngày cuối thiếu nhãn.

## Kết quả từng năm, chạy độc lập

Mỗi năm reset100.000 tiền mặt và thanh lý cuối năm/cuối kỳ; phase rebalance neo
lại đầu năm. Không nhân các return standalone này thành return của run liên tục.

| Năm | Top-5 chia đều | Top-5 theo rank | Chia đều20 |
|---|---:|---:|---:|
| 2023, reused validation | +84,98% | +76,63% | +69,61% |
| 2024 | +39,77% | +52,05% | +33,52% |
| 2025 | +26,80% | +16,14% | +26,82% |
| 01–08/2026 | +31,71% | +30,54% | +17,48% |

Năm2023 Top-5 equal tái lập return gốc0,8498354437, Sharpe2,4577, DD13,0734%.
Rank weighting làm2023 kém hơn nhưng cải thiện2024. Năm2025 hai policy không
hơn benchmark về return. Không kết luận rank weights thắng mọi năm.

## Chạy liên tục01/2024–31/08/2026

Một đường NAV mỗi policy, giữ vốn/vị thế và phase qua các năm, chỉ thanh lý ở
cuối31/08/2026. Không train/fine-tune hoặc chọn lại checkpoint sau mỗi năm.

| Policy | Total return | Sharpe | Max DD |
|---|---:|---:|---:|
| Original Top-5 equal | +139,76% | 1,301 | 27,22% |
| Original model, rank Top-5 | **+216,50%** | **1,452** | 30,07% |
| Chia đều20 | +98,62% | 1,337 | 24,40% |

Policy rank kết thúc NAV316.500,13 từ100.000. **216,50% là total return gần2,7
năm, không phải return một năm**. Sharpe hơn universe nhưng drawdown vẫn cao hơn.

Annual attribution của đúng run rank liên tục:

| Năm | Return đóng góp | NAV đầu kỳ | NAV cuối kỳ |
|---|---:|---:|---:|
| 2024 | +52,20% | 100.000,00 | 152.198,78 |
| 2025 | +39,73% | 152.198,78 | 212.661,76 |
| 01–08/2026 | +48,83% | 212.661,76 | 316.500,13 |

Số theo năm của run liên tục khác bảng standalone do không reset phase, holdings
và liquidation. Không chọn cách nào cao hơn sau khi chạy; giữ cả hai cách báo cáo.

## So với các model mới, cùng seed7 và policy rank

Cùng thời kỳ liên tục2024–08/2026, cùng universe, fees và lịch gốc:

| Model seed7 | q NDCG10 validation2023 | Total return sau2023 | Sharpe | Max DD |
|---|---:|---:|---:|---:|
| Huber gốc | 0,64022 | **+216,50%** | **1,452** | 30,07% |
| Huber tail2 | 0,63897 | +147,79% | 1,074 | 30,06% |
| Huber tail2 + soft0,05, chọn ret5 | 0,64320 | +167,72% | 1,193 | **28,92%** |

Lượt soft Spearman trước chỉ so với tail2. Khi thêm checkpoint gốc vào cùng
điều kiện, Huber gốc tốt hơn về return/Sharpe ở lịch này. Không gọi +195,23% của
soft seed42 trong decision014 là mức cao nhất của mọi checkpoint trong dự án;
cùng seed7, soft đạt+167,72%, vẫn thấp hơn+216,50% của Huber gốc.

q NDCG10 validation của soft seed7 còn cao hơn bản gốc một chút nhưng return giai
đoạn sau thấp hơn. NDCG của một năm không quyết định trực tiếp return nhiều năm.

Đây là đánh giá lại các period đã quan sát trong decision013/014. Không đổi weights
theo kết quả mới hoặc gọi đây là holdout hoàn toàn mới. +216,50% áp dụng đúng lịch
gốc, chưa kiểm chứng trong lượt này rằng model gốc thắng mọi phase/market regime.
Universe lịch sử cố định, fractional adjusted-open proxy và giả định không market
impact/liquidity như các backtest trước vẫn giữ nguyên.

## Artifacts và kiểm chứng

`artifacts/backtests/us47-original-ndcg64-multiyear-20261125`:

- `comparison.csv`:15 backtest chính, 4 năm ×3 policies và3 run liên tục.
- `same_seed7_rank_comparison.csv`: so sánh3 model cùng seed và rank policy.
- `predictions.csv`, `signal_coverage.csv`, ranking metrics theo ngày từng năm.
- `annual/<year>/<policy>` và `continuous_2024_2026_aug/<policy>`: NAV gross/net,
  trades, positions, cohorts, events, configs và metrics; annual attribution riêng.
- `locked_plan.json`, `manifest.json`, `audit.json`: source SHA, provenance, metric
  gốc, reproduction và reconciliation. Return2023 gốc tái lập; weights trước/sau
  inference khớp bitwise, SHA checkpoint không đổi. Không đổi core train hoặc README.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/backtest_original_ndcg64.py \
  --output artifacts/backtests/new-original-ndcg64-replay
```
