# Bản final so với danh mục random Top-5

Ngày25/11/2026. So sánh checkpoint seed7/epoch10 đã chốt trong decision016 với
10.000 danh mục random cho mỗi case. Không train lại, đổi weights, scalers, loss,
feature schema hoặc chọn lại model/portfolio/phase sau khi thấy kết quả.

**Ở lịch gốc, model vượt97,90% random về lợi nhuận, nhưng lợi thế suy giảm mạnh
khi dịch lịch tái cân bằng. Chưa đủ cơ sở kết luận model có ưu thế ổn định.**

## Protocol giữ cố định trước khi chạy

Plan: `configs/experiments/us47_final_random_baseline.json`, commit `7253299`.

- Primary: một portfolio liên tục02/01/2024–31/08/2026,668 phiên, carry vốn,
  holdings và lịch tái cân bằng qua năm; thanh lý ở phiên cuối. Phase gốc offset0.
- Primary metric: total return sau phí. Secondary: annualized Sharpe và max DD.
- 10.000 trials/case, master seed20261125, PCG64 với SeedSequence theo
  `[master_seed, period_id, trial_id]`. Tăng số trials không đổi các trial cũ.
- Random lấy một hoán vị uniform của cùng20 tickers ở mỗi signal scheduled;
 5 mã đầu nhận lần lượt target weights35%;34,6667%;17,3333%;8,6667%;4,3333%.
  Không trùng mã trong một signal; được chọn lại mã ở lần rebalance sau.
- Giữ nguyên H=R20, rank decay0,5/cap35%, cash100.000, commission5bps và
  slippage5bps mỗi chiều, long-only, fractional adjusted-open, khớp signal t ở
  open t+1, net các holdings giữ lại trước khi tính phí. Random không biết giá
  tương lai, targets, tín hiệu hoặc kết quả của model.
- Calendar, universe và input eligibility giống model; đủ20 mã mỗi ngày.
  Không lọc phiên cuối năm theo availability của future labels.
- Chẩn đoán phase offsets5/10/15 phiên: giữ nguyên toàn bộ668 phiên, ở cash
  trước ngày bắt đầu tín hiệu mới. Dùng cùng sequence hoán vị của từng trial
  qua các offsets để so phase có ghép cặp. Model và random cùng offset.
- Chẩn đoán năm độc lập2023/2024/2025/2026;2026 chỉ đến31/08. Mỗi năm reset
  cash, holdings và phase; không ghép kết quả này thành primary continuous NAV.
- Benchmark phụ: chia đều20 mã/tái cân bằng20 phiên và buy-and-hold20 mã.

Tổng cộng8 cases ×10.000=80.000 đường mô phỏng. Bốn cases continuous được ghép
cặp về random choices, không phải40.000 trial độc lập để gộp làm một phép kiểm định.

## Primary: continuous Jan2024–Aug2026, phase gốc

| Metric | Model final | Random mean | Random median | Model tốt hơn bao nhiêu random? |
|---|---:|---:|---:|---:|
| Total return | **+216,50%** | +88,05% | +80,36% | **97,90%** |
| Annualized Sharpe | **1,4519** | 0,9596 | 0,9583 | **90,90%** |
| Max drawdown, thấp hơn tốt hơn | 30,07% | 28,53% | **28,03%** | **34,22%** |

Mean/median trong bảng được tính riêng cho từng metric; không phải ba metric
của cùng một danh mục random đại diện.

- 210/10.000 random có return >= model: empirical fraction2,10%; plus-one
  Monte Carlo tail `(210+1)/(10000+1)`=0,021098.
- Wilson CI95% cho fraction2,10%: [1,8368%;2,4000%]. Khoảng này chỉ thể hiện
  sai số lấy mẫu Monte Carlo, **không** thể hiện bất định của thị trường tương lai.
- 910/10.000 random có Sharpe >= model:9,10%.
- 6.578/10.000 random có drawdown <= model:65,78%. Model kiếm nhiều tiền hơn
  random điển hình nhưng không kiểm soát drawdown tốt hơn đa số random.
- P95/P97,5 của random total return: +183,64%/+209,57%. Model +216,50% nằm
  trên cả hai mốc ở phase gốc.

Benchmark20 mã trên cùng primary period:

| Danh mục | Total return | Sharpe | Max DD |
|---|---:|---:|---:|
| Model final, Top5 rank | +216,50% | 1,4519 | 30,07% |
| Chia đều20, rebalance20 | +98,62% | 1,3373 | 24,40% |
| Buy-and-hold20, chia đều lúc đầu | +92,94% | 1,1975 | 26,32% |

## Độ nhạy theo phase: không chọn lại offset tốt nhất

| Chờ thêm trước tín hiệu đầu | Model return | Random median return | Model tốt hơn random về return | Random có return >= model |
|---|---:|---:|---:|---:|
| **0 phiên, primary** | **+216,50%** | +80,36% | **97,90%** | 2,10% |
| 5 phiên | +116,41% | +77,64% | 75,88% | 24,12% |
| 10 phiên | +86,14% | +74,12% | 59,07% | 40,93% |
| 15 phiên | +70,78% | +66,68% | 53,71% | 46,29% |

Ở offset10/15, Sharpe model lần lượt0,8220/0,7769, thấp hơn random median
0,9112/0,8485. Khi thay thời điểm tái cân bằng, model không còn cho thấy ưu thế
rõ về lợi nhuận và hiệu quả sau điều chỉnh rủi ro. Các case này giữ nguyên ngày
kết thúc, có thêm cash đầu kỳ và có thể khác số lần rebalance; đó chính là độ nhạy
của policy theo calendar, không phải chỉ đổi ticker bằng cùng một bộ lệnh.

## Chẩn đoán từng năm độc lập

| Năm | Model return | Random median return | Model tốt hơn random về return | Model Sharpe | Random median Sharpe |
|---|---:|---:|---:|---:|---:|
| 2023, reused validation | +76,63% | +63,67% | 69,52% | 2,0250 | 2,1946 |
| 2024 | +52,05% | +29,23% | 85,92% | 1,7241 | 1,1942 |
| 2025 | **+16,14%** | **+23,00%** | **34,12%** | 0,5742 | 0,8489 |
| 2026, Jan–Aug | +30,54% | +13,62% | 77,99% | 1,2482 | 0,8670 |

Năm2025 model thua random median cả return và Sharpe, đồng thời drawdown33,85%
lớn hơn random median26,69%. Lợi thế ở primary continuous không đồng nghĩa với
lợi thế đều qua từng năm. Đừng cộng/nhân bảng annual reset để tái tạo continuous:
continuous carry phase/holdings và không thanh lý ở các ranh giới năm.

## Diễn giải phù hợp

Mức2,10% là fraction random vượt model **điều kiện trên đúng giá, universe, phí,
period, model và policy đã chốt**. Model/epoch/Top-K/rank weighting đã được chọn
sau nhiều thử nghiệm và đã xem giai đoạn2024–2026 trước đây. Fraction này chưa
hiệu chỉnh việc tìm kiếm đó; không gọi nó là bằng chứng alpha độc lập hay xác
suất model chỉ gặp may. Universe20 mã lịch sử cố định cũng không đại diện toàn
thị trường, chưa mô phỏng thanh khoản/market impact hoặc survivorship changes.

Kết quả NDCG@10≈0,6402 và random NDCG@10≈0,6092 thuộc đánh giá thứ hạng q
trên các ngày validation2023. Backtest này đánh giá NAV từ predicted return,
chỉ giao dịch theo lịch20 phiên và áp tỷ trọng Top5 tập trung. Hai đánh giá đo
các khía cạnh khác nhau; điểm NDCG nhỉnh hơn random không tự chứng minh hoặc
bác bỏ ưu thế tài chính. Random portfolio baseline bổ sung kiểm tra còn thiếu.

Giữ nguyên model final làm mốc nghiên cứu. Không nâng mức kết luận thành chiến
lược có hiệu quả bền vững dựa riêng vào +216,50% và phase gốc thuận lợi.

## Kiểm tra triển khai và artifacts

Để chạy10.000 trials/case hiệu quả, thêm simulator batch có phạm vi giới hạn:
chỉ rank weights, H=R, không rank buffer, giá đầy đủ và terminal liquidation.
Trường hợp ngoài phạm vi bị từ chối thay vì âm thầm thay đổi mô hình thực thi.
Giữ nguyên `run_backtest` làm engine tham chiếu.

- **451 tests pass**, gồm11 tests mới. So full NAV và mọi metric với engine cũ
  ở các phase/cost khác nhau, có cổ phiếu được giữ lại, phí0 và phí cao.
- **64 đối chiếu trên dữ liệu thực**:7 trial IDs khai báo trước và model ở mỗi
  case. Kiểm tra full NAV, chi phí, turnover, filled orders và metrics.
  Max NAV error giữa batch và engine tham chiếu: **8,73e-10** trên vốn100.000.
- Primary model tái lập đúng đường NAV và ba metric của bản final đã lưu.
- Checkpoint/config final không đổi; không tạo checkpoint model mới.
- Root README vẫn0 bytes.

Kết quả nằm tại `artifacts/backtests/us47-final-random-baseline-20261125/`:

```text
locked_plan.json                 # protocol và hashes trước kết quả
manifest.json                    # provenance, hashes, cases và audit summary
comparison.csv                   # phân phối/random tails từng metric và case
benchmarks.csv                   # model, equal20 và buy-hold20
reference_engine_audit.csv        # 64 đối chiếu
model_predictions.csv            # 918 ngày input-only2023–Aug2026
adjusted_open_prices.csv          # đúng price panel dùng để chạy
random_metric_distributions.png  # histogram primary
random_equity_comparison.png     # NAV model, median/band random và equal20
<period>_offset<offset>/
  random_metrics.csv             # đủ10.000 trial IDs và metrics
  random_paths.npz               # full NAV, random orders, dates, tickers, entries
  random_nav_bands.csv           # pointwise quantiles theo ngày, không chọn trial
  reference_trial{0,42}/         # full engine records cho các trial định sẵn
  model/                        # net/gross NAV, trades, positions, cohorts, events
  equal_universe20/
  buy_hold_universe20/
```

Có thể replay bất kỳ trial bằng price panel, orders và entry positions trong NPZ
và `run_backtest`, không cần train hoặc gọi nguồn dữ liệu ngoài. Raw data/weights
và hashes nguồn vẫn được ghi trong manifest.

Lệnh tái chạy, dùng output mới:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/backtest_random_baseline.py \
  --plan configs/experiments/us47_final_random_baseline.json \
  --output artifacts/backtests/<new-output>
```
