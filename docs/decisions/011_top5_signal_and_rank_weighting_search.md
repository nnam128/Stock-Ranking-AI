# Ensemble, momentum, cohort và trọng số theo rank

Ngày 25/11/2026: thử các cách tăng hiệu quả backtest sau khi loss phụ và buffer
không cải thiện return. Giữ nguyên backbone parallel GRU + Transformer, concat,
một return head, 47 features, lookback/horizon 20, phí/slippage mỗi loại 5 bps mỗi
chiều. Không train thêm, không thay trọng số model hoặc các package đã chốt.

## Các giai đoạn và nguyên tắc so sánh

- Validation 2022: checkpoint `return_direct_fold2022_seed7/seed42`, train
  2020–2021, 404 query, epoch đã chọn 17/16.
- Validation 2023: `return_control_seed7/seed42`, train 2020–2022, 655 query,
  epoch đã chọn 10/8. Các control này tái lập model của những lượt trước.
- Chỉ dùng dự báo input-only, đủ 251/250 phiên, không lấy availability của target
  tương lai làm điều kiện chọn ngày/cổ phiếu. Inference/backtest vẫn đủ cuối năm;
  metric NDCG/IC được tính riêng trên 230/229 ngày có nhãn, sau khi đã chốt rank.
- Hai checkpoint trong cùng ensemble phải khớp schema, input/target transforms
  và retained split dates. Đối chiếu hashes checkpoint, predictions và giá.
- Tất cả epoch đã được chọn bằng validation của fold tương ứng. Đây là kiểm tra
  nhiều validation period, không phải một kết quả test ngoài mẫu mới.

## Search đầu tiên, định trước khi chạy

Plan: `configs/experiments/us47_top5_signal_search.json`.

1. Ensemble: mean return vật lý sau inverse transform của hai seed, hoặc mean
   descending ranks, trọng số 50/50, không fit trọng số trên validation.
2. Momentum blend: 75% rank return model + 25% rank momentum 20/60 phiên, thử
   riêng cho từng seed. Momentum = log(adjusted_open[t]/adjusted_open[t-L]);
   chỉ đọc lịch sử đến t. Có cả đối chứng momentum thuần.
3. Cohort: H=20, mở nhóm mới mỗi R=10/5 phiên, chia vốn tối đa NAV/ceil(H/R)
   và không vay. Mỗi nhóm mua Top-5; tổng danh mục có thể hơn 5 mã, thực tế 9–15
   mã tùy fold/seed. Không gọi đây là cùng một danh mục strict Top-5.
4. Trend gate: nếu median momentum 60 phiên của universe <=0, không mở nhóm mới.
   Vị thế cũ vẫn đáo hạn bình thường. Giữ key tín hiệu rỗng cho ngày bị chặn để
   không dời lịch rebalance. Tiền mặt có lãi suất bằng 0 như các đối chứng.

`ReturnSignalConfig`/`build_return_signals` nằm ở `inference/ensemble.py`. Dữ liệu
được join bằng date/ticker, không theo thứ tự dòng. Điểm composite dùng trường
`strategy_score`, không gắn nhãn sai thành predicted return. Nếu không đủ lịch
sử momentum, báo lỗi rõ ràng; không dùng giá tương lai hoặc âm thầm bỏ cổ phiếu.
Ties được giải bằng ticker. Sửa giá/dự báo tương lai không làm đổi tín hiệu quá khứ.

Search đầu có 19 cấu hình trên hai năm, 38 lượt chính. Thử thêm các offset lịch
0/5/10/15 phiên cho mọi cấu hình, tổng 152 lượt gồm các lượt chính. Offset là kiểm
tra độ nhạy, không chọn offset tốt nhất để thay kết quả lịch gốc. Các lượt trễ bắt
đầu bằng tiền mặt; không mở vị thế giả từ trước kỳ đánh giá.

Kết quả 2023 của seed 42: ensemble mean 98,87%, blend momentum60 102,80%, cohort
R=5 79,45%, trend gate 53,13%; đều thấp hơn control 112,89%. Chúng có thể giảm lỗ
2022 nhưng không tạo ra một cải thiện đồng thời rõ ràng trên hai năm.

## Search mở rộng: phân bổ theo thứ hạng

Sau khi xem search đầu, thêm hai policy có tham số cố định. Đây là adaptive
validation search tiếp theo, không gọi là xác nhận độc lập. Plan riêng:
`configs/experiments/us47_top5_rank_weighting_search.json`; search đầu giữ nguyên.

`BacktestConfig.weighting="rank"`: trọng số chưa chặn tỷ lệ với `d^(rank-1)`.
`rank_weight_decay` là d. Áp cap, rồi phân bổ phần vốn còn lại tỷ lệ cho các mã
chưa chạm cap. Không clip rồi normalize khiến vi phạm lại cap.

- d=0,75, cap 30%: khoảng 30% / 25,60% / 19,20% / 14,40% / 10,80%.
- d=0,50, cap 35%: 35% / 34,67% / 17,33% / 8,67% / 4,33%.

Giữ đúng 5 mã, H=R=20, cùng rank return của model. Cap áp vào trọng số mục tiêu
lúc tái cân bằng, không phải giới hạn liên tục khi giá trôi. Không cần risk history
hoặc volatility head để tính các trọng số này. Nếu sau này dùng chung với buffer,
thứ tự trọng số vẫn theo rank tín hiệu, không ưu tiên một mã chỉ vì nó được giữ lại.

Search mở rộng gồm hai control seed, bốn biến thể và universe, trên hai năm và
bốn offset: 14 lượt chính/56 lượt gồm phase. Bỏ các control trùng giữa hai search
thì có **46 tổ hợp strategy/year chính và 184 tổ hợp strategy/year/phase**.

## Kết quả sau phí của seed 42, lịch gốc

| Policy | Return 2023 | Sharpe 2023 | Max drawdown 2023 | Return 2022 |
|---|---:|---:|---:|---:|
| Chia đều Top-5 | 112,89% | 3,15 | 9,67% | -38,68% |
| Rank d=0,75, cap 30% | 121,69% | 3,04 | 12,41% | -40,65% |
| Rank d=0,50, cap 35% | 133,45% | 3,00 | 14,34% | -41,88% |

Policy cap 35% tăng return 2023 thêm 20,56 điểm phần trăm, đồng thời tăng annual
volatility từ 25,31% lên 30,15%, giảm Sharpe và tăng drawdown. Gần 69,67% vốn
nằm ở hai cổ phiếu đứng đầu; kết quả không phải dự báo neural chính xác hơn.
NDCG/IC của model giữ nguyên vì dự báo/rank không đổi, chỉ đổi phân bổ vốn.

Seed 7 không hưởng lợi: return 2023 từ 84,98% xuống 83,75%/76,63%; năm 2022
cũng lỗ nhiều hơn. Do đó không kết luận rank weighting cải thiện ổn định giữa seed
hoặc market regime. Chưa thay package đã chốt hoặc tự động thay ứng viên seed 42
chia đều bằng policy mới chỉ vì return 2023 cao hơn.

Ở bốn offset 2023, policy cap 35% hơn control ở 3/4 offset. Return trung bình
của bốn lượt độc lập khoảng 88,35%, so với 79,95% của control. Đây không phải return
của một ensemble danh mục hoặc khoảng tin cậy thống kê. Năm 2022 trung bình phase
của policy mới kém hơn control. Mức 133,45% là lịch gốc, không chọn max phase.

Nếu liên kết NAV hai fold bằng cách tái đầu tư cuối mỗi năm, control có tổng
return khoảng 30,55%, policy cap 35% khoảng 35,67%. Không gọi các số này là CAGR
hoặc test ngoài mẫu; checkpoint đã được chọn epoch trên validation từng năm.

## Artifacts, chạy lại và kiểm chứng

Hai thư mục kết quả:

- `artifacts/analysis/us47-top5-signal-search-20261125/`: đầy đủ search đầu.
- `artifacts/analysis/us47-top5-rank-weighting-search-20261125/`: search mở rộng,
  `all_method_comparison.csv`, `all_phase_checks.csv`, `all_two_fold_returns.csv`,
  `method_comparison.png/pdf`, `report.json` và `replay_audit.json`.

Mỗi lượt chính giữ NAV gross/net, lệnh, vị thế, cohort, scores, cấu hình và metric
NDCG/IC riêng. Phase giữ NAV và metrics. Không xóa các lượt kém hơn.

`candidate_strategy.zip` trong thư mục search mở rộng chứa model seed 42 gốc,
artifacts preprocessing, JSON quy tắc cap 35% và kết quả hai năm. Đây là **gói
chiến lược**, không phải một checkpoint neural mới. `strategy.json` có kind
`return_portfolio_strategy`; không đưa nó trực tiếp vào `load_checkpoint`.
Không thêm checkpoint format version hoặc serializer trọng số khác.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/search_top5_strategies.py \
  --output artifacts/analysis/new-signal-search
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/search_top5_strategies.py \
  --config configs/experiments/us47_top5_rank_weighting_search.json \
  --output artifacts/analysis/new-rank-search
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/search_top5_strategies.py \
  --replay artifacts/analysis/us47-top5-rank-weighting-search-20261125/candidate_strategy/strategy.json \
  --output artifacts/backtests/new-strategy-replay
```

Replay kiểm tra hash, nạp checkpoint từ gói và chạy inference input-only từ dữ
liệu repo, không tái sử dụng scores cache. Gói đã được giải nén sang thư mục tạm
và chạy lại toàn bộ validation 2023, NAV khớp với sai số tối đa khoảng 2,91e-11.
Toàn bộ tensor model giữ nguyên; vẫn hai encoder và một return head.

Tests kiểm tra alignment/ties, momentum chỉ dùng quá khứ, gate không dời lịch,
rank weights long-only/capped và đúng thứ hạng khi có buffer. Cache policy cũ được
chuẩn hóa các config option mặc định mới để vẫn tái sử dụng an toàn khi tham số
không hoạt động chưa tồn tại trong JSON cũ.

Test 2024–2025 và reserve chưa dùng. Universe cố định, giá adjusted-open proxy,
không có mô hình market impact/liquidity như đã nêu ở decision 007. README giữ trống.
