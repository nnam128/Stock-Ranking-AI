# Bản final: NDCG@10≈0,6402 và danh mục Top-5 theo rank

Ngày25/11/2026, người dùng chốt rõ bản có total return+216,50%, Sharpe1,45 và
max drawdown30,07% làm bản final. Đây là checkpoint Huber gốc seed7/epoch10 của
decision009/015, kết hợp policy rank Top-5. Các ứng viên Huber tail2, soft Spearman,
EMA/SWA, output fusion và walk-forward vẫn giữ trong lịch sử nghiên cứu.

## Điểm tham chiếu chính thức

- Config final trong repo: `configs/final/us47_ndcg64_top5_rank.json`, status`final`.
- Portfolio config: `configs/backtest/us_top5_h20_rank_final.json`.
- Bundle: `artifacts/selected/us47-final-ndcg64-top5-rank-20261125/`.
- ZIP: `artifacts/selected/us47-final-ndcg64-top5-rank-20261125.zip`.
- Weights: `models/model/best.pt` bên trong bundle; nạp bằng `load_checkpoint`.
- Rule và references portable: `strategy.json`; checkpoint path tương đối trong bundle.

Checkpoint được copy byte-for-byte từ
`artifacts/selected/us47-return-only-top5-20261124/best.pt`, SHA256:
`a24c3e147fb515aed21161056bb2f71e10009207e8678aa4abc3a804f6090706`.
Không train lại, đổi dtype, sửa tensor hoặc tạo checkpoint format mới khi đóng gói.

## Dữ liệu và contract

- Universe cố định20 cổ phiếu Mỹ: AAPL, ADBE, AMD, AMGN, AMZN, AVGO, COST, CSCO,
  GOOG, GOOGL, INTC, ISRG, META, MSFT, NFLX, NVDA, PEP, QCOM, SBUX, TSLA.
- Calendar XNYS, batch32 ngày; mỗi query chứa đủ20 cổ phiếu cùng signal date.
- Lookback của tensor model20 phiên. Các features vẫn có rolling windows riêng
  theo pipeline đã chuẩn bị; không đổi toàn bộ feature history thành20 phiên.
- 47 feature IDs:10 temporal `T01..T10`,37 snapshot/cross-sectional. Danh sách/order
  chính xác ở config final và `models/model/data/feature_schema.json`; bỏU60 như
  các lượt train US47 trước.
- Temporal shape `[B,20,20,10]`; snapshot `[B,20,37]`; input validity `[B,20]`.
- Target: horizon20 phiên, log return từ adjusted-open t+1 đến t+21. Target được
  standardize bằng mean/scale của train; model output là một scalar cho mỗi ticker.
- Input z-score fit trên retained train histories, không fit trên validation/test.
  Fit dates đã lưu:31/03/2020–30/11/2022; return mean0,00726646175, scale0,10499522524.
- Input masks độc lập target masks. Inference/backtest không lọc cổ phiếu/ngày theo
  availability của nhãn tương lai. Đủ20 input-valid stocks/query trong cấu hình này.

Nguồn repo: `data/processed/features/US_features.parquet` và
`data/interim/US_cleaned.parquet`. File config đường dẫn có tên lịch sử
`configs/data/us_47_h5.json`; **giá trị model final là L20/H20**, theo snapshot
dataset config trong checkpoint/bundle. Dữ liệu giá/feature không nhúng trong ZIP.

## Kiến trúc đã chốt

```text
Temporal [B,N,20,10] -> GRU hidden128 x2 -> last hidden [B,N,128] ---+
                                                                 +-> LayerNorm từng nhánh
Snapshot [B,N,37] -> Linear37->128 -> Transformer x2 [B,N,128] -----+   -> concat256
                                                                     -> Linear256->128
                                                                     -> GELU + dropout
                                                                     -> MLP128->64->32->1
                                                                     -> standardized return
```

| Thành phần | Thiết lập |
|---|---|
| GRU | 2 layers, hidden128; đọc lịch sử từng ticker, dùng hidden cuối |
| Transformer | 2 blocks, d_model128,8 attention heads, feedforward512 |
| Attention context | Giữa20 ticker ở cùng ngày; không có ticker positional encoding |
| Transformer activation/norm | GELU, post-residual LayerNorm |
| Fusion | LayerNorm riêng mỗi branch, concat256, projection128, GELU |
| Head | Một return head; hidden widths `[64,32]`, scalar output tuyến tính |
| Dropout | 0,1 |
| Số tham số | 598.017 |
| Branch/ranking modes | `parallel` / `return` |

Hai encoder cùng tham gia dự báo return qua concat. Head được áp dụng chung trên
các ticker; không có model riêng cho từng mã, volatility head hoặc LTR head trong
weights final. Không dùng hai model độc lập rồi fusion output hoặc ensemble.

## Pretrain và fine-tune

Pretrain hai encoder trong tập train bằng `masked_current_feature_reconstruction`:

- Seed7, mask30% features ở ngày hiện tại; các decoder reconstruction chỉ dùng tạm
  khi pretrain. Không dùng future return target cho objective này.
- Max20 epochs, patience5, learning rate1e-3, weight decay1e-4, clip norm1.
- Internal validation20% theo thời gian:524 train queries và131 internal validation
  queries từ655 queries của outer train; best pretraining epoch18.
- Fusion/task head không được tối ưu ở bước reconstruction. Fine-tune sau đó học
  cả encoder, fusion và return head; không dùng checkpoint pretrained bên ngoài.

Supervised fine-tune:

| Mục | Thiết lập final |
|---|---|
| Seed | 7 |
| Train | 2020–2022;655 queries sau eligibility/purge |
| Validation chọn checkpoint | 2023;229 ngày có đủ horizon labels |
| Loss | Huber trên standardized return, delta1, mean theo query |
| Task weights | Return1; volatility0; LTR0 |
| Các loss/averaging phụ | Tail weight1, return-ranking0, soft-Spearman0; averaging none |
| Optimizer | AdamW |
| Learning rate | Encoder3e-5; fusion/head3e-4 |
| Weight decay / clip norm | 1e-4 /1 |
| Batch size | 32 queries/ngày hoàn chỉnh |
| Max epochs / patience / min_delta | 20 /5 /0 |
| Thực tế | Train15 epochs; restore checkpoint supervised epoch10 |
| Chọn epoch | q NDCG@10, native value0,6402209748 |
| Encoder update | Cả hai encoder unfrozen, warmup0 |

q là `(realized horizon log return - risk_free_return) / max(realized volatility,
train-only volatility floor)`. Relevance là ascending dense rank(q)-1, linear gain.
Risk-free horizon return0; volatility floor train0,03989041756. q/volatility được
dùng để tạo nhãn validation, không phải predicted volatility head.

Native training/validation cutoff10 được giữ trong dataset/history. Runtime
inference và portfolio cutoff5 có mục đích khác, không đổi metric chọn epoch thành@5.

## Inference và danh mục final

1. Dùng đúng feature schema và scalers đã lưu, model eval mode.
2. Inverse-transform predicted standardized return về horizon log return vật lý.
3. Sort return giảm dần; ties xử lý deterministic theo ticker. Không chia score
   cho volatility dự báo và không pha score từ ranking head khác.
4. Chọn5 mã đầu và gán target weights theo rank với decay0,5, cap35%:

| Rank | Target weight lúc tái cân bằng |
|---|---:|
| 1 | 35,0000% |
| 2 | 34,6667% |
| 3 | 17,3333% |
| 4 | 8,6667% |
| 5 | 4,3333% |

Cap áp vào target allocation khi tái cân bằng, không phải continuous hard cap sau
khi giá trôi. Không có trend filter, volatility targeting hoặc inverse-volatility
allocation trong policy rank final.

| Mục backtest | Giá trị |
|---|---|
| Initial cash | 100.000 |
| Top-K | 5 |
| Holding / rebalance | 20 /20 phiên; một cohort, long-only, không vay |
| Thực thi | Signal cuối t, khớp adjusted-open t+1 |
| Commission | 5bps mỗi chiều |
| Slippage | 5bps mỗi chiều |
| Retained holdings | Net lệnh trước khi tính phí |
| Risk-free rate | 0 |
| Cross-year policy | Carry vốn, holdings và phase; không reset đầu năm |
| Terminal policy | Thanh lý ở phiên cuối toàn khoảng |

Các trường risk_lookback/covariance_shrinkage còn trong BacktestConfig là default
không hoạt động với `weighting=rank`. Stock allocation theo thứ hạng không phụ
thuộc magnitude của predicted return.

## Kết quả được người dùng chấp nhận

Checkpoint/scalers giữ nguyên xuyên các năm; không retrain hoặc chọn lại mỗi năm.
Một run liên tục **02/01/2024–31/08/2026**,668 sessions:

- Total return sau phí: **+216,5001%**.
- Sharpe annualized: **1,4519**.
- Max drawdown: **30,0692%**.
- Ending NAV:316.500,13 từ100.000; annual volatility33,94%.
- CAGR theo convention252 sessions:54,54%/năm, khác total return216,50% toàn khoảng.

Đây là quyết định final của người dùng sau khi đã xem validation/test/reserve và
so các biến thể. Không gọi số này là một kết quả holdout hoàn toàn chưa quan sát
hoặc cam kết hiệu quả tương lai. Universe lịch sử cố định, fractional adjusted-open
proxy và chưa có market impact/liquidity model như các decision trước.

Kết quả standalone mỗi năm không dùng để nhân lại thành total của run liên tục;
xem recorded_backtest và annual_attribution trong bundle. Các thử nghiệm cũ giữ
nguyên, final không đồng nghĩa checkpoint này đã thắng mọi phương pháp/phase chưa thử.

## Đóng gói và kiểm chứng

`scripts/package_final_strategy.py` đọc config final, kiểm tra source SHA, model
architecture và policy với kết quả đã chấp nhận, rồi copy nguyên weights và JSON
preprocessing. Bundle có lịch sử train, nguồn chọn model, config snapshot, signal
rule, policy, số liệu/lệnh/vị thế/NAV đã ghi và inventory hash từng file.

ZIP đã được giải nén sang thư mục tạm, nạp model/scalers từ bản giải nén, dự báo
lại test+reserve từ dữ liệu repo và chạy engine một lần liên tục. Không dùng
forecasts cache. Mọi tensor khớp bitwise, hash checkpoint giữ nguyên; NAV tái lập
sai số tối đa5,82e-11. `replay_audit.json` nằm cạnh các file trong thư mục bundle,
được ghi sau khi kiểm tra ZIP nên không nằm trong chính ZIP bất biến đó.

Để tạo một bản sao kiểm chứng riêng, không ghi đè bundle final:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/package_final_strategy.py \
  --config configs/final/us47_ndcg64_top5_rank.json \
  --output artifacts/selected/final-verification-copy
```

Để nạp model vào code nhận prepared inputs:

```python
from stock_ranking.training import load_checkpoint
predictor = load_checkpoint(
    "artifacts/selected/us47-final-ndcg64-top5-rank-20261125/models/model/best.pt",
    map_location="cpu",
)
```

`strategy.json` là rule/reference cho portfolio, không phải file .pt truyền trực
tiếp vào `load_checkpoint`. Policy JSON thuộc backtest engine; scalers/schema
thuộc predictor. Chỉ có một serializer checkpoint hiện có, không thêm format version.
Checkpoint không chứa optimizer/RNG state để exact-resume training.

README vẫn0 bytes theo yêu cầu trước; không tự cập nhật README hoặc thay đổi các
file report đang có chỉnh sửa của người dùng trong bước chốt final này.
