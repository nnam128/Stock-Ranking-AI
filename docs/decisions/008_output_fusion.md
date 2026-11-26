# Hai model độc lập và fusion ở đầu ra

Giả thuyết cần kiểm tra: GRU học return/volatility, Transformer cross-sectional
học LTR; tách nhiệm vụ có thể giảm ảnh hưởng giữa các gradient so với một vector
concat dùng chung. Đây là giả thuyết thực nghiệm, không phải quy tắc về encoder.

## Kiến trúc

```text
Temporal [B,N,L,10] -> GRU -> projection -> return head, log-volatility head -> q_hat
Snapshot [B,N,37] -> Transformer -> projection -> ranking head -> s_LTR

cost = alpha * rank_desc(q_hat) + (1-alpha) * rank_desc(s_LTR)
```

Hai model dùng encoder, projection và head riêng, train bằng hai optimizer riêng.
Không concat hoặc truyền hidden vector qua model kia. `OutputFusionModel` chỉ
ghép các scalar output theo đúng vị trí ticker để postprocessor hiện có xử lý.
Không có trainable layer nào được thêm ở bước fusion đầu ra.

Return và log-volatility được inverse transform trước khi tính
`q_hat = (return_hat - rf) / max(exp(log_vol_hat), train_volatility_floor)`.
Không cộng trực tiếp return, volatility và LTR score vì khác thang đo.
Fusion dùng average descending ranks và cùng tie-break LTR/ticker của proposal.
Alpha 0 dùng rank LTR, alpha 1 dùng rank q; LTR vẫn là tie-break nếu cost bằng nhau.

Mỗi network vẫn là `MultitaskRankingModel` với `branch_mode` và `head_names` phù hợp:
GRU chỉ có `return`, `log_volatility`; Transformer chỉ có `ranking`.
Không khởi tạo nhánh/head thừa rồi giữ chúng ở trạng thái không học.
Test kiểm tra ảnh hưởng của từng input và đường gradient tách biệt.

## Thiết kế so sánh

Plan nằm ở `configs/experiments/us47_output_fusion.json`:

- Train 2020–2022, 655 query; validation 2023, 229 query có nhãn.
- Cùng 47 feature, 20 mã, lookback 20, horizon 20, Top-K 10.
- Hai seed 42 và 7; mỗi seed có GRU hai head, Transformer LTR và concat ba head.
- Cùng encoder pretrained trên train của seed tương ứng. Chỉ copy encoder phù hợp
  từ checkpoint parallel; projection/head được khởi tạo mới.
- Hidden encoder 128, hai layer; head hidden widths `[64,32]`; dropout 0,1.
- Tối đa 20 epoch/network, patience 5, learning rate encoder 3e-5, projection/head 3e-4.
- Loss return 1, log-volatility 0,1 và LTR 1 ở các head tương ứng.
- Checkpoint dùng đánh giá là `best_finetuned.pt`, ít nhất một optimizer epoch;
  không lấy epoch 0 có task head khởi tạo ngẫu nhiên làm kết quả đã train.

So sánh chính dùng alpha 0,5 đã định trước, trung bình hai seed. Ngoài ra thử
`[0,0.25,0.5,0.75,1]` trên cả hai kiến trúc với cùng checkpoint đã train.
Đây là kiểm tra trọng số ở đầu ra, không train lại từng alpha. Epoch concat
được chọn bằng alpha 0,5; epoch mỗi model độc lập được chọn bằng thứ hạng riêng.
Các quy tắc chọn epoch khác nhau là một phần của hai quy trình được so sánh.

NDCG@10 là metric chính, vẫn báo NDCG@5, IC@10 và IC toàn universe.
Nhãn đánh giá cùng reference horizon 20 của các lượt trước để thay đổi volatility
floor do refit không làm đổi đối tượng so sánh. Khoảng tin cậy chênh lệch giữa
hai kiến trúc ở alpha 0,5 dùng paired moving-block bootstrap 20 phiên, 2.000 mẫu.
Các khoảng này không loại bỏ thiên lệch chọn epoch/hyperparameter trên validation.

## Lưu, tải và backtest

Hai checkpoint `.pt` giữ nguyên format hiện có tại `training/checkpoint.py`.
`save_output_fusion()` lưu một JSON tham chiếu hai file và SHA-256 của chúng,
không thêm một `_FORMAT_VERSION` hoặc một định dạng weights khác.
Loader yêu cầu khớp schema/lookback/horizon/fold/target transforms, input transforms
và retained split dates; kiểm tra hash để phát hiện file bị thay thế.

```python
from stock_ranking.training import save_output_fusion, load_predictor

save_output_fusion("gru/best_finetuned.pt", "transformer/best_finetuned.pt",
                   "fusion.json", fusion_weight=0.5)
predictor = load_predictor("fusion.json")
rankings = predictor.predict(inputs, metadata, feature_schema=schema)
```

`backtest_model.py --checkpoint late=fusion.json` dùng cùng engine và chính sách
thực thi như checkpoint concat. Cả hai component phải giữ thư mục `data/` bên cạnh.
Không chọn alpha hoặc checkpoint bằng kết quả backtest.

```bash
.venv/bin/python -m modal run scripts/train_modal.py \
  --job-plan configs/experiments/us47_output_fusion.json --search-top-k 10 --epochs 20
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/summarize_improvement_search.py artifacts/modal/RUN_ID
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/compare_output_fusion.py artifacts/modal/RUN_ID
```

Script so sánh xuất metric từng seed/alpha, metric trung bình seed, bootstrap,
biểu đồ và một ZIP chứa cặp checkpoint được chọn cùng artifacts và hashes.
Các kết quả là exploratory trên validation đã dùng nhiều lần để chọn model.
Test 2024–2025 và reserve chưa được dùng. README tiếp tục để trống.

## Kết quả ngày 24/11/2026

Modal run: `us47-improve-custom-20261124T140153Z-07fdeb`.
Cả sáu lượt hoàn tất, đã tải 18 checkpoint và kiểm tra reload CPU/GPU.
Output fusion có tổng 618.883 tham số; concat có 618.755, chênh 128 tham số.
Do đó khác biệt kết quả không đi kèm một thay đổi lớn về số tham số.

Trung bình hai seed, trên cùng 229 ngày và cùng nhãn reference:

| Kiến trúc, alpha 0,5 | NDCG@10 | NDCG@5 | IC@10 | IC toàn universe |
|---|---:|---:|---:|---:|
| Concat ba head | 0,615823 | 0,550032 | 0,016646 | 0,002663 |
| Hai model, fusion đầu ra | 0,595713 | 0,534964 | 0,021533 | -0,040466 |

Chênh NDCG@10 output trừ concat là -0,020110; khoảng bootstrap 95%
[-0,043740; 0,003335] cắt qua 0. Chưa có bằng chứng cải thiện từ kiến trúc tách.
IC@10 nhỉnh hơn trong khi NDCG@10 và IC toàn universe thấp hơn; không đổi metric
chính sau khi xem kết quả để gọi lượt thử này là một cải thiện.

Ở các endpoint, trung bình NDCG@10 của GRU q-only là 0,603305 và Transformer
LTR-only là 0,601280. Với concat, q-only đạt 0,621615 và LTR-only đạt 0,612993.
Quan sát này gợi ý việc ép mỗi nhánh chỉ phục vụ một loại head có thể bỏ bớt
thông tin hữu ích. Thử nghiệm chưa tách riêng được ảnh hưởng của việc chia sẻ
gradient, projection và quy tắc chọn epoch; không coi đây là chứng minh nhân quả.

Cấu hình output cao nhất trong grid là seed 42, alpha 1, NDCG@10 0,603664.
Đây là trường hợp bỏ điểm LTR khỏi rank cost, không phải bằng chứng fusion thành công.
Đối chứng return-only đã chọn trước ở các lượt cũ vẫn cao hơn, khoảng 0,640246.

Backtest tại `artifacts/backtests/us47-output-fusion-validation-2023-20261124`,
giữ nguyên Top-10, H=R=20, vốn 100.000, phí/slippage mỗi loại 5 bps mỗi chiều:

| Chiến lược | Return net | Sharpe năm | Max drawdown |
|---|---:|---:|---:|
| Output 50/50, seed 42 | 48,53% | 2,41 | 8,66% |
| Output 50/50, seed 7 | 45,84% | 2,35 | 8,43% |
| Concat 50/50, seed 42 | 56,48% | 2,32 | 13,36% |
| Concat 50/50, seed 7 | 62,37% | 2,69 | 8,31% |
| Universe đều trọng số | 69,61% | 2,76 | 8,37% |

Lợi nhuận output thấp hơn concat ở cả hai seed; Sharpe/drawdown không xếp hạng
giống return ở mọi seed. Các kết quả vẫn chỉ là exploratory validation, với những
giới hạn về universe/giá điều chỉnh/thanh khoản đã nêu trong decision 007.

Trong thư mục run, `output_fusion/` chứa `comparison.csv`, `seed_means.csv`,
`report.json`, `fusion_weights.png/pdf`, `selected_output_model.zip` và
`deployment_audit.json`. ZIP được giải nén sang thư mục tạm, nạp lại hai checkpoint
bằng đường dẫn tương đối và xác nhận dự báo giống hệt package gốc.
Kiểm tra inference CPU trên nguồn input-only của backtest so với fusion CSV từ
GPU có sai lệch NDCG@10 tối đa 0,000125 và IC@10 dưới 0,001.
381 test pass, gồm đường checkpoint-pair -> inference không có nhãn -> NAV.
