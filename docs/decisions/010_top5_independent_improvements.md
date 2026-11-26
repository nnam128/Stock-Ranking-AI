# Thử riêng từng cải tiến cho đối chứng Top-5

Đối chứng cố định theo decision 009: hai encoder GRU + Transformer, concat,
một head return, Top-5 chia đều, H=R=20, vốn 100.000 và phí/slippage mỗi loại
5 bps mỗi chiều. Không ghi đè checkpoint hoặc chính sách đã chốt.

## Phần 1: loss xếp hạng trên return head

`LossConfig.return_ranking_weight` mặc định bằng 0 nên các lượt cũ giữ nguyên
objective. Khi bật, objective là:

```text
Huber(standardized_return_hat, standardized_return)
  + lambda * PairwiseNDCGLoss@5(standardized_return_hat, dense_rank(realized_return))
```

Không thêm head hoặc tham số model. Dense relevance được tạo từ return label
của train query, dùng return mask giao với input mask. Không dùng relevance q
hoặc volatility mask để xác định nhãn của loss mới. Standardization affine có
scale dương nên giữ thứ tự return trong cùng query. Nhãn không nhận gradient.

Trainer ghi riêng `return_ranking_loss` và cộng đúng trọng số vào total loss.
`return_ranking_top_k=5` độc lập với `LossConfig.top_k=10`, vốn phải khớp cutoff
validator. Giữ nguyên cách chọn epoch bằng NDCG@10 q-reference như đối chứng để
không đồng thời thay loss và quy tắc chọn checkpoint. Đây không phải một lượt
chọn epoch trực tiếp bằng return backtest hoặc NDCG@5 theo return.

Plan `configs/experiments/us47_return_top5_improvements.json` có lambda 0/0,1/0,3
cho hai seed 7 và 42. Mỗi nhóm seed dùng cùng toàn bộ trọng số khởi tạo của
`backbone_pretrained.pt` từ lượt full-train tương ứng: encoder, fusion và return
head. Cùng 655 ngày train 2020–2022, 229 ngày validation có nhãn năm 2023,
learning rate head/fusion 3e-4, encoder 3e-5, tối đa 20 epoch, patience 5.
Chỉ dùng `best_finetuned.pt` có ít nhất một epoch, loại epoch 0 khỏi kết quả đã train.

Mỗi checkpoint được backtest với chính sách Top-5 chia đều gốc. Không dùng
buffer hoặc risk weighting ở phần này. Phải so mỗi lambda với control cùng seed,
không lấy seed tốt nhất của biến thể so với seed kém hơn của control.

## Phần 2: buffer giữ cổ phiếu trong Top-7

`BacktestConfig.rank_buffer=7`: tại lịch tái cân bằng, ưu tiên giữ cổ phiếu trong
nhóm vừa đáo hạn nếu chúng còn ở Top-7 của tín hiệu phiên trước. Sau đó bổ sung
theo rank tốt nhất đến tối đa 5 mã. Các cổ phiếu giữ lại vẫn được chỉnh về trọng
số đều, không có yêu cầu giữ nguyên số cổ phiếu. Bù trừ lệnh trước phí như cũ.

Với các cohort chồng nhau, buffer chỉ xét nhóm đáo hạn được cấp lại vốn, không
lấy cổ phiếu đang bị ràng buộc trong nhóm khác. Không chọn lại cổ phiếu theo
khả năng có giá ở phiên nhập lệnh. Mặc định rank_buffer=None giữ chính sách cũ.

## Phần 3: phân bổ theo rủi ro, giữ nguyên Top-5 dự báo

Hai chính sách độc lập từ cùng checkpoint, không có buffer:

- Inverse volatility: trọng số tỷ lệ nghịch độ lệch chuẩn return lịch sử.
- Minimum variance: tối thiểu hóa variance danh mục với covariance shrinkage
  50% về ma trận đường chéo, long-only, tổng trọng số bằng 1.

Cả hai dùng 60 simple daily returns từ adjusted open, thông tin đến open phiên
phát tín hiệu t, không dùng giá nhập open t+1 hoặc tương lai. Nguồn risk_prices
có lịch sử trước split nên ngày đầu 2023 đã đủ quan sát từ 2022. Universe và
calendar trong kỳ đánh giá phải khớp panel giá thực thi.

Giới hạn mỗi trọng số mục tiêu lúc mở nhóm là 30%; không áp trần liên tục giữa
các kỳ tái cân bằng. Minimum variance dùng projected gradient lên capped simplex,
tối đa 1.000 bước, dừng khi thay đổi trọng số dưới 1e-10. Có thể phân bổ 0 cho
một mã trong nhóm được chọn; không thay mã đó bằng cổ phiếu ngoài Top-5.
Inverse volatility dùng phân bổ tỷ lệ có chặn, không clip rồi normalize làm vi
phạm lại giới hạn 30%. Nếu thiếu đủ lịch sử hoặc variance không hợp lệ, dùng
equal-weight và ghi rõ fallback; không forward-fill từ tương lai.

Cash budgeting/bisection vẫn giải sau phí. Nếu mã được chọn thiếu giá nhập,
phần vốn của nó ở tiền mặt, không renormalize sang các mã có giá khác. Giá đang
giữ bị thiếu vẫn gây lỗi rõ ràng. Đối chứng universe luôn equal-weight, không
kế thừa buffer hoặc risk weighting của model.

## Chạy và kiểm chứng

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/evaluate_top5_improvements.py \
  --output artifacts/analysis/us47-top5-improvements-20261124
.venv/bin/python -m modal run scripts/train_modal.py \
  --job-plan configs/experiments/us47_return_top5_improvements.json --search-top-k 10 --epochs 20
```

Script policy dùng dự báo input-only đã lưu của checkpoint chốt. Nó đối chiếu
hash giá, kiểm tra đầy đủ rank/ticker, tái lập NAV đối chứng và lưu từng sổ lệnh,
vị thế, cohort, risk as-of, target weights, fallback và NAV gross/net. Cache chỉ
được dùng lại khi hash dự báo/giá và configs khớp.

Test kiểm tra gradient loss theo return trái chiều với nhãn q, masks/NaN/ties,
gradient đi vào cả hai encoder mà không thêm head, và báo cáo total loss.
Test policy kiểm tra buffer giảm lệnh ở ví dụ giải tích, weights long-only/capped,
variance không cao hơn equal-weight trên covariance mẫu và việc sửa giá tương
lai không làm đổi weights/lệnh/NAV quá khứ. Integration test nạp checkpoint/pair,
đọc risk history trước split và chạy lại khi toàn bộ nhãn validation bị xóa.

Tất cả kết quả thuộc validation 2023 đã dùng nhiều lần để chọn cấu hình.
Không diễn giải chúng là test ngoài mẫu mới. Test 2024–2025 và reserve chưa dùng.
README tiếp tục để trống.

## Kết quả hoàn tất ngày 24/11/2026

Run train `us47-improve-custom-20261124T143643Z-c7bd4c`: sáu lượt hoàn tất,
18 checkpoint đã tải về. Audit CPU/GPU xác nhận checkpoint/dự báo khớp trong
tolerance của project. Hai control tái lập **toàn bộ tensor** của checkpoint
đã train trước đây, seed 7 epoch 10 và seed 42 epoch 8. Không dùng epoch 0.
398 test pass.

Phần loss: cùng Top-5 chia đều, không thay chính sách danh mục:

| Lambda | Return seed 7 | Sharpe seed 7 | Return seed 42 | Sharpe seed 42 |
|---|---:|---:|---:|---:|
| 0, đối chứng | 84,98% | 2,46 | 112,89% | 3,15 |
| 0,1 | 81,78% | 2,41 | 111,80% | 3,09 |
| 0,3 | 70,17% | 2,23 | 109,02% | 3,12 |

Loss mới giảm return/Sharpe so với control cùng seed trong cả hai seed.
NDCG@10 reference cũng giảm: seed 7 từ 0,640246 xuống 0,637426/0,633338;
seed 42 từ 0,636142 xuống 0,634393/0,633635. IC@10 ở lambda 0,1 tăng nhẹ
nhưng không chuyển thành return danh mục tốt hơn. Không đổi cách chọn epoch
sau khi xem kết quả để lấy một backtest cao hơn.

Phần policy: giữ nguyên control loss gốc của từng seed, không có loss mới:

| Seed | Policy | Return net | Sharpe | Max drawdown |
|---|---|---:|---:|---:|
| 7 | Chia đều Top-5 | 84,98% | 2,46 | 13,07% |
| 7 | Buffer Top-7 | 78,16% | 2,38 | 13,55% |
| 7 | Inverse volatility 60 | 83,65% | 2,64 | 11,34% |
| 7 | Minimum variance 60 | 82,92% | 2,73 | 10,85% |
| 42 | Chia đều Top-5 | 112,89% | 3,15 | 9,67% |
| 42 | Buffer Top-7 | 99,07% | 2,98 | 10,67% |
| 42 | Inverse volatility 60 | 99,16% | 3,09 | 8,66% |
| 42 | Minimum variance 60 | 91,40% | 3,00 | 8,37% |

Buffer giảm chi phí nhưng return/Sharpe đều giảm. Hai policy risk giảm drawdown
ở cả hai seed, đồng thời giảm return; Sharpe chỉ cải thiện trên seed 7. Vì vậy
chưa có bằng chứng chúng giúp tăng return trong thiết lập đã thử. Cả bốn lượt
risk đều có đủ 60 quan sát ở tất cả 13 lần mở nhóm, không có fallback; audit
xác nhận risk_asof trước entry và mọi target weight không vượt 30%.

Đối chứng seed 42 có backtest tốt hơn bản người dùng đã chốt ở seed 7 trên kỳ
này, dù NDCG@10 thấp hơn. Đây là phát hiện về **chọn checkpoint/seed**, không
phải thành quả của loss mới hoặc kiến trúc mới. Gói ứng viên độc lập ở
`artifacts/selected/us47-return-only-top5-seed42-candidate-20261124.zip`, runtime
top_k=5, giữ nguyên trọng số epoch 8. Gói được giải nén sang thư mục tạm và nạp
lại, dự báo khớp hoàn toàn. Bản chốt seed 7 vẫn giữ nguyên, chưa tự thay thế.

Kết quả tổng hợp:

- `artifacts/analysis/us47-top5-improvements-20261124/all_results.csv`: 12 dòng
  cho sáu thiết lập ở hai seed, gồm return/Sharpe/drawdown/volatility/chi phí.
- Cùng thư mục có `comparison.csv`, `training_comparison.csv`,
  `training_seed_means.csv`, `final_report.json`, sổ lệnh và biểu đồ.
- `trained_checkpoints.zip`: cả sáu checkpoint **đã train** cùng config, input
  transforms, split dates và lịch sử train; portfolio config Top-5 đi riêng.
- `artifacts/analysis/us47-top5-improvements-seed42-20261124/`: policy replication
  của seed 42 với cùng các tham số đã định trước trên seed 7.
- `artifacts/backtests/us47-return-rank-top5-validation-2023-20261124/`: backtest
  của sáu lượt train với cùng cấu hình chia đều Top-5.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/evaluate_top5_improvements.py \
  --output artifacts/analysis/us47-top5-improvements-20261124 \
  --training-group artifacts/modal/us47-improve-custom-20261124T143643Z-c7bd4c \
  --training-backtest artifacts/backtests/us47-return-rank-top5-validation-2023-20261124
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/evaluate_top5_improvements.py \
  --source artifacts/backtests/us47-return-rank-top5-validation-2023-20261124 \
  --model return_control_seed42 \
  --output artifacts/analysis/us47-top5-improvements-seed42-20261124
```

Chỉ diễn giải trên validation 2023. Không gọi ứng viên có return cao nhất trong
lần so sánh này là model tốt nhất ngoài mẫu hoặc tốt nhất trong mọi checkpoint
chưa được backtest. Không có kết quả test 2024–2025 hoặc reserve trong báo cáo.
