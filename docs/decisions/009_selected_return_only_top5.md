# Chốt đối chứng return-only, Top-5

Ngày 24/11/2026, người dùng chọn checkpoint return-only đã train làm đối chứng
cho các cải tiến tiếp theo, với chính sách danh mục Top-5.

## Kiến trúc đã kiểm tra trong checkpoint

`branch_mode="parallel"`, gồm cả hai encoder:

```text
Temporal [N,20,10] -> GRU 128 x 2 layers ----------+
                                                 +-> Concat -> projection 128
Snapshot [N,37] -> Transformer 128 x 2 layers ----+       -> MLP [64,32] -> return
```

Chỉ có một head `return`. Hai encoder vẫn cùng học qua loss return; return-only
không có nghĩa GRU-only. Không có volatility head hoặc ranking head trong state
dict. `ranking_mode="return"` sắp giảm dần return dự báo, không chia volatility
và không fusion hai loại output score. Tham số fusion_weight/volatility_floor cũ
trong InferenceConfig không được dùng ở ranking mode này.

Horizon 20 phiên, lookback 20, universe 20 mã. Chỉ mua 5 mã đứng đầu, chia đều
khoảng 20% vốn mỗi mã lúc mở nhóm. Giữ và tái cân bằng mỗi 20 phiên; nhập ở open
phiên sau tín hiệu; phí và slippage mỗi loại 5 bps mỗi chiều.

## Checkpoint và lịch sử chọn model

Checkpoint nguồn:
`artifacts/selected/us47-best-trained-ndcg10-final-20261124/best.pt`.
Model gốc `return_direct_full_seed7`, epoch 10, 655 query train 2020–2022.
Epoch đã được chọn bằng NDCG@10 trên validation 2023; chưa train lại theo Top-5.
K=5 được chọn sau khi so sánh backtest validation K=5/10/20, không phải trên test.

Package được chốt:
`artifacts/selected/us47-return-only-top5-20261124/` và ZIP cùng tên.
`best.pt` giữ nguyên toàn bộ tensor trọng số, chỉ cập nhật inference top_k từ 10
thành 5. Dùng lại checkpoint format duy nhất của project, không đổi format version.

Các file training như experiment, summary và data/config.json giữ nguyên lịch sử
K=10. `data/training_inference_config.json` giữ policy cũ, còn
`data/inference_config.json` là policy chạy mới K=5. `selection_manifest.json`
ghi lựa chọn mới, hashes và metrics; `training_selection_manifest.json` giữ bản
chọn checkpoint cũ. `backtest_config.json` xác định chính sách giao dịch Top-5.

## Kết quả validation đã chọn

Vốn đầu 100.000; NAV cuối 184.983,54; return sau phí 84,9835%; Sharpe năm 2,4577;
max drawdown 13,0734%; biến động năm 26,8030%. Đây là return của kỳ 2023, không
gọi là CAGR; số CAGR trong metrics là một phép annualize riêng.

Backtest nguồn:
`artifacts/backtests/us47-top-k-validation-2023-20261124/return_control_top05/`.
Đối chứng đều trọng số 20 mã đạt return 69,6137%, Sharpe 2,7552 và drawdown 8,3720%.
Model hơn về return trong kỳ này, chưa hơn về Sharpe hoặc drawdown.

Package phải được nạp lại để chạy inference và backtest từ đầu, xác nhận khớp
NAV nguồn sau khi đổi policy K. Bản ZIP cũng phải nạp lại được sau khi giải nén.
Test 2024–2025 và reserve tiếp tục giữ nguyên. Các cải tiến sau phải so với đối
chứng đã chốt, không ghi đè checkpoint này hoặc chỉ báo cấu hình tốt nhất của
validation như bằng chứng ngoài mẫu. README tiếp tục để trống.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/backtest_model.py \
  --checkpoint selected=artifacts/selected/us47-return-only-top5-20261124/best.pt \
  --config configs/backtest/us_top5_h20.json --split validation \
  --output artifacts/backtests/selected-top5-new-run
```
