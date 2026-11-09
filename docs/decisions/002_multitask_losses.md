# Loss đa nhiệm theo proposal v6

Phần tiếp theo sau backbone triển khai mục 5 của proposal v6. Mã nằm trong
`src/stock_ranking/losses/`; không phụ thuộc feature engineering, dataset hay
nguồn giá cụ thể. README vẫn để trống cho tới khi hoàn tất phần triển khai.
Trainer được bổ sung sau phần loss; xem [training loop](003_training_loop.md).

## Nhãn và mask

`MultitaskTargets` nhận return chuẩn hóa, log-volatility chuẩn hóa và relevance
thực tế có shape `[B,N,1]`, cùng ba mask boolean `[B,N]` riêng biệt. Regression
labels phải ở thang đã chuẩn hóa bằng thống kê train của fold. Relevance là nhãn
số nguyên không âm, được tạo từ q thực tế; loss không tự tạo q hoặc nhãn relevance.

Mask dùng cho mỗi task là giao của mask nhãn và `ModelOutputs.valid_mask`.
NaN/Inf được phép ở target bị mask; phải chọn phần có nhãn trước khi tính loss.
Thiếu một target không thay đổi input mask hay loại token context của Transformer.
Caller giữ nguyên mapping ngày/ticker giữa inputs và targets; validator không phát
hiện được sai mapping nếu các tensor vẫn cùng shape.

## Công thức và reduction

`MaskedHuberLoss` dùng Huber với delta cấu hình được, mặc định 1. Mỗi query lấy
trung bình trên các mã có nhãn, rồi lấy trung bình các query có nhãn để ngày nhiều
mã không tự có trọng số lớn hơn. Query không có nhãn được bỏ khỏi trung bình.

`PairwiseNDCGLoss(top_k)` chỉ xét cặp có relevance_i > relevance_j trong cùng
query. Gain là relevance tuyến tính; discount ở rank r là `1/log2(r+1)` nếu r
không vượt K, ngược lại bằng 0. Sắp score giảm dần để xác định vị trí hiện tại.
Trọng số cặp là `abs((gain_i-gain_j)*(discount_i-discount_j))/IDCG@K`, với IDCG
tính từ thứ tự relevance lý tưởng của các mã có nhãn trong query đó.

Loss cặp là trọng số nhân `softplus(-(score_i-score_j))`. Tổng loss cặp được
chia cho tổng trọng số cặp có tác động, rồi lấy trung bình các query sử dụng được.
Không truyền gradient qua relevance, sort hoặc trọng số. Cặp relevance bằng nhau
không được sử dụng; cặp hoàn toàn dưới K có trọng số 0. K có thể lớn hơn số mã.
Score bằng nhau dùng stable sort theo thứ tự ticker đầu vào; caller nên duy trì
thứ tự ticker xác định. Quy tắc này dùng cho loss, tách khỏi average rank và
tie-break của bước gộp thứ hạng inference chưa triển khai.

Query có ít hơn hai nhãn hoặc tất cả relevance bằng nhau được bỏ qua. `TaskLoss`
trả `value`, `queries_used`, `queries_skipped` để trainer có thể tổng hợp và log.
Nếu không có query dùng được, loss bằng 0 với autograd hợp lệ. Trainer tương lai
phải bỏ optimizer step khi tất cả task đang bật đều không có query sử dụng được,
để weight decay không cập nhật model trên batch thiếu toàn bộ nhãn.

## Tổng loss

`MultitaskLoss(LossConfig(top_k=K))` mặc định dùng:

```text
total = 0.2 * return_huber + 0.2 * log_volatility_huber + 1.0 * ranking_loss
```

Các hệ số được ghi đè qua `LossConfig`, tách khỏi `ModelConfig` và trọng số gộp
hạng inference. Không tự chuẩn hóa lại các hệ số khi một task thiếu nhãn.
Weight bằng 0 tắt đường autograd của task đó; có thể chạy đối chứng ranking-only
bằng cách đặt cả hai regression weights bằng 0. Ít nhất một weight phải dương.

Kết quả `MultitaskLossResult` chứa tổng loss và báo cáo từng task. Tính toán loss
cho đầu vào float16/bfloat16 dùng float32; float64 được giữ nguyên. Chưa triển khai
trainer, metric chọn checkpoint, target transforms hoặc hậu xử lý dự báo.

## Kiểm chứng

Test đối chiếu Huber, logistic và delta NDCG với ví dụ tính tay; kiểm tra gain
tuyến tính, K, query reduction, score/relevance ties, nhãn thiếu, score lớn và
gradient bằng sai phân hữu hạn. Integration test kiểm tra mask riêng từng task,
giao với input mask, total bằng tổng có trọng số, batch thiếu toàn bộ nhãn và
optimizer step với loss thực tế ở cả chế độ đa nhiệm lẫn ranking-only. Ở chế độ
ranking-only, hai regression head không nhận gradient và không đổi sau step.
