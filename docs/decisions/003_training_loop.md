# Trainer và interface bàn giao dữ liệu validation

`stock_ranking.training` điều phối huấn luyện qua các batch và epoch, dùng model
và loss đã triển khai. Phần này chưa xây dựng feature, dataset, chia fold hoặc
hậu xử lý ranking. README tiếp tục để trống.
Validator concrete và hậu xử lý được bổ sung ở bước sau, xem
[inference và validation](004_inference_and_validation.md).

## Interface cho teammate

`TrainingBatch` ghép `ModelInputs` và `MultitaskTargets` có cùng ngày/ticker.
`to(device)` chuyển tất cả feature, label và mask cùng nhau, giữ nguyên dtype.
Nguồn dữ liệu phải đảm bảo feature đã được xử lý theo train-fold artifacts,
lịch sử đủ lookback, query không bị chia nhỏ giữa batch và mapping nhất quán.

`BaseBatchSource.iter_batches(epoch)` trả một iterable mới cho mỗi epoch đánh số
từ 1. Có thể bọc DataLoader hoặc một danh sách batch; không tái sử dụng generator
đã cạn. Source chịu trách nhiệm split/purge và thứ tự batch; trainer không đọc
file, shuffle ticker hoặc tự chia dữ liệu theo thời gian.

`BaseValidator.evaluate(model)` trả `ValidationResult(final_ndcg, queries_used,
top_k)`. Trainer đặt model ở eval và bọc lời gọi trong `torch.inference_mode()`.
Validator phải dùng tập validation và train-fold transforms, khôi phục dự báo,
tính q, gộp rank và tính linear-gain NDCG@K theo cùng quy tắc inference. K phải
khớp loss config; score phải hữu hạn trong [0,1] và có ít nhất một query dùng được.
Không dùng test split để chọn epoch. Hiện chỉ có interface, chưa có validator
concrete hoặc NDCG từ ranking cuối; điểm scripted trong test chỉ kiểm tra điều
khiển early stopping, không phải kết quả thực nghiệm.

## Train epoch và thống kê

`Trainer` chuyển model sang device trước khi tạo AdamW. `TrainingConfig` dùng
mặc định pilot trong proposal: learning rate 3e-4, weight decay 1e-4, clip norm 1,
tối đa 50 epoch và patience 8. Các giá trị được cấu hình lại khi khởi tạo.

`train_epoch(batches)` đặt train mode, xóa gradient mỗi batch, chạy forward/loss,
backward, clip global gradient norm rồi optimizer step. Batch không có query
dùng được ở bất kỳ task đang bật nào được bỏ optimizer step, kể cả weight decay.
Loss hoặc gradient không hữu hạn gây lỗi trước optimizer step của batch đó.
Epoch rỗng gây lỗi; `fit()` cũng từ chối epoch không có optimizer step nào.

`EpochMetrics` ghi số batch, optimizer step, batch bỏ qua và query dùng/bỏ qua
từng task. Mean loss của task được tổng hợp bằng số query dùng được, thay vì
trung bình các mean theo batch. Task không có query dùng được có mean là None.
`total_loss` là tổng các mean task theo trọng số loss; `max_pre_clip_grad_norm`
ghi norm lớn nhất đo trước clipping trong epoch.

## Fit và khôi phục epoch tốt nhất

`fit(source, validator)` đánh giá sau mỗi epoch. NDCG phải lớn hơn best score
cộng `min_delta` mới được tính là cải thiện; bằng điểm không reset patience.
Khi đủ patience hoặc đạt max_epochs, trainer khôi phục model và trạng thái AdamW
của epoch tốt nhất từ snapshot trong bộ nhớ, xóa gradient và để model ở eval.
`FitResult` trả lịch sử từng epoch, best epoch, best NDCG và cờ dừng sớm.

Có thể gọi `save_model_checkpoint(trainer.model, path)` sau fit để lưu model đã
chọn. Trainer chưa lưu checkpoint có thể resume chính xác: RNG, trạng thái source,
data version và preprocessing artifacts chưa được đóng gói. Model-only checkpoint
vẫn giữ format đã có; việc khôi phục optimizer ở đây chỉ diễn ra trong bộ nhớ.

## Kiểm chứng

Integration test dùng model/loss thật với batch giả lập để kiểm tra cập nhật
tham số, clipping, skip batch không làm đổi tham số/trạng thái AdamW, query chỉ có
relevance bằng nhau, phát hiện loss/gradient lỗi và tổng hợp theo số query. Điểm
validation giả lập kiểm tra patience, min_delta, giới hạn epoch, K và khôi phục
model/optimizer của đúng epoch tốt nhất. Chưa chạy huấn luyện trên dữ liệu thực.
