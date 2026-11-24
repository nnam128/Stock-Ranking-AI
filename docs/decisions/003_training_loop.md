# Trainer và interface bàn giao dữ liệu validation

`stock_ranking.training` điều phối huấn luyện qua các batch và epoch, dùng model
và loss đã triển khai. Trainer nhận batch từ các adapter dữ liệu; việc tạo
feature, dataset và chia fold nằm ngoài trainer. README tiếp tục để trống.
Validator concrete dùng chung hậu xử lý với inference, xem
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

`BaseValidator.evaluate(model)` trả `ValidationResult` gồm NDCG, Rank IC, số query,
K và metric chọn checkpoint. Trainer đặt model ở eval và bọc lời gọi trong `torch.inference_mode()`.
Validator phải dùng tập validation và train-fold transforms, khôi phục dự báo,
tính q, gộp rank và tính linear-gain NDCG@K theo cùng quy tắc inference. K phải
khớp loss config; NDCG phải hữu hạn trong [0,1], Rank IC trong [-1,1] và có ít nhất
một query dùng được. Không dùng test split để chọn epoch. `FinalRankingValidator`
đã hiện thực quy tắc này; điểm scripted trong test chỉ kiểm tra điều khiển early
stopping, không phải kết quả thực nghiệm.

## Train epoch và thống kê

`Trainer` chuyển model sang device trước khi tạo AdamW. `TrainingConfig` dùng
mặc định pilot trong proposal: learning rate 3e-4, weight decay 1e-4, clip norm 1,
tối đa 50 epoch và patience 8. Các giá trị được cấu hình lại khi khởi tạo.

`encoder_warmup_epochs` cho phép train fusion/task heads trước khi mở hai encoder.
Trong warm-up, encoder tắt gradient và ở eval mode; AdamW không tạo state hoặc
áp dụng weight decay lên encoder. Khi mở encoder, patience bắt đầu lại cho giai
đoạn mới. `freeze_encoders=True` giữ encoder cố định suốt lượt train và không
dùng đồng thời với warm-up. Nếu gọi `train_epoch` trực tiếp, truyền `epoch` để
áp dụng đúng lịch; `fit` tự quản lý giá trị này.

Experiment runner có thể đổi model/loss/training qua overrides được ghi vào
`experiment.json`. `initialization_scope="encoders"` chỉ nạp encoder pretrained,
giữ fusion/head khởi tạo theo seed mới; seed đồng thời điều khiển Torch và source
shuffle. Chế độ này kiểm tra biến động khởi tạo head/shuffle trên encoder cố định,
không tương đương pretrain encoder độc lập ở từng seed.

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

`fit(source, validator, initial_validation=initial)` có thể nhận kết quả validation
của chính trọng số hiện tại, cho phép chọn epoch 0 trước fine-tune. Experiment
runner luôn truyền kết quả này và lưu checkpoint ban đầu trước optimizer step.
Caller dùng trainer trực tiếp có thể bỏ đối số này nếu chỉ muốn xét các epoch đã train.

Metric chọn checkpoint là `ValidationResult.score`: NDCG hoặc Spearman Rank IC
theo validator. Mọi score lớn hơn best score đều cập nhật snapshot tốt nhất;
bằng điểm giữ snapshot trước. `min_delta` chỉ áp dụng cho early stopping:
patience theo dõi tiến triển giữa các epoch đã train, độc lập với epoch 0.
Nhờ đó một lượt fine-tune đang hồi phục vẫn có thể tiếp tục dù chưa vượt baseline.
Khi đủ patience hoặc đạt max_epochs, trainer khôi phục model và trạng thái AdamW
của epoch tốt nhất từ snapshot trong bộ nhớ, xóa gradient và để model ở eval.
`FitResult` trả lịch sử từng epoch, best epoch, best NDCG và cờ dừng sớm.
`best_epoch` có thể bằng 0; history chỉ chứa các epoch train từ 1. Không lấy
`history[best_epoch-1]` khi epoch 0 thắng. Rank IC và metric chọn model được trả
trong `best_rank_ic` và `selection_metric`.

Sau fit, gọi `save_checkpoint` với model đã chọn cùng transforms, cấu hình
inference và manifest để lưu một file dùng lại khi dự báo. Xem
[checkpoint sau huấn luyện](005_checkpoint.md). Chưa lưu trạng thái RNG/source
để resume chính xác; việc khôi phục optimizer tốt nhất hiện chỉ ở bộ nhớ.

Experiment runner lưu `best.pt` cho model được chọn, `best_finetuned.pt` cho
epoch train tốt nhất, `initial_validation.json` cho baseline và các prediction
CSV riêng để đối chiếu. Hai checkpoint dùng cùng định dạng tập trung hiện có.
Model tại epoch 0 sau encoder pretraining vẫn có task head chưa được train;
score validation tốt hơn ở một seed không chứng minh khả năng dự báo ổn định.

Modal retry tái sử dụng lượt đã có `summary.json`. Nếu worker để lại một lượt
chưa hoàn tất, artifact cũ được đổi tên sang thư mục `-incomplete-...` trước khi
train lại từ đầu. Đây không phải resume optimizer/RNG. `--resume-from` tiếp tục
nhóm thí nghiệm và bỏ qua các lượt đã tải hoàn chỉnh về local.

## Kiểm chứng

Integration test dùng model/loss thật với batch giả lập để kiểm tra cập nhật
tham số, clipping, skip batch không làm đổi tham số/trạng thái AdamW, query chỉ có
relevance bằng nhau, phát hiện loss/gradient lỗi và tổng hợp theo số query. Điểm
validation giả lập kiểm tra patience, min_delta, giới hạn epoch, K và khôi phục
model/optimizer của đúng epoch tốt nhất, kể cả epoch 0. Kết quả train dữ liệu thực
được lưu riêng trong thư mục artifacts của từng lượt chạy.
