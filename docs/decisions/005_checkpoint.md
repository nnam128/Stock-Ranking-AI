# Một checkpoint dùng chung sau huấn luyện

Toàn bộ lưu/đọc checkpoint nằm ở `stock_ranking.training.checkpoint`. Chỉ có một
format, một `_FORMAT_VERSION = 1` và hai hàm `save_checkpoint`, `load_checkpoint`.
Không tách file model-only với file inference. Chưa có checkpoint từ train thực
tế cần tương thích; đã bỏ migration và các API lưu/đọc cũ. README vẫn để trống.

## Thời điểm lưu và cách gọi

Trong quy trình project, gọi save sau khi fit đã chọn và khôi phục model tốt nhất:

```python
from stock_ranking.training import save_checkpoint, load_checkpoint

result = trainer.fit(train_source, validator)
save_checkpoint(
    trainer.model,
    path,
    target_transforms=transforms,
    inference_config=inference_config,
    manifest=manifest,
)

predictor = load_checkpoint(path)
rankings = predictor.predict(inputs, metadata, feature_schema=input_schema)
```

Hàm save chỉ chụp trạng thái hiện tại, không kiểm chứng model đã train; quy trình
gọi sau fit chịu trách nhiệm điều đó. Không tự lưu khi import hoặc khởi tạo model.
Trong test, file tạm dùng để kiểm chứng lưu/nạp, không phải kết quả train thực tế.

## Nội dung một file

- ModelConfig và state_dict của model được chọn.
- TargetTransforms: mean/scale return và log-volatility của train fold.
- InferenceConfig: horizon, K, volatility floor và trọng số gộp rank.
- InferenceManifest: model/data version, fold, tên/thứ tự feature và lookback.
- format_version: định dạng payload, chỉ được định nghĩa tại một nơi.

Chính file này được đọc khi inference. Loader khôi phục model và postprocessor
thành Predictor; không cần ghi thêm checkpoint khác để dự báo. Head mới hoặc
head đã bị loại được khôi phục theo cùng ModelConfig và ma trận hidden sizes.

## Kiểm tra và giới hạn

Save kiểm tra config/manifest khớp kích thước model, horizon và head cần cho
chính sách ranking. Không đổi mode/device của model; thư mục cha phải tồn tại.
Load dùng weights_only=True, yêu cầu đủ các trường đã lưu, kiểm tra số liệu,
schema và trọng số strict, giữ dtype và mặc định map về CPU, trả model ở eval.
Không tự điền config bị thiếu bằng giá trị mặc định hoặc tự fit lại transforms.

Feature schema là khai báo của nguồn dữ liệu: đúng shape/tên chưa chứng minh được
tensor đúng công thức hoặc artifacts được fit trên đúng fold. Các điều kiện đó
vẫn do nguồn dữ liệu và quy trình huấn luyện đảm bảo.

File đủ cho dự báo từ tensor đã chuẩn bị. Chưa bao gồm feature scaler/imputer,
code tính feature, dữ liệu giá, optimizer, RNG hoặc trạng thái source để resume
huấn luyện chính xác. Việc trainer khôi phục AdamW tốt nhất hiện chỉ ở bộ nhớ.

## Kiểm chứng

Test kiểm tra lưu sau optimizer step, khôi phục dự báo/ranks/Top-K chính xác trên
CPU float32/float64, head nhiều lớp, thêm/bỏ head, artifact thiếu hoặc không khớp,
weights thiếu/thừa và version không hỗ trợ. Đã bỏ test migration và test phân biệt
hai format không còn tồn tại; giữ các kiểm tra cần thiết cho format duy nhất.
