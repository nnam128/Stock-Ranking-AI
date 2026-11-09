# Checkpoint đủ artifacts cho inference từ tensor đã chuẩn bị

`save_inference_checkpoint` và `load_inference_checkpoint` lưu/khôi phục model,
target transforms, cấu hình hậu xử lý và manifest trong cùng một file. README
vẫn để trống. Feature engineering, fit artifacts và đọc dữ liệu vẫn thuộc phần
bàn giao cho teammate.
Các checkpoint mới cho head cấu hình riêng dùng version 2 và đọc được version 1;
xem [configurable heads](006_configurable_heads.md).

## Nội dung file và kiểm tra khi đọc

Format có `checkpoint_type = stock_ranking_inference` và `format_version = 1`.
Payload chứa model config, state_dict, TargetTransforms, InferenceConfig và
InferenceManifest, đều là tensor hoặc các cấu trúc Python cơ bản. Không pickle
nguyên model, predictor hoặc dataclass. Reader dùng weights_only=True, mặc định
map về CPU, giữ dtype trọng số và nạp state_dict strict.

Reader yêu cầu đầy đủ và đúng các trường của từng config, kể cả trường có giá
trị mặc định. Ví dụ thiếu fusion_weight không được tự điền 0.5 rồi làm thay đổi
ranking đã công bố. Các trường số được kiểm tra bằng constructor config; trọng
số thiếu/thừa/sai kích thước bị từ chối. Format model-only cũ vẫn giữ nguyên và
không được tự coi là checkpoint inference có đầy đủ transforms.

`InferenceManifest` ghi model_version, data_version, fold_id, horizon khi train
và FeatureSchema. Schema chứa danh sách tên feature có thứ tự cho từng nhánh và
lookback. Tên feature phải duy nhất trong từng nhánh, nhưng có thể trùng giữa hai
nhánh khi dùng cùng một nguồn tín hiệu theo hai cách. Số feature phải khớp model
config; horizon inference phải khớp horizon trong manifest train.

Đây là kiểm tra tính nhất quán khai báo. Manifest không tự chứng minh transforms
được fit trên đúng train fold hoặc tensor chứa đúng feature mà caller khai báo.
Nguồn dữ liệu và quy trình train vẫn phải đảm bảo provenance và as-of.

## Predictor và cách bàn giao

`Predictor(model, postprocessor, manifest)` sở hữu đường dự báo. Sau khi fit,
có thể ghép `trainer.model` với postprocessor đã dùng trong validator, cung cấp
manifest của fold và gọi `save_inference_checkpoint(predictor, path)`.
Thư mục cha phải tồn tại; việc lưu không đổi mode hay device của model.

Sau khi đọc checkpoint:

```python
predictor = load_inference_checkpoint(path)
rankings = predictor.predict(inputs, metadata, feature_schema=input_schema)
```

`predict` so sánh input schema với schema đã lưu, gồm đúng thứ tự feature và
lookback. Cùng số cột nhưng đổi thứ tự cũng bị từ chối. Lịch sử phải có đúng L;
feature dtype phải khớp dtype model. Hàm tự chuyển tensors và candidate mask về
device model, dùng inference_mode, đặt model ở eval và giữ ở eval sau lời gọi.
Nếu đọc model float64, caller cần chuẩn bị feature tensor float64 tương ứng.

Inputs không cần future targets. Metadata ngày/ticker và risk-free return vẫn
được cung cấp cho từng ngày như trước; candidate mask vẫn tách khỏi context.
Kết quả là QueryRanking với toàn bộ thành phần dự báo và Top-K. Model/data
version có thể đọc từ `predictor.manifest` khi xuất kết quả ở bước sau.

## Giới hạn và kiểm chứng

File này đủ cho neural forward và hậu xử lý từ tensor đúng schema. Chưa chứa
feature scaler/imputer, code tính feature, dữ liệu giá, universe/split manifest,
optimizer, RNG hoặc trạng thái data source để resume huấn luyện chính xác.
Không thay đổi format model-only hay tự fit lại transforms khi đọc checkpoint.

Test dùng model đã qua optimizer step với loss đa nhiệm thực tế trên batch giả
lập. Toàn bộ giá trị dự báo, q, ranks, ticker order và Top-K trước/sau lưu khớp
chính xác trên CPU với float32/float64. Có kiểm tra inference mode, candidate/context
mask, thứ tự feature bị đổi, lookback/dtype sai, artifacts thiếu, horizon/số feature
không khớp, version lạ và việc hai format checkpoint không bị đọc nhầm cho nhau.
