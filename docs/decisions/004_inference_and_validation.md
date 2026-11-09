# Khôi phục dự báo gộp rank và validation NDCG

Phần này triển khai hậu xử lý và metric chọn epoch theo mục 4, 6 và 7 của proposal
v6. Model forward không thay đổi; inference và validation dùng chung
`PredictionPostprocessor`. README tiếp tục để trống.
Checkpoint kèm artifacts và predictor được bổ sung sau bước này, xem
[inference checkpoint](005_inference_checkpoint.md).

## Artifacts và metadata đầu vào

`TargetTransforms` chứa mean và scale cho return/log-volatility đã fit trên train
của fold. Scale phải dương. Phần này chỉ nhận artifacts, không fit thống kê trên
validation hoặc tự chọn rule xử lý target hằng. `InferenceConfig` chứa horizon,
K, volatility floor đã fit trên train và fusion weight, mặc định w = 0.5. Loss
weights vẫn nằm riêng trong `LossConfig`.

`QueryMetadata` cung cấp signal_date, danh sách ticker theo đúng N vị trí tensor
và risk-free log return biết tại ngày tín hiệu, cùng đồng tiền và horizon của
target. Giả định r_f = 0 phải được truyền tường minh. Ticker ở vị trí input-valid
phải có tên và không trùng; padding có thể dùng None. Source chịu trách nhiệm
đúng mapping, ngày dạng chuẩn thống nhất và thông tin as-of; các kiểm tra shape
không chứng minh được nguồn dữ liệu đã tuân thủ các điều kiện này.

## Điểm q và thứ hạng cuối

Khôi phục r = standardized_return × return_scale + return_mean; khôi phục
log(v) bằng thống kê riêng của log-volatility, rồi v = exp(log(v)). Dùng số thực
trên CPU để hậu xử lý; giá trị không hữu hạn hoặc v không dương gây lỗi, không
âm thầm clip dự báo. Điểm q = (r - r_f) / max(v, volatility_floor).

`fuse_ranks` lấy descending average rank của q và LTR score trên cùng tập mã,
rồi Q = w × rank_q + (1-w) × rank_ltr. Sắp Q tăng dần; nếu bằng nhau, ưu tiên
LTR score lớn hơn rồi ticker theo thứ tự chuỗi tăng dần. `final_rank` là vị trí
1-based sau tie-break, không phải average rank của Q.

`PredictionPostprocessor.process(outputs, metadata, candidate_mask=...)` chọn
tập ứng viên bằng giao của candidate mask với input-valid mask. Candidate mask
có thể loại token context khỏi lựa chọn mà không thay đổi attention của model;
mask nhãn tương lai không được truyền làm candidate mask. Nếu không truyền,
mọi mã input-valid đều là ứng viên. Hai bảng hạng luôn dùng cùng tập này.

`QueryRanking` trả tất cả `items` theo final_rank, `top_k_items`, signal_date,
horizon và số ứng viên. Mỗi item chứa return/log-vol/volatility thang gốc, LTR,
q, hai rank, Q, final_rank và cờ q đã dùng floor. Volatility hiển thị vẫn là dự
báo gốc, không bị thay bằng floor. Theo proposal, phải có nhiều hơn K ứng viên;
nếu không, trả status `insufficient_candidates` và items rỗng, không tạo dự báo 0.

## NDCG trên thứ tự đã gộp

`evaluation.ndcg_at_k` nhận thứ tự ticker cuối cùng và relevance thực tế. Gain
tuyến tính, discount 1/log2(rank+1), IDCG từ thứ tự relevance lý tưởng. Metric
tương đương dùng score = -final_rank, đã xử lý ties ở bước hậu xử lý.

Khi một mã thiếu nhãn, metric loại mã đó khỏi phần đánh giá nhưng giữ nguyên thứ
tự tương đối trong bảng hạng đã gộp. Không tính lại hai bảng hạng hay Q trên tập
có nhãn; như vậy dữ liệu tương lai không thay đổi prediction/context hoặc quy
tắc inference. Query có IDCG bằng 0 hoặc không có nhiều hơn K mã có nhãn được bỏ
qua. Relevance sử dụng phải là số nguyên không âm, hữu hạn.

## Validator nối trainer

`RankingValidationBatch` chứa input, relevance, ranking mask, metadata và candidate
mask tùy chọn. Không cần target return/volatility khi chỉ tính ranking metric.
`BaseValidationSource.iter_batches()` phải trả iterable mới mỗi lần đánh giá.
Source giữ toàn bộ query ngày, không chia một ngày ra nhiều batch.

`FinalRankingValidator` yêu cầu model ở eval, chạy trong inference_mode, đưa input
về device của model, gọi cùng postprocessor rồi lấy mean NDCG theo query dùng
được. Từ chối signal_date lặp để tránh đếm query bị chia nhỏ hoặc đếm trùng.
Không có query dùng được thì báo lỗi; kết quả hợp lệ trả `ValidationResult` để
trainer early-stop và chọn epoch. K của validator phải khớp loss như đã kiểm tra
trong trainer. W, floor, transforms được giữ nguyên giữa các epoch.

Chưa có nguồn dữ liệu thực, fit transforms/floor, model/data version manifest,
checkpoint đầy đủ artifacts, CSV/demo hay backtest trong phần này. Model-only
checkpoint trước đó chưa lưu `TargetTransforms` và `InferenceConfig`; caller phải
quản lý và truyền đúng artifacts của fold khi dùng checkpoint.

## Kiểm chứng

Test đối chiếu ví dụ rank fusion trong proposal, inverse transforms, risk-free và
floor, average ranks/ties, w = 0/1, ticker permutation, query thiếu ứng viên và
NDCG tính tay. Integration test kiểm tra cùng hậu xử lý cho inference/validation,
trung bình theo query, missing-label không gây re-fusion, context tách khỏi chọn
ứng viên, ngày lặp và trainer dùng validator concrete rồi khôi phục đúng best
score trên dữ liệu giả lập. Chưa có kết quả đánh giá cổ phiếu thực tế.
