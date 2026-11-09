# Cấu hình độ sâu riêng cho từng head

Thay `head_hidden_size` bằng hai trường trong ModelConfig:

```python
head_names = ("return", "log_volatility", "ranking")
head_hidden_sizes = [
    [64, 32],      # Return: fusion_dim -> 64 -> 32 -> 1
    [32],          # Log-volatility: fusion_dim -> 32 -> 1
    [128, 64, 32], # Ranking: fusion_dim -> 128 -> 64 -> 32 -> 1
]
```

Mỗi hàng xác định số lớp và kích thước hidden cho tên tương ứng. Không đưa input
hoặc output vào hàng: input lấy từ fusion_hidden_size, output scalar luôn là 1.
Sau mỗi hidden Linear dùng GELU và dropout theo config chung hiện có. Output
Linear không có activation. Hàng rỗng `[]` tạo head tuyến tính trực tiếp; không
có nghĩa bỏ head. List đầu vào được chuyển thành tuple để tránh bị sửa ngoài ý
muốn sau khi tạo config. Mặc định vẫn là ba hàng `[32]` như cấu hình pilot.

Model dùng ModuleDict theo tên; reorder các tên và hàng tương ứng không làm đổi
danh tính của tham số trong state_dict. Ba property return_head,
log_volatility_head, ranking_head vẫn dùng được nếu head đó còn tồn tại.
Trọng số mỗi head hoàn toàn độc lập, kể cả khi hai hàng có cùng kiến trúc.

## Thêm head và ablation

Thêm một tên và một hàng sẽ đăng ký scalar head mới trong model. Forward trả
qua `outputs.predictions[name]`; head ngoài ba task ban đầu cũng nằm trong
`outputs.auxiliary_outputs`. Các head mới được optimizer nhìn thấy và được lưu
trong checkpoint. Cần bổ sung target/loss/metric phù hợp để học task mới;
MultitaskLoss hiện chỉ triển khai ba nhiệm vụ của proposal, không tự đoán ý nghĩa
của head mới.

Bỏ head bằng cách bỏ tên và hàng tương ứng. Ví dụ ranking-only:

```python
head_names = ("ranking",)
head_hidden_sizes = [[64, 32]]
```

Hai regression loss weights phải bằng 0 và fusion_weight bằng 0. Bỏ ranking head
thì ranking loss weight bằng 0 và fusion_weight bằng 1, cần giữ đủ return và
log-volatility để tính q. Khi không còn LTR, q-only ties dùng ticker. Nếu chỉ bỏ
một regression head mà vẫn giữ ranking thì dùng w=0; thành phần số học còn đủ
được khôi phục để hiển thị, nhưng q/rank_q là None khi thiếu một regression head.

Output head bị bỏ là None, không phát sinh dự báo giả bằng 0; head không tồn tại
trong parameters/state_dict. Các cấu hình loss/inference không tương thích bị
từ chối. Container TargetTransforms hiện vẫn giữ đủ bốn trường để giữ API;
ranking-only không dùng các trường regression khi không còn hai head đó.

## Checkpoint

Model-only và inference checkpoint mới ghi format_version=2 để lưu tên head và
ma trận hidden sizes. Reader vẫn đọc version 1: head_hidden_size cũ được mở rộng
thành ba hàng bằng nhau và tên trọng số cũ được chuyển sang ModuleDict/ModuleList.
Đã kiểm tra bằng model tham chiếu có layout v1 độc lập, giữ nguyên dự báo và ranks
trên CPU cho float32/float64. API constructor mới dùng head_hidden_sizes;
head_hidden_size chỉ được hỗ trợ khi migrate checkpoint cũ.

## Cơ sở lựa chọn

[Ruder 2017](https://arxiv.org/abs/1706.05098) trình bày shared hidden layers cùng
task-specific outputs. [AdaShare NeurIPS 2020](https://papers.nips.cc/paper_files/paper/2020/hash/634841a6831464b64c072c8510c7f35c-Abstract.html)
học chính sách sử dụng layer theo task và đánh giá trên các bài toán thị giác.
Đây là bằng chứng liên quan tới lựa chọn kiến trúc/chia sẻ theo task, không phải
so sánh trực tiếp độ sâu head return/volatility/LTR của đề tài. Những nguồn này
không xác lập một cấu hình head chung hay riêng luôn tối ưu. Ma trận config cho
phép giữ baseline giống nhau và thử biến thể riêng trên validation sau này.

Phần thay đổi này không triển khai runner, feature/data hay xử lý các vấn đề
trainer khác đã nêu trong review. README vẫn để trống.
