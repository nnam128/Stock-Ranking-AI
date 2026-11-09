# Contract backbone theo proposal v6

## Phạm vi và tiến độ

Phần 1 thiết lập package Python, config kiến trúc và abstract class cho model.
Căn cứ là mục 2–5 và phụ lục B của `proposal_stock_ranking_public_v6.docx`
trong thư mục cha của repository. PROJECT_STRUCTURE hiện có vẫn mô tả khung v5;
tài liệu này ghi lại quyết định triển khai theo v6 cho phần backbone. README để
trống theo yêu cầu và chỉ cập nhật sau khi hoàn tất triển khai.

Các phần được tách thành commit để cùng rà soát:

1. Contract tensor, config và abstract class (đã triển khai).
2. GRU dùng chung giữa các mã và Transformer theo snapshot (đã triển khai).
3. LayerNorm từng nhánh, concat + MLP fusion, ba head và model hoàn chỉnh (đã triển khai).
4. Kiểm tra permutation, padding, gradient end-to-end và lưu/nạp state_dict (đã triển khai).

Loss theo proposal được triển khai sau bốn phần backbone, xem
[quy ước loss đa nhiệm](002_multitask_losses.md).

Chưa có model concrete, loss, trainer hoặc suy luận hoàn chỉnh trong phần 1.
Chưa triển khai feature engineering, dataset, nguồn dữ liệu hay target transforms.
Các abstract class hiện có là điểm mở rộng cho các thành phần neural model;
chưa chốt API feature/data trước khi teammate xác định nguồn và manifest.

## Điểm bàn giao cho teammate làm feature và data

`ModelInputs` là đầu ra cần tạo từ query builder, không phụ thuộc pandas hay nguồn
OHLCV cụ thể. B là số ngày tín hiệu trong batch; N là số vị trí mã sau padding.
Một ngày có thể có số mã hợp lệ khác ngày khác. Trong từng query, thứ tự ticker
phải giống nhau giữa hai nhánh, mask, metadata và targets.

| Trường | Shape | Quy ước |
|---|---|---|
| `temporal` | `[B, N, L, F_time]` | Chuỗi từ cũ đến mới; lịch sử hợp lệ có đủ L bước |
| `snapshot` | `[B, N, F_cross]` | Thuộc tính từng mã; context chung có thể broadcast vào cột |
| `valid_mask` | `[B, N]` | Boolean; True là mã có input hợp lệ, False là padding hoặc bị loại |

Các feature tensor dùng cùng floating dtype và device với mask. Các ô thuộc mã
hợp lệ phải hữu hạn. Feature/data pipeline chịu trách nhiệm impute theo thống kê
train hoặc loại mã thiếu lịch sử; MVP chưa hỗ trợ mask từng timestep/feature.
Padding có thể chứa NaN/Inf: encoder phải thay padding trước GRU/projection,
loại invalid keys khỏi attention và mask output. Nhân với 0 không xóa được NaN.

Mỗi query phải có ít nhất một mã hợp lệ để tránh attention trên toàn padding.
Ngưỡng số mã tối thiểu để train ranking/xuất Top-K thuộc pipeline, có thể lớn hơn 1.
Query không đủ điều kiện phải được báo trạng thái ở pipeline trước khi gọi model.

Targets và mask riêng cho return, log-volatility và ranking được giữ bên ngoài
`ModelInputs`. Thiếu target tương lai không loại mã có input hợp lệ khỏi context.
Ticker IDs, signal_date, feature manifest và mapping output do caller lưu; tensor
validator chỉ kiểm tra shape, mask, dtype, device và giá trị, không phát hiện được
hai nhánh bị ghép sai ticker nếu shape vẫn đúng.

## Các abstract class

Các lớp trong `stock_ranking.models` kế thừa `torch.nn.Module` và `ABC`:

| Lớp | Trách nhiệm của implementation |
|---|---|
| `BaseTemporalEncoder` | Nhận temporal + mask, trả `[B,N,D_time]`, công bố `output_dim` |
| `BaseCrossSectionalEncoder` | Nhận snapshot + mask, trả `[B,N,D_cross]`, công bố `output_dim` |
| `BaseFusion` | Ghép hai embedding đúng ticker, trả `[B,N,D_fusion]`, công bố `output_dim` |
| `BasePredictionHead` | Nhận embedding + mask, trả `[B,N,1]`, final layer tuyến tính |
| `BaseRankingModel` | Nhận `ModelInputs`, trả `ModelOutputs`, giữ mapping và mask đầu vào |

Transformer chỉ attention giữa các mã trong cùng query, không dùng positional
encoding hoặc causal mask theo ticker. Với PyTorch, key-padding mask dùng True
để bỏ token nên implementation cần đảo `valid_mask`. Trong eval, hoán vị ticker
ở cả input và mask phải làm outputs hoán vị tương ứng. Không pooling toàn query
thành một dự báo. Fusion chuẩn hóa riêng từng nhánh trước khi concat.

Ba head có tham số độc lập và cùng nhận fusion embedding. `ModelOutputs` gồm
`standardized_return`, `standardized_log_volatility`, `ltr_score` dạng `[B,N,1]`
và `valid_mask`. Output tại vị trí mask False không phải dự báo và không được
hiển thị, đưa vào loss, metric hoặc ranking. Không sigmoid/exp/sort trong model.
Inverse target transforms theo fold, exp log-volatility, tính q và gộp hạng được
thực hiện bên ngoài model, dùng cùng quy tắc giữa validation và inference.

## Config và kiểm tra

`ModelConfig` yêu cầu số feature của hai nhánh; không hardcode 10 hoặc 12 cột,
vì C10 có thể tắt và bộ feature có thể thay đổi. Các mặc định kiến trúc theo v6:
GRU 1 lớp hidden 64; Transformer projection 64, 1 block, 4 heads, FFN 128;
fusion hidden 64; mỗi head hidden 32; dropout 0.1. Activation và vị trí dropout
được ghi ở phần implementation tương ứng bên dưới.

L, h, K, danh sách mã, feature definitions, loss weights và fusion weight không
thuộc config kiến trúc. Lấy L từ shape input; h thuộc định nghĩa target và artifacts.

Chạy kiểm tra từ root repository bằng `python3 -m pytest`. Pytest thêm `src/`
vào import path qua `pyproject.toml`; môi trường hiện tại cần có torch và pytest.
`pyproject.toml` chỉ khai báo dependency cho package model; `requirements.txt`
hiện có vẫn là danh sách dependency của toàn bộ nghiên cứu.

Các validator là kiểm tra boundary có chủ đích, có thể đồng bộ device khi kiểm
tra giá trị. Gọi chúng khi chuẩn bị/kiểm tra batch; không mặc định chạy lặp ở
từng lớp neural. Test phần 1 kiểm tra contract và khả năng subclass tích hợp
với autograd/state_dict; chưa chứng minh backbone concrete hoạt động.

## Phần 2 đã triển khai hai encoder

`TemporalGRUEncoder` trong `models/temporal.py` gộp B và N thành batch chuỗi,
chạy cùng GRU cho mọi mã, rồi lấy hidden state cuối của layer cuối. Dropout áp
dụng lên embedding đầu ra, và giữa các GRU layer nếu cấu hình nhiều hơn một layer.

`CrossSectionalTransformerEncoder` trong `models/cross_sectional.py` chiếu
snapshot về `cross_hidden_size`, rồi chạy các encoder block có GELU và LayerNorm
sau residual. Mỗi block được khởi tạo độc lập. Không có positional encoding,
causal mask hoặc attention giữa các ngày. LayerNorm từng nhánh trước concat
vẫn thuộc fusion ở phần 3.

Hai encoder nhận tensor và mask theo contract; caller phải kiểm tra batch bằng
`ModelInputs.validate(config)` trước khi forward. Không lặp kiểm tra giá trị ở
mỗi lớp. Padding được thay bằng 0 trước GRU/projection; invalid keys bị loại khỏi
attention; embedding ở vị trí mask False được trả về 0 và không có ý nghĩa dự báo.

Test phần 2 kiểm tra shape theo config, permutation trong eval/inference, tách
query, padding NaN/Inf, bỏ/thêm padding, gradient trong train, nhiều layer,
float64, tensor không contiguous và query một mã. Đây là kiểm tra hai encoder;
chưa có fusion, ba head, forward của model tổng hoặc huấn luyện trên dữ liệu thật.

## Phần 3 đã ghép model hoàn chỉnh

`ConcatFusion` trong `models/fusion.py` áp dụng LayerNorm riêng từng nhánh,
concat embedding theo ticker, rồi Linear → GELU → dropout về `fusion_hidden_size`.
`ScalarPredictionHead` trong `models/heads.py` dùng Linear → GELU → dropout →
Linear để trả một số thực không giới hạn cho mỗi mã. Kích thước hidden lấy từ
config, không phụ thuộc số ticker hoặc lookback.

`MultitaskRankingModel` trong `models/multitask.py` tạo hai encoder, fusion và ba
instance head độc lập: `return_head`, `log_volatility_head`, `ranking_head`.
`forward(inputs)` tự gọi `inputs.validate(config)` một lần ở đầu vào, sau đó trả
`ModelOutputs` và giữ nguyên mask/mapping. Vì vậy caller dùng model tổng không
cần gọi validator riêng; caller dùng encoder trực tiếp vẫn phải kiểm tra batch.
Model có thể chạy khi chưa có target tương lai. Các lớp không sửa input tại chỗ.

Fusion và head cũng thay padding trước tính toán và trả 0 ở vị trí invalid;
caller vẫn phải dùng mask để loại các vị trí này. Không inverse-transform,
exp log-volatility, sigmoid, tính q hoặc gộp rank bên trong mạng.

Test phần 3 kiểm tra output của model tổng, permutation, padding NaN/Inf, tính
độc lập của head, gradient từng task tới backbone chung và một optimizer step
với tổng các objective số học giả lập. Objective trong test chỉ kiểm tra autograd;
chưa hiện thực Huber, pairwise LTR, trainer hoặc huấn luyện trên dữ liệu thật.

## Phần 4 đã kiểm tra vòng đời backbone

`save_model_checkpoint(model, path)` trong `models/serialization.py` lưu
`format_version`, config dạng dictionary và `state_dict`. Không pickle nguyên
model Python. Lệnh lưu giữ nguyên mode và device của model; thư mục cha của file
phải tồn tại. Checkpoint phát sinh trong test nằm ở thư mục tạm, không commit.

`load_model_checkpoint(path, map_location="cpu")` tái tạo kiến trúc từ config,
đọc bằng `weights_only=True`, kiểm tra version và nạp trọng số với `strict=True`.
Model được trả về ở eval mode; dtype của trọng số được giữ nguyên. `map_location`
cho phép chọn device khi đọc. Muốn train tiếp thì gọi `train()` và tạo optimizer
mới sau khi nạp. Format này không lưu optimizer, RNG, feature manifest hoặc target
transforms; chưa phải checkpoint đủ để resume một thí nghiệm hay suy luận ra đại
lượng tài chính ở thang gốc. `training/checkpoint.py` trong thiết kế toàn hệ thống
vẫn dành cho việc quản lý đầy đủ các artifacts huấn luyện sau này.

Test kiểm tra lưu/nạp sau một optimizer step với float32 và float64, config,
mask và cả ba output được khôi phục chính xác trên CPU. Có kiểm tra bật lại train
sau load; từ chối version không hỗ trợ, schema thiếu, config sai cấu trúc và trọng
số thiếu/thừa/không khớp kích thước. Model tổng cũng được kiểm tra không phụ thuộc
batch neighbors hoặc vị trí padding khi inference.

Một test overfit dùng 2 query, tổng 6 mã hợp lệ và padding NaN/Inf, tắt dropout,
chạy AdamW 160 bước trên ba mục tiêu số học giả lập khác nhau. MSE từng task phải
giảm xuống dưới 3% ban đầu và dưới 0.005. Test xác nhận khả năng học của backbone,
không đo khả năng tổng quát hóa hay hiệu quả xếp hạng cổ phiếu. MSE cho LTR ở đây
chỉ là objective kiểm tra; loss pairwise theo proposal chưa được triển khai.
