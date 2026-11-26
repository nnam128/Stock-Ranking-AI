# Data loader: 47 feature, 20 cổ phiếu US

Loader nằm trong `src/stock_ranking/data/`, cấu hình tại
[`configs/data/us_47_h5.json`](../configs/data/us_47_h5.json).
Danh sách 20 mã được giữ nguyên, bao gồm SBUX; chỉ `U60` bị loại khỏi đầu vào.
Feature Parquet gốc vẫn giữ toàn bộ 48 cột để phục vụ các thí nghiệm khác.

## Tạo bộ dữ liệu

Sau khi notebook 01 đã tạo feature và panel sạch, chạy từ repo root:

```bash
python scripts/prepare_us47_dataset.py --smoke-test
```

Đầu vào là `data/processed/features/US_features.parquet` và
`data/interim/US_cleaned.parquet`. Loader dùng lịch XNYS, không nén các phiên thiếu,
không tải mạng và không phụ thuộc biến trong kernel notebook.

Đầu ra được gom tại `data/processed/datasets/us_47_h5/`:

| File | Nội dung |
|---|---|
| `targets.parquet` | Return, volatility, log-vol, q, relevance, ngày vào/ra, split và task masks |
| `query_coverage.csv` | Số mã hợp lệ mỗi ngày; trạng thái input, ranh giới nhãn và query dùng được |
| `split_summary.csv` | Số query trước/sau purge và ngày tín hiệu đầu/cuối |
| `splits.json` | Danh sách ngày tín hiệu thực sự thuộc mỗi partition |
| `feature_schema.json` | Thứ tự 10 temporal và 37 snapshot feature; lookback 60 |
| `input_transforms.json` | Nguồn cột, mean/scale chỉ fit từ train; feature hằng và khoảng fit |
| `target_transforms.json` | Mean/scale của return và log-vol trên nhãn train hợp lệ |
| `inference_config.json` | Horizon, K, floor từ train và fusion weight |
| `config.json`, `manifest.json` | Chính sách đã resolve, ticker axis, source hashes và provenance feature |
| `smoke_test.json` | Kết quả kiểm tra một bước forward/backward nếu bật `--smoke-test` |

Smoke test dùng model nhỏ để kiểm tra contract; không phải kết quả thực nghiệm.
Script không huấn luyện đầy đủ hoặc đánh giá holdout test.

## Định nghĩa một mẫu

Một item là một ngày tín hiệu hoàn chỉnh, gồm toàn bộ 20 ticker theo thứ tự alphabet.
Batch 32 query có:

- `temporal`: `[32, 20, 60, 10]`, từ cũ đến mới, kết thúc đúng ngày tín hiệu.
- `snapshot`: `[32, 20, 37]`, chỉ dùng thông tin tại ngày tín hiệu.
- `valid_mask`: `[32, 20]` cho input/attention context.
- Ba target: `[32, 20, 1]`, cùng ticker axis; ba task mask riêng `[32, 20]`.

Không chia nhỏ các ticker của một ngày qua các batch. Batch cuối không bị bỏ.
Train shuffle theo ngày, tái lập bằng seed và epoch; validation/test giữ thứ tự ngày.
`num_workers=0` là mặc định; có thể truyền giá trị khác khi tạo loader.

## Target và purge

Tín hiệu sau close `t`, vào adjusted open `t+1`, ra adjusted open `t+6` với h=5.
Adjusted open được tính bằng `Open × Adj Close / Close` từ panel sạch.

1. Lấy 5 log-return open-to-open liên tiếp; thiếu một open trong đường giá làm
   target tương ứng thiếu, không kéo ngày sau lên thay phiên đã mất.
2. Return là tổng 5 bước; volatility là sample standard deviation (`ddof=1`) nhân
   căn 5; target volatility head là `log(max(volatility, 1e-8))`.
3. Floor là P5 volatility của các nhãn train được giữ sau purge, chặn dưới ở 1e-8.
   Dùng cùng floor này cho mọi partition và postprocessing của model.
4. Pilot dùng risk-free horizon log-return bằng 0. `q = (return - risk_free) /
   max(volatility, floor)`.
5. Trong từng query, `relevance = dense_rank(q tăng dần) - 1`; q bằng nhau nhận
   cùng nhãn, gain tuyến tính. Nhãn không được lấy từ dự báo của model.

Một tín hiệu chỉ được đưa vào supervised loader nếu `label_end_date` không vượt
ngày cuối của chính split. Do đó loại 6 ngày tín hiệu cuối train/validation/test
ở cấu hình này. Cuối file 2026 còn 6 ngày chưa đủ kết quả tương lai.
Thiếu target không làm mất input token hợp lệ; các mask độc lập. Mặc định yêu cầu
đủ 20 input và 20 nhãn, có thể cấu hình ngưỡng khác nhưng phải lớn hơn K để NDCG
của validator hiện tại có ý nghĩa.

Lịch sử của query validation được phép đọc các phiên quá khứ trong train. Đây
là thông tin đã có tại ngày tín hiệu, không phải reset lookback tại ranh giới split.

## Chuẩn hóa chỉ từ train

Các cột C01/C02/C03/C05 chuẩn hóa sẵn trong EDA không được tin dùng trực tiếp.
Loader xây lại chúng từ T01/T02/T03/T04 rồi fit các phép z-score trên train.
Các input còn lại cũng được chuẩn hóa riêng theo cột để cấp cho model.

Khoảng fit là hợp các phiên thực sự xuất hiện trong lịch sử của query train được
giữ lại, giới hạn trong partition train. Không fit trên những ngày tín hiệu đã
purge ở cuối train, validation, test hoặc reserve. Mỗi giá trị hữu hạn được dùng
một lần thay vì đếm lặp một phiên theo số cửa sổ chồng lấn. Feature hằng được
center và dùng scale 1. Không có imputation từ tương lai hoặc tự điền `U60`.

Target transforms chỉ fit trên các task mask của query train được giữ. Thay đổi
feature/giá ở validation hoặc test không được làm thay đổi các fitted artifacts;
điều này có regression test.

Khi dự báo, áp dụng `InputTransforms.from_dict(...)` từ file JSON lên feature gốc
trước khi tạo input window; không chuẩn hóa lại trên ngày mới. Checkpoint hiện tại
lưu target transforms và inference config, còn `input_transforms.json` phải được
giữ cùng checkpoint của đúng fold.

## Sử dụng trong Python

Sau khi cài project (`pip install -e .`) hoặc đặt `PYTHONPATH=src`:

```python
from stock_ranking.data import load_ranking_data

data = load_ranking_data("configs/data/us_47_h5.json")
train_loader = data.loader("train", epoch=1)
batch = next(iter(train_loader))  # TrainingBatch đúng contract trainer hiện tại
print(batch.inputs.temporal.shape)
print(batch.targets.standardized_return.shape)

# Loader có metadata cho đánh giá ranking:
validation_loader = data.loader("validation", validation=True)
```

Kết nối trực tiếp với trainer và validator đã có:

```python
from stock_ranking.models import MultitaskRankingModel
from stock_ranking.losses import LossConfig, MultitaskLoss
from stock_ranking.inference import PredictionPostprocessor
from stock_ranking.training import Trainer, TrainingConfig, FinalRankingValidator

model = MultitaskRankingModel(data.model_config())  # 10 temporal, 37 snapshot
objective = MultitaskLoss(LossConfig(top_k=data.config.top_k))
trainer = Trainer(model, objective, TrainingConfig())
validator = FinalRankingValidator(
    data.validation_source(),
    PredictionPostprocessor(data.target_transforms, data.inference_config),
)
# Chạy khi bắt đầu thí nghiệm huấn luyện:
# result = trainer.fit(data.train_source(), validator)
```

Chỉ gọi `data.validation_source("test")` khi đã khóa các quyết định của model.
Partition `reserve` giữ riêng dữ liệu năm 2026, không tự được dùng trong fit.

## Kết quả kiểm tra dữ liệu hiện tại

| Split | Query input | Query supervised | Ngày tín hiệu đầu | Ngày tín hiệu cuối |
|---|---:|---:|---|---|
| Train 2020–2022 | 676 | 670 | 2020-04-28 | 2022-12-21 |
| Validation 2023 | 250 | 244 | 2023-01-03 | 2023-12-20 |
| Test 2024–2025 | 502 | 496 | 2024-01-02 | 2025-12-22 |
| Reserve 2026 | 166 | 160 | 2026-01-02 | 2026-08-21 |

Đây là số query, không phải số mẫu độc lập thống kê: các cửa sổ lịch sử và target
giữa các ngày có thể chồng lấn. Loader không chứng minh chất lượng dự báo của model.
