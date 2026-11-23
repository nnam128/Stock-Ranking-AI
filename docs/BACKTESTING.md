# US portfolio backtesting

`stock_ranking.backtesting` mô phỏng danh mục từ ranking **ngoài mẫu**. Module
không huấn luyện model, không fit scaler và không chọn tham số bằng kết quả test.
Nhận trực tiếp `QueryRanking` từ `Predictor.predict()` hoặc bảng xuất bằng
`rankings_to_frame()`. Không cần huấn luyện lại model khi thay phần mô phỏng.

## Quy tắc mặc định

- Chỉ US; vốn đầu 100.000 USD; cho phép số cổ phiếu lẻ để nghiên cứu trọng số.
- Top-10 theo `final_rank`, tối thiểu 20 ứng viên. Mỗi ngày tín hiệu phải xuất
  **toàn bộ** danh sách ứng viên, không chỉ mười mã đầu.
- Sau close phiên `t`, đặt danh mục cho open `t+1`. Giữ năm khoảng open-to-open,
  rồi tái cân bằng ở open `t+6` bằng ranking sau close `t+5`.
- Một danh mục duy nhất, tái cân bằng mỗi năm **phiên**, không chồng vốn hằng ngày.
  Lịch neo tại phiên đầu trong giai đoạn đánh giá. Thiếu ranking ở ngày tín hiệu
  được lên lịch, hoặc không đủ ứng viên: chuyển mục tiêu sang tiền mặt trong chu kỳ đó.
- Chỉ mở chu kỳ có đủ năm khoảng open-to-open trong lịch đánh giá. Thoát danh
  mục ở open cuối chu kỳ cuối; các phiên dư cuối giai đoạn giữ tiền mặt.
- Phí 0,10% trên giá trị giao dịch đã trượt giá; trượt giá 0,05% mỗi chiều:
  mua `adj_open * (1 + slippage)`, bán `adj_open * (1 - slippage)`.
  Phí/slippage là giả định nghiên cứu có thể cấu hình, không phải biểu phí broker.
- Giải mức phân bổ sau phí để không vay tiền. Bán trước mua, chỉ giao dịch phần
  chênh lệch vị thế, kể cả tái cân bằng trọng số của mã vẫn được giữ.
- NAV được định giá tại adjusted close mỗi phiên; tiền mặt hưởng lãi 0.
  `risk_free_annual` chỉ là mốc trừ khi tính Sharpe, không cộng vào tiền mặt.

## Giá, phiên và dữ liệu thiếu

Giá chuẩn hoá có cột `market,date_id,ticker_id,adj_open,adj_close`.
Nếu chưa có `adj_open`, có thể cung cấp `open,close,adj_close` để tính
`adj_open = open * adj_close / close`. Giá phải ở cùng đơn vị điều chỉnh.
Không cộng cổ tức thêm vào danh mục đã dùng chuỗi giá điều chỉnh.
Đây là mô phỏng nghiên cứu theo chính sách điều chỉnh lịch sử của nguồn dữ liệu;
không chứng minh mọi điều chỉnh đã có sẵn point-in-time.

Lịch `sessions` bắt buộc là chuỗi phiên US tăng dần, không trùng, không timezone
và bao gồm cả ngày tín hiệu trước phiên vào đầu tiên. Không tự suy lịch từ những
ngày có giá: một phiên thiếu toàn bộ dữ liệu vẫn phải được giữ. Để chạy baseline
momentum, cung cấp thêm ít nhất 20 phiên giá trước ngày tín hiệu đầu tiên.
Lịch và đơn vị giá do caller xác minh; module không truy cập mạng để tải lịch.

Chọn cổ phiếu từ ranking trước khi xem giá khớp hoặc kết quả tương lai. Không
thay cổ phiếu thiếu giá bằng mã xếp hạng tiếp theo:

- Mua không có adjusted open hợp lệ: không khớp, giữ phần phân bổ đó bằng tiền mặt.
- Cổ phiếu đang giữ không có open: giữ nguyên vị thế, dự trữ vốn đang bị khoá.
  Nếu cần thoát thì thử lại tại open hợp lệ tiếp theo; tiền thu được chờ chu kỳ
  tái cân bằng kế tiếp. Nếu mã trở lại danh mục mục tiêu ở lần tái cân bằng sau,
  yêu cầu thoát cũ được huỷ.
- Thiếu close cho vị thế đang giữ: dùng open hợp lệ hôm đó, hoặc giá định giá
  gần nhất nếu open cũng thiếu; ghi rõ `stale_valuation`. Không dùng giá tương lai.
- Có thể còn vị thế chưa bán được ở cuối kỳ. Kết quả ghi số vị thế cuối và số
  ngày định giá stale; không giả định lệnh đã khớp hoặc giá trị mất về 0.

Vì vậy cần đọc log các lệnh không khớp và ngày stale cùng với chỉ số lợi nhuận.
Chưa có cơ chế lô nguyên, giới hạn khối lượng khớp, settlement, thuế theo broker
hay xử lý sự kiện huỷ niêm yết riêng; không suy các sự kiện này từ việc thiếu giá.

## API Python

```python
from stock_ranking.backtesting import (
    BacktestConfig, BacktestEngine, rankings_to_frame, run_benchmark,
)

# rankings: tuple[QueryRanking, ...] từ model trên các ngày ngoài mẫu.
# us_prices: bảng giá sạch với lịch sử; us_sessions: lịch phiên US đầy đủ.
config = BacktestConfig()  # test 2024-2025; Top-10; horizon 5.
result = BacktestEngine(config).run(rankings, us_prices, us_sessions)
result.save("artifacts/backtests/us/ranking")

rankings_to_frame(rankings).to_csv("artifacts/us_rankings.csv", index=False)
results = run_benchmark(rankings, us_prices, us_sessions, config)
```

`run_benchmark` so sánh model Top-10, momentum 20 phiên Top-10 và equal-weight
toàn bộ ứng viên. Cả ba dùng cùng universe trong ranking, lịch, vốn, ngày tín hiệu
và quy tắc chi phí. Momentum chỉ dùng adjusted close tới ngày tín hiệu, ties
theo ticker; nếu một ứng viên thiếu lịch sử, báo lỗi để không âm thầm thay universe.
Baseline equal-weight có thể giữ nhiều hơn mười mã vì dùng toàn bộ ứng viên.

## Chạy từ terminal

Từ thư mục `Stock-Ranking-AI`, sau khi có các file đầu vào:

```powershell
python src/run_backtest.py --rankings artifacts/us_rankings.csv --prices artifacts/us_prices.parquet --sessions artifacts/us_sessions.csv --config configs/backtest_us.json --strategy all --output-dir artifacts/backtests/us
```

CSV lịch có cột `date_id`; nếu có cột `market`, mọi dòng phải là `US`.
Giá có thể là CSV hoặc Parquet. `--strategy ranking` chỉ chạy danh mục model.
Package đã cài cũng có thể chạy bằng `python -m stock_ranking.backtesting`.

Schema ranking CSV:

```text
market,signal_date,ticker_id,final_rank,horizon,top_k,eligible_count,status
```

Mỗi query `ok` phải có đủ `eligible_count` dòng, thứ hạng liên tục từ 1.
Query `insufficient_candidates` có một dòng metadata với ticker/rank để trống.
`horizon` và `top_k` phải khớp config. Không đưa giá trị target tương lai vào
schema tín hiệu. Module không tự chứng minh checkpoint tạo ranking chỉ học quá khứ;
caller chịu trách nhiệm về fold và provenance ngoài mẫu.

## Chia thời gian

Mặc định đã bàn: train 2020-2022, validation 2023, test 2024-2025.
CLI mặc định chạy khoảng test trong config; `--split validation` hoặc `--split test`
chọn đúng khoảng chuẩn. Chốt model, trọng số fusion, Top-K và giả định chi phí
trên train/validation trước khi báo cáo test.

`make_split_manifest(signal_dates, sessions, horizon_sessions=5)` gán split và
đánh dấu purge nếu ngày cuối target vượt cuối split. Target bắt đầu open `t+1`,
kết thúc open `t+6`. Mẫu có ngày cuối vượt cuối train/validation không được dùng
để fit/chọn model. Helper chỉ kiểm tra ranh giới lịch, chưa kiểm tra giá hoặc
tạo return/volatility target. Lịch sử feature có thể lùi trước đầu split.
`signal_splits.csv` do CLI xuất là bản audit; engine không huấn luyện hay refit.

## Kết quả xuất

Mỗi chiến lược xuất `daily.csv`, `trades.csv`, `positions.csv`, `events.csv` và
`summary.json` chứa cấu hình, ngày đánh giá thực sự, kết quả và chi phí.
CLI xuất thêm `comparison.csv` và `signal_splits.csv`.

Lợi nhuận tài khoản là **simple return từ NAV**, không cộng trực tiếp các
log-return dự báo. CAGR và volatility/Sharpe annualise theo 252 phiên/năm;
volatility dùng `ddof=1`; Sharpe là `null` khi volatility bằng 0 hoặc không đủ
quan sát. Max drawdown là tỷ lệ mất vốn không âm, tính cả vốn ban đầu và toàn
bộ NAV cuối ngày. Đây là drawdown cuối ngày, không đo drawdown intraday.
Turnover là tổng notional tham chiếu cả mua và bán chia NAV trước giao dịch:
đầu tư hết tiền gần 1; thay toàn bộ danh mục gần 2. Không dùng quy ước chia đôi.

Kiểm thử:

```powershell
python -m pytest -q tests/unit/test_portfolio_metrics.py tests/unit/test_backtesting_contracts.py tests/integration/test_backtesting.py
```

Repo hiện chưa kèm giá hoặc ranking ngoài mẫu. Các test dùng số liệu tổng hợp
để xác minh kế toán, lịch và chi phí, không phải kết quả lợi nhuận thực tế.
