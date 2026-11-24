# Backtest danh mục từ checkpoint

Backtest dùng checkpoint đã train để tạo thứ hạng và mô phỏng dòng tiền danh mục.
Không gọi optimizer hoặc dùng lợi nhuận tương lai để chọn cổ phiếu. Đây là bước
đánh giá chiến lược; NDCG/IC và Sharpe danh mục đo các mục tiêu khác nhau.

## Các phần đã bổ sung

- `backtesting/contracts.py`: vốn, Top-K, kỳ giữ H, chu kỳ tái cân bằng R,
  phí, slippage, lãi suất tham chiếu và cách kết thúc kỳ đánh giá.
- `backtesting/engine.py`: sổ tiền mặt, cổ phiếu, lệnh thực khớp và các nhóm vị thế.
- `backtesting/metrics.py`: lợi nhuận, CAGR, biến động, Sharpe năm, drawdown,
  chi phí, turnover và tỷ lệ vốn đang đầu tư từ NAV theo phiên.
- `backtesting/experiment.py`: đọc checkpoint và artifacts tiền xử lý của lần train,
  đối chiếu transforms/schema, chạy inference, xuất kết quả và hai đối chứng.
- `scripts/backtest_model.py`: CLI chạy một hoặc nhiều checkpoint, xuất CSV/JSON
  và biểu đồ NAV/drawdown ở PNG/PDF. Cài dependency bằng `pip install -e '.[backtest]'`.

`PreparedRankingData.prediction_source()` chọn ngày và cổ phiếu theo input mask.
Không dùng `RankingDataset.positions`, ranking mask hoặc label mask vốn phụ thuộc
khả năng tính target tương lai. Vì vậy cuối năm vẫn có tín hiệu dù không đủ H phiên
để tạo nhãn trong cùng split. Chỉ tái dựng train transforms trên đúng ngày train đã
lưu, kiểm tra chúng khớp checkpoint; không fit transforms trên kỳ backtest.

## Thời điểm giao dịch và vốn

Tín hiệu sau phiên t được khớp ở open phiên t+1. Với H=20, vị thế nhập tại
open t+1 được đóng ở open t+21. Ngày tái cân bằng được cố định trước theo R,
bắt đầu từ tín hiệu đầu tiên; không điều chỉnh lịch theo kết quả tương lai.

Top-K được chia đều trọng số khi mở nhóm mới. Nếu R < H, có tối đa ceil(H/R)
nhóm chồng nhau; mỗi nhóm mới bị giới hạn NAV/ceil(H/R) và lượng tiền hiện có.
Không dùng đòn bẩy hoặc cộng các return H phiên thành return theo ngày.
Các nhóm cũ vẫn trôi trọng số theo giá cho đến khi đáo hạn.

Tại cùng một open, cổ phiếu đáo hạn và mục tiêu mới được bù trừ trước khi tính phí.
Ví dụ giữ nguyên một cổ phiếu qua lần tái cân bằng không phát sinh một cặp bán/mua
giả. Phí tính trên giá trị khớp, giá mua cộng slippage và giá bán trừ slippage.
Quy mô mua được giải theo ngân sách sau chi phí, tiền mặt không được âm.
Tiền mặt không sinh lãi; `annual_risk_free_rate` chỉ là mức tham chiếu cho Sharpe.

`terminal_policy="liquidate"` đóng toàn bộ ở open phiên cuối của split, có thể rút
ngắn kỳ giữ cuối cùng. `"complete_horizon"` bỏ lần mở mới không còn đủ H phiên.
Cả hai không nhập vị thế ở phiên cuối. Không mang vị thế qua ranh giới split.

Nếu không có tín hiệu/không đủ ứng viên tại lịch mở mới, không mở nhóm mới.
Cổ phiếu Top-K thiếu giá nhập lệnh giữ phần vốn đó bằng tiền mặt, không thay bằng
cổ phiếu hạng thấp hơn theo khả năng có giá ở tương lai. Nếu thiếu giá của vị thế
đang giữ, dừng với lỗi rõ ràng; chưa có quy tắc xử lý đình chỉ/hủy niêm yết.

## Giá và phạm vi mô phỏng

Giá là `open * adj_close / close`, cùng helper với target. Đây là proxy tổng lợi
nhuận đã điều chỉnh corporate actions, giao dịch số cổ phiếu phân số giả lập.
Không phải sổ cổ phiếu thực với sự kiện tách cổ phiếu/cổ tức và tiền mặt riêng.
Giá lỗi, volume không hợp lệ hoặc cờ dữ liệu lỗi được đánh dấu thiếu giá.
Không lọc ứng viên bằng việc toàn bộ đường giá H phiên sau có đầy đủ hay không.

Chưa mô hình hóa spread thay đổi, giới hạn thanh khoản/khối lượng, market impact,
thuế, vay bán khống hoặc universe theo thời điểm. Universe cố định 20 mã hiện tại
có thể có thiên lệch chọn mẫu/survivorship. Kết quả chỉ phản ánh universe này;
đối chứng không phải một chỉ số thị trường như S&P 500.

Hai đối chứng dùng cùng calendar, vốn và chi phí mỗi chiều:
`equal_weight_universe` giữ toàn bộ universe, tái cân bằng cùng H/R;
`buy_hold_universe` mua đều toàn bộ một lần và bán ở phiên cuối.
Mỗi chiến lược lưu cả NAV gross với chi phí bằng 0 và NAV net với phí cấu hình.
Gross và net được chạy với ngân sách tương ứng, không trừ một khoản phí xấp xỉ
khỏi return cuối kỳ. Turnover dùng tổng giá trị tuyệt đối mua và bán / NAV trước lệnh.

## Chạy lại

Giữ thư mục `data/` bên cạnh checkpoint: config, splits và input transforms của
lần train. Không đổi checkpoint format hoặc sinh checkpoint mới trong backtest.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/backtest_model.py \
  --checkpoint return_only=artifacts/selected/us47-best-trained-ndcg10-final-20261124/best.pt \
  --checkpoint two_head_sharpe=artifacts/modal/us47-improve-custom-20261124T131653Z-592448/sharpe_v010_seed7/best_finetuned.pt \
  --split validation \
  --output artifacts/backtests/us47-validation-2023-new-run
```

Mặc định `configs/backtest/us_top10_h20.json`: vốn 100.000, Top-10, H=20,
R=20, commission 5 bps và slippage 5 bps mỗi chiều, risk-free bằng 0.
Holding period phải khớp horizon checkpoint. Dùng `--config` cho chính sách khác.
Thư mục output phải chưa tồn tại để tránh ghi đè kết quả đã báo cáo.

## Kiểm chứng và lượt validation 2023

Test kiểm tra giá phiên kế tiếp, compounding NAV, chi phí giải tích, bù trừ lệnh,
vốn chồng nhau khi giá biến động, thiếu giá, corporate split và hai chính sách
kết thúc kỳ. Integration test thay toàn bộ nhãn validation bằng dữ liệu thiếu
và xác nhận tín hiệu/NAV không đổi.

Lượt `artifacts/backtests/us47-validation-2023-20261124` có 250 phiên/tín hiệu
input-only; dataset supervised chỉ có 229 query vì phải purge target cuối năm.
Giá đầu kỳ chỉ định giá tiền mặt; nhập lệnh đầu tiên ở open phiên kế tiếp.

| Chiến lược | Return net | Sharpe năm | Max drawdown |
|---|---:|---:|---:|
| Return-only | 55,24% | 2,12 | 14,13% |
| Return + volatility, rank bằng q dự báo | 59,96% | 2,48 | 9,14% |
| Toàn universe, đều trọng số, tái cân bằng | 69,61% | 2,76 | 8,37% |
| Toàn universe, mua và giữ | 71,83% | 2,60 | 10,06% |

Hai head có NDCG@10 khoảng 0,6250, thấp hơn return-only khoảng 0,6402, nhưng
danh mục ở chính sách này có Sharpe và drawdown tốt hơn return-only. Cả hai vẫn
kém đối chứng đều trọng số; lợi nhuận dương chưa chứng minh model tạo alpha.
Checkpoint đã được chọn bằng validation 2023 nên backtest này là exploratory,
không phải bằng chứng out-of-sample mới. Chưa chạy test 2024–2025 hoặc reserve.
README tiếp tục để trống theo yêu cầu.
