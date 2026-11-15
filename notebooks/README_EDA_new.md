# Hướng dẫn đọc notebook EDA chọn horizon

[Mở EDA_new.ipynb](EDA_new.ipynb)

Notebook trả lời một câu hỏi chính. **Với các feature của project, nên ưu tiên T nào để kiểm định?** Phần US/VN chỉ chọn tập dữ liệu có độ phủ phù hợp. Phần còn lại đối chiếu feature ở ngày tín hiệu với kết quả tương lai tại từng T.

Hãy hình dung một mã giả định tên **ALFA**. Sau khi phiên đóng cửa, ta biết ALFA đã tăng bao nhiêu, có biến động mạnh không và có giao dịch nhiều hơn bình thường không. Notebook kiểm tra các đặc điểm đó gắn với kết quả sau bao nhiêu phiên. Những giá trị minh họa về ALFA dưới đây là giả định.

## 01. Đặt cấu hình và nạp feature

**Đầu vào.** Danh sách mã trong [tracked_stocks.jsonc](../configs/tracked_stocks.jsonc), hai file feature Parquet và tham số ở cell đầu.

| Phần code | Tác dụng |
|---|---|
| **CANDIDATE_HORIZONS** | Danh sách T muốn chọn. Mặc định là 5, 10, 20 phiên. Có thể thay bằng danh sách số nguyên từ 2 trở lên, với ít nhất một giá trị và cửa sổ nghiên cứu đủ dài. |
| **REFERENCE_HORIZONS** | Danh sách T đối chiếu, mặc định để trống. Muốn so bộ mới với bộ cũ, đặt bộ mới ở dòng ứng viên và bộ cũ ở dòng này. |
| **HORIZONS** | Lấy hợp hai bộ, loại giá trị lặp và sắp xếp. Vòng lặp, bảng và biểu đồ tự đọc từ danh sách này. |
| **FEATURE_NAMES, RENAME_FEATURES, CORE** | Dùng danh mục của project để đổi tên cột trong bộ nhớ. Notebook trình bày bằng tên dễ đọc và chỉ dùng một biểu diễn của relative momentum 5 phiên theo công thức trùng. |
| **show, note** | Gắn tên cho bảng và trình bày phát hiện cùng hệ quả ở cuối cell. |

Sửa cấu hình rồi chạy **Run All** từ repo hoặc thư mục notebooks. Khi có bộ đối chiếu, bảng cuối báo T được chọn trong ứng viên, trong bộ cũ và trong toàn bộ các T hiển thị. Chạy hai bộ cùng lúc giúp giữ chung mẫu. Nếu chạy tách, T dài nhất khác nhau có thể làm thay đổi các ngày đủ điều kiện.

**Raw hay Parquet?** Với mục tiêu chọn T của project, nên dùng **cả hai**. Parquet chứa đúng các feature và cờ chất lượng do pipeline hiện tại tạo. Raw dùng để audit và đối soát giá tính kết quả tương lai. Raw đủ cho EDA về giá và volume. Nếu muốn tạo lại feature từ raw, cần áp dụng cùng lịch phiên và pipeline xử lý của project. [Tài liệu Feature Pipeline](../docs/FEATURE_PIPELINE.md)

**Ví dụ.** ALFA có *20-session volatility* tính từ các phiên trước tín hiệu. Đổi T sẽ tính lại độ phủ, kết quả tương lai và tương quan của feature này với kết quả mới. Cửa sổ lịch sử của feature giữ theo định nghĩa pipeline để các T được so trên cùng thông tin đầu vào.

## 02. Kiểm tra chất lượng giá

**Đầu vào.** CSV giá gốc, Parquet và lịch phiên mỗi thị trường.

- **finite** nhận diện ô có số hữu hạn. **usable_price** yêu cầu các trường OHLC nhất quán, adjusted close dương và volume dương.
- **read_raw_prices** tìm thư mục có đủ danh sách mã, đọc từng CSV và chuẩn hóa ngày. **flags** đọc cờ xung đột và thiếu phiên.
- **MultiIndex.from_product** tạo lưới ngày × mã. **reindex** đặt dữ liệu lên lưới. Phiên thiếu vẫn có ô để được tính vào mẫu số.
- Bảng audit đếm lỗi theo toàn file. Một dòng có thể thuộc nhiều loại lỗi. Lịch US dùng XNYS. Lịch VN dựa trên các ngày có trong Parquet nên có thể bỏ sót phiên nếu toàn bộ mã đều vắng.

**Đầu ra.** CSV giá VN có 3.315 dòng volume bằng 0. Parquet US có 1.210 cờ xung đột trên toàn file. Những cờ này xác định các ô cần cách ly khi kiểm tra giá.

**Ví dụ.** ALFA mở cửa ở 100, đóng cửa ở 105 nhưng giá cao nhất ghi là 103. Kiểm tra loại dòng đó. Nếu ALFA vắng luôn, ô mã–phiên được giữ và vẫn tính là thiếu.

## 03. Chọn thị trường để so T

**Code.** **intersection** lấy ngày chung của hai lịch. **measure_coverage** lấy số dòng hợp lệ chia cho số ngày chung × số mã cấu hình. Cột đầy đủ yêu cầu cả giá hợp lệ và 14 feature hữu hạn. **idxmax** chọn bên có tỷ lệ cao hơn trong 2020–2022. Bảng thứ hai dùng toàn bộ ngày chung để kiểm tra ảnh hưởng của khoảng thời gian.

**Đầu ra.** Trên 727 ngày chung, tỷ lệ dòng đầy đủ là **86,9% ở US** và **49,5% ở VN**. Nếu dùng toàn bộ các ngày chung, các tỷ lệ là 64,7% và 54,8%. US được chọn làm tập so T vì độ phủ trong giai đoạn nghiên cứu.

**Ví dụ.** ALFA có giá hôm nay nhưng thiếu chuỗi lịch sử để tính drawdown. Dòng đó xuất hiện trong số dòng có giá hợp lệ, nhưng chưa đủ điều kiện vào mẫu so horizon.

## 04. Xây một mẫu mã–phiên cho mọi T

| Phần code | Tác dụng |
|---|---|
| **focal_rows, focal_mask, cohort** | Lấy từ lưới các dòng đủ feature. Mỗi ngày cần ít nhất nửa số mã cấu hình và tối thiểu 10 mã. Giữ các ngày còn đủ thời gian quan sát kết quả của T dài nhất tới ngày khóa dữ liệu. |
| **adjusted_open, source_paths** | Nhân giá Open với Adjusted Close / Close. So các trường giá và volume giữa raw và Parquet trên những dòng quan sát hợp lệ. Khi khớp, dùng raw để phục hồi đường giá tương lai tại các khóa có cờ xung đột và có giá raw hợp lệ. Feature ngày tín hiệu vẫn lấy từ Parquet. |
| **future_outcomes** | Theo Proposal v6, đo T khoảng log return từ adjusted open t+1 đến t+T+1. Tính return bằng tổng và volatility bằng độ lệch chuẩn mẫu nhân căn T. Dịch kết quả về ngày tín hiệu; thiếu open giữa kỳ thì cửa sổ không đủ. |
| **matched_rows** | Lấy giao của cùng mã, cùng ngày, có return và volatility cho mọi T. Kiểm tra lại ngưỡng số mã của từng ngày. |
| **horizon_coverage** | Báo độ phủ riêng từng T trên cùng mẫu số trước khi lấy giao. Bảng có thêm cột chỉ dùng giá Parquet. |

**Đầu ra.** Cấu hình hiện tại có 12.560 quan sát mã–phiên trên cùng 694 ngày US sau khi đối soát giá. Parquet riêng có 673 ngày khớp. So feature và điểm q giữa các T luôn dùng phần giao.

**Ví dụ.** Với T = 5, tín hiệu ALFA xuất hiện sau close ngày t; vào ở open ngày kế và ra ở open phiên thứ sáu sau tín hiệu. Nếu mất một giá open bên trong đoạn đó, không thể tính đủ chuỗi biến động. Loại cặp mã–ngày ấy khỏi mẫu chung nếu bất kỳ T đang xét nào bị thiếu kết quả.

## 05. Đọc bằng chứng feature theo từng T

| Nhóm feature | Cách đọc kết quả |
|---|---|
| Lợi suất, động lượng và xu hướng | Heatmap so return 1/5/20 phiên, khoảng cách đến MA20 và relative momentum 5/20 phiên với q tương lai. Trừ trung vị trong ngày giữ nguyên thứ hạng nên relative momentum không làm nhóm return được tính hai lần. |
| Biến động và rủi ro | Đọc các dòng biến động 20 phiên, drawdown tối đa, biến động phía giảm tương đối và tỷ lệ biến động ngắn/dài tương đối. Ô âm nghĩa là feature cao thường đi cùng thứ hạng q thấp hơn trong ngày. |
| Thanh khoản | Relative volume tham gia điểm chọn T. Log trading value bổ sung quy mô giao dịch. Tần suất return gần 0 tương đối dùng để chẩn đoán độ phủ. |
| Bối cảnh mặt cắt ngang | Positive breadth và return dispersion giống nhau giữa các mã trong ngày. Notebook chia ngày thành nhóm thấp và cao theo trung vị từng biến rồi so tỷ lệ cặp phân biệt được theo T. |

**Code.** **aligned_feature** ghép feature vào cùng ma trận ngày × mã. **profile** chia log return trừ lãi suất phi rủi ro cho mức lớn hơn giữa volatility và sàn. Mặc định lãi suất bằng 0 và sàn là phân vị 5% của volatility ở mỗi T, giới hạn dưới bởi 1e-8. **triu_indices** đếm mỗi cặp mã đúng một lần. Cặp được tính là phân biệt được nếu chênh q ít nhất 0,10. **rank_correlation** tính Spearman theo ngày từ thứ hạng, loại trường hợp thứ hạng hằng. Heatmap lấy trung bình theo ngày để phiên nhiều mã không lấn át.

**Ví dụ.** Nếu ALFA có q = 0,30 và BETA có q = 0,45, cặp được tính vì chênh 0,15. Nếu ALFA có relative volume cao hơn BETA nhưng q thấp hơn, hai thứ hạng đi ngược hướng. Một cặp minh họa cách tính. Màu trong heatmap mới mô tả xu hướng của cả mẫu.

## 06. Chọn horizon và kiểm tra độ nhạy

**Code.** **select** yêu cầu T đạt tối thiểu 90% độ phủ và số ngày của ứng viên tốt nhất theo từng chỉ số, có độ phân tán q dương, đủ ngày ở ít nhất hai năm và đủ ngày trong từng nhóm bối cảnh. Lấy mức phân biệt cặp thấp nhất qua các năm và nhóm bối cảnh. Giữ các T cách tốt nhất tối đa 5 điểm phần trăm.

Một feature được ghi điểm ổn định nếu dấu tương quan theo năm giữ nguyên. Điểm bằng độ lớn nhỏ nhất qua các năm đủ dữ liệu. Ba nhóm return/xu hướng, rủi ro và relative volume có trọng số ngang nhau. Chọn T ngắn nhất trong các T cách điểm feature tốt nhất tối đa 0,01. Đây là các ngưỡng do EDA quy định. Cell cuối cũng chạy lại với sàn biến động P2/P10 và giá chỉ từ Parquet.

**Đầu ra.** Cấu hình hiện tại ưu tiên **T = 5 phiên**. Các mối liên hệ feature–q trong mẫu yếu, nên cần đọc điểm ổn định cạnh độ phủ và khả năng phân biệt kết quả. Kết quả hỗ trợ thứ tự thử nghiệm. Validation theo thời gian mới đánh giá được sức dự báo ngoài mẫu.

**Ví dụ.** Khi hai T có độ phủ, độ tách biệt và điểm feature tương đương, T ngắn hơn cho biết kết quả sớm hơn. Nếu T khác đạt điểm tốt hơn vượt biên dung sai, kết luận có thể đổi khi chạy lại với cùng mẫu so sánh.
