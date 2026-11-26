# Ghi chú kiểm tra bản nháp report

Report viết bằng tiếng Anh theo mẫu hiện có của nhóm. Đây là bản để bạn và
teammate kiểm tra, chưa thay thế bản report cũ và chưa được push.

Bản cập nhật trực quan có 13 hình và 29 bảng, thêm trang **Results at a Glance**, bảng có đánh dấu
đối chứng, đường học theo epoch và các panel so sánh có cùng điều kiện.
Nên bắt đầu ở trang tổng quan rồi đọc chương thí nghiệm theo nhóm:

- **Mục 7.5:** reconstruction loss, supervised Huber loss, validation NDCG/IC
  cho seed7/42. Epoch0 có task head chưa được train, chỉ là diagnostic.
- **Mục 9.5–9.6:** scratch/pretrain, frozen/joint/warmup, LR giảm10 lần,
  seed7/42/99; tách nhóm596 và655 query train.
- **Mục 9.7–9.8:** trọng số loss volatility0,1/0,25/1; return-ranking0/0,1/0,3;
  control/EMA/SWA/tail2 trên cả hai seed và hai năm.
- **Mục 9.9 và10.8:** alpha fusion, tỷ trọng đầu tư theo rank và các policy
  buffer/inverse-volatility/minimum-variance. Các loại trọng số này khác vai trò.

Các mục nên đọc trước:

- **Mục 6–8:** model final có cả GRU và Transformer, một return head; 47 feature,
  L20/H20, seed7, checkpoint epoch10. Chọn epoch bằng q NDCG@10, đầu tư Top-5
  bằng predicted return. Tỷ trọng là 35%;34,67%;17,33%;8,67%;4,33%.
- **Mục 9:** phân biệt sweep/ablation cũ với protocol final. Có bảng đủ 12 tổ hợp
  encoder/head, output fusion, EMA/SWA/tail loss và kết quả thử thêm OHLCV/rank.
  Không gộp các số cao nhất từ những checkpoint hoặc năm khác nhau.
- **Mục 10.2:** cùng giai đoạn liên tục 2024–08/2026, model rank Top-5 +216,50%;
  cùng model chia đều Top-5 +139,76%; chia đều 20 mã và rebalance +98,62%;
  buy-and-hold 20 mã +92,94%. Model hơn equal20 117,88 điểm phần trăm return,
  nhưng drawdown và volatility lớn hơn.
- **Mục 10.4–10.5:** model cao hơn 97,90% random về return ở lịch gốc, nhưng chỉ
  cao hơn 90,90% về Sharpe. Khi dịch lịch thêm 10–15 phiên, return percentile
  giảm còn 59,07% và 53,71%. Không diễn giải tail 2,10% như bằng chứng đã hiệu
  chỉnh mọi lần tìm kiếm model/policy.
  Bổ sung giải thích shift: mỗi lịch lấy dự đoán mới ở một tập ngày khác nhau,
  vẫn giữ H20/R20; Top-5 dự đoán không bảo đảm Top-5 thực tế. Tỷ trọng tập trung
  và lãi kép có thể khuếch đại khác biệt, nhưng chưa tách được đóng góp nhân quả
  của từng yếu tố. Giữ nguyên chiến lược cũ; chưa chạy thử mua hằng ngày.
- **Mục 10.6–10.7:** tách rõ lợi nhuận từng năm của tài khoản đang chạy liên tục
  với việc mở tài khoản mới đầu mỗi năm. Riêng 2025 là +39,73% trong continuous
  account, nhưng +16,14% khi reset đầu năm. Hai cách có holdings/phase khác nhau.
- **Mục 12:** kết luận có điều kiện, không khẳng định chiến lược vượt baseline
  bền vững. Test/reserve đã được xem trước đây; không gọi là holdout mới.

Danh sách 47 feature và config đầy đủ nằm ở Phụ lục A–B. Phụ lục C và
`evidence_manifest.json` cho biết nguồn số liệu; `evidence/` có bản sao CSV/JSON
để đối chiếu. `scripts/prepare_final_report_assets.py` tái tạo bảng/biểu đồ từ
artifacts đã lưu, không train lại model.

Nhóm cần xác nhận tên, thông tin môn học, phân công đóng góp và nội dung khai
báo hỗ trợ AI trước khi nộp. Không tự gán nhiệm vụ của từng thành viên.
