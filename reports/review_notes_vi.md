# Ghi chú cho lần review bản nộp final

Bản final dùng mẫu và thông tin nhóm hiện có; đã bỏ nhãn Review Draft và các
checklist nội bộ khỏi PDF. Ngày chốt model: 25/11/2026; ngày hoàn thiện report:
26/11/2026. Không đổi checkpoint, feature, chiến lược hay kết quả đã chốt.

Các điểm đã rà soát:

- Model: cả GRU và Transformer, một return head, 47 feature, L20/H20,
  seed 7, checkpoint supervised epoch 10; pretraining epoch 18.
- Checkpoint selection: q NDCG@10. Đầu tư: Top-5 theo predicted return;
  rank weights 35/34,67/17,33/8,67/4,33%, H20/R20, phí 5+5 bps mỗi chiều.
- Bảng số liệu được tái tạo từ artifacts. Các số ở abstract, tổng quan,
  kết quả và kết luận khớp với nguồn và được phân biệt theo protocol.
- Sửa thứ tự query count trong feature ablation: năm 2022 là 404 train/230
  validation; năm 2023 là 655/229. Không gộp với nhóm matched-date 596 query.
- Tách continuous annual contribution và annual reset; return-only và
  single-encoder; NDCG metric và portfolio Top-5; native và reference labels.
- Giữ kết quả shift 0/5/10/15 và giới hạn diễn giải; không chạy chiến lược mới.
- Bổ sung 8 tài liệu tham khảo, tổng 12. Sáu tài liệu nối trực tiếp với các
  nhóm feature; hai tài liệu bổ sung stock ranking và NDCG. Tất cả được trích
  dẫn trong nội dung, với DOI/URL và nguồn kiểm chứng.
- Chạy lại bộ kiểm tra phần mềm: 451 test pass. Kiểm tra trích dẫn, số thứ tự,
  nguồn số liệu, biên dịch từ ZIP và bố cục PDF trước khi bàn giao.

Dữ liệu test/reserve đã được xem trong quá trình phát triển, nên bản final
vẫn ghi rõ đây là kết quả exploratory. +216,50% thuộc lịch gốc, không phải
hiệu quả ổn định qua mọi lịch. Không thay đổi nhận định để làm kết quả đẹp hơn.

Bạn có thể bắt đầu ở Results at a Glance, mục 5.2 (nghiên cứu cho feature),
mục 9 (experiment/ablation), mục 10.5 (shift), References và kết luận.
Thông tin tên nhóm và môn học được giữ từ mẫu đã có. Không tự gán phân công
đóng góp cho từng thành viên. Root README vẫn để trống.

Nguồn final đã được đưa trực tiếp vào reports/: latex/, evidence/ và metadata;
không còn các tầng review_20261125 hoặc final_20261126. Các script sinh report
mặc định ghi vào reports/. Cache biên dịch được bỏ qua bởi Git.
