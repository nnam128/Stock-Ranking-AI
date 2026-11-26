# Huber Top-5 + soft Spearman và chọn checkpoint theo return NDCG@5

Ngày 25/11/2026. Đã hoàn tất24 lượt train Modal T4, tải72 checkpoint, chạy24
backtest validation lịch sử và20 backtest/benchmark sau2023. Giữ nguyên bản
Huber Top-5 của decision012/013; không ghi đè checkpoint hoặc cấu hình đã chốt.

Plan và code train đã commit `f1dcf37` trước khi chạy:

- `configs/experiments/us47_soft_spearman_2023.json`:12 jobs.
- `configs/experiments/us47_soft_spearman_2022.json`:12 jobs.

Hai lượt khởi động đầu gặp lỗi DNS trước khi chạy jobs; đã thử lại thành công.
Không đổi plan, seed hoặc tham số theo lỗi hạ tầng. Toàn bộ24 jobs chính hoàn tất.

## Giả thuyết và thiết kế

Giữ parallel GRU128×2 + Transformer128×2, concat128, một return head `[64,32]`,
598.017 tham số; dropout0,1; 47 features; lookback20/horizon20. Cùng nguồn SSL
checkpoint fit trong train của từng fold và seed; copy cả encoder, fusion, head
ban đầu để tách thay đổi objective. LR fusion/head3e-4, encoder3e-5, tối đa20 epochs,
patience5. Huber delta1 và trọng số true-return Top-5 bằng2 như bản đã chốt.

Lưới factorial:2 năm2022/2023 ×2 seeds7/42 ×3 hệ số Spearman0/0,01/0,05 ×2
quy tắc chọn checkpoint. Fold2022 train2020–2021 (404 queries), fold2023 train
2020–2022 (655 queries). Không train hoặc chọn epoch bằng2024–2026.

Quy tắc chọn epoch được chạy riêng, có thể tạo thời điểm early-stop khác nhau:

- `q10`: q NDCG@10 như đối chứng cũ.
- `ret5`: return NDCG@5, relevance = dense rank0..19 của realized return trong
  từng ngày. Không đổi nhãn q của các metric báo cáo còn lại.

Mọi so sánh chính dùng `best_finetuned.pt` của epoch>=1. `best.pt` vẫn có thể là
epoch0 theo API cũ và được giữ để audit; không dùng head ngẫu nhiên đó làm kết quả
cải thiện. Checkpoint serializer/format version không thay đổi.

## Soft Spearman cụ thể

`losses/spearman.py` triển khai xấp xỉ thứ hạng bằng sigmoid so sánh từng cặp,
O(N²), vớiN=20. Đây là lựa chọn triển khai của thử nghiệm; **không phải** thuật toán
projection lên permutahedron của fast-soft-sort. Nghiên cứu liên quan về
ranking khả vi: [Blondel et al., ICML2020](https://proceedings.mlr.press/v119/blondel20a.html).

Trong một query, sau khi chọn mask của return giao với input validity:

1. Center predicted standardized returns, chia cho căn mean bình phương cộng1e-6.
   Chuẩn hóa theo query giúp hạn chế việc chỉ phóng đại độ lớn score để làm rank sắc hơn.
2. Soft descending rank = `1 + sum(j != i, sigmoid((z_j-z_i)/temperature))`.
   Temperature cố định1, không search thêm.
3. Target là descending average ranks chính xác của observed standardized return,
   ties nhận rank trung bình. Positive-affine standardization giữ thứ tự return.
4. Center hai rank vectors; loss =1 trừ correlation. Mẫu số predicted-rank norm
   có cộng1e-6 trong căn để gradient hữu hạn khi dự báo bằng nhau.
5. Bỏ query có ít hơn2 nhãn hoặc tất cả target bằng nhau. Mean theo query, không
   để ngày nhiều cổ phiếu chiếm trọng số lớn hơn. Detach target và mọi lựa chọn nhãn.

Objective = `Huber_Top5 + lambda * soft_Spearman_loss`. Không thêm head/tham số
model. Query bị mask có NaN được chọn bỏ trước phép toán; lambda0 không thực hiện
nhánh loss mới. Trainer log riêng `return_spearman_loss`, counts và weighted total.

## Thay đổi contract validation

`RankingValidationBatch` thêm return labels/mask tùy chọn. Default q path giữ như
trước; postprocessor vẫn tạo ranking theo input-only validity, không theo target masks.
Return labels được dùng sau khi ranking đã hình thành để tính metric chọn epoch.

`ValidationResult.final_ndcg` vẫn là q NDCG@native cutoff10. Thêm các trường tùy
chọn `selection_ndcg`, `selection_target`, `selection_top_k`; property `score` dùng
metric lựa chọn thật. FitResult giữ riêng `selection_score` và target/cutoff, không
gắn nhãn sai return NDCG5 thành q NDCG10. Experiment summary ghi cả selection score
và q diagnostics; Modal hiển thị đúng target/cutoff. Default fields giữ các caller cũ.

12 cặp q10/ret5 có training reports **khớp chính xác trên tất cả epochs cùng chạy**.
Khác biệt chọn epoch/early stop không làm đổi gradient trajectory trước khi một
lượt dừng. 4 lượt lambda0/q10 tái lập từng tensor của Huber Top-5 cũ ở cả seed/fold.

## Chọn protocol trước khi xem lại2024+

Plan định trước: chọn tổ hợp lambda/rule có **return NDCG5 trung bình cao nhất**,
mean đều trên4 trường hợp lịch sử (2 seeds ×2 năm), tie-break lambda nhỏ hơn rồiq10.
Không dùng return/Sharpe/backtest hoặc metric2024–2026 để chọn protocol hay seed.
Seed42 là seed triển khai chính định trước; seed7 là sensitivity, không tạo ensemble.

| Lambda | Chọn epoch | Mean return NDCG5 | Mean q NDCG5 | Mean q NDCG10 | Mean full return IC |
|---|---|---:|---:|---:|---:|
| 0 | q10, đối chứng | 0,56618 | 0,55487 | 0,62267 | 0,03888 |
| 0 | ret5 | 0,56458 | 0,54745 | 0,60952 | 0,00765 |
| 0,01 | q10 | 0,57112 | 0,57465 | 0,63608 | 0,06870 |
| 0,01 | ret5 | 0,57280 | 0,55097 | 0,60034 | -0,02569 |
| 0,05 | q10 | 0,55969 | 0,57442 | 0,63386 | 0,04279 |
| **0,05** | **ret5** | **0,58161** | 0,56146 | 0,60590 | -0,02319 |

Đã ghi `protocol_selection.json` trước khi tính bất kỳ backtest2024+ trong lượt
này. Cấu hình được chọn: `sp005_ret5`, **lambda0,05 + chọn bằng return NDCG5**.
Việc đổi cutoff/target đơn thuần không đủ: lambda0/ret5 kém baseline, cònlambda0,05/q10
cũng kém baseline theo primary metric. Không kết luận soft loss đơn lẻ tạo ra mọi
cải thiện của tổ hợp; lưới có đủ đối chứng cho hai thay đổi.

Return NDCG5 của tổ hợp mới tăng ở4/4 trường hợp so với baseline q10. Tuy vậy,
q NDCG10 và full-universe IC trung bình giảm. Loss có tên soft Spearman không
bảo đảm validation/test Spearman sẽ tăng; lựa chọn cuối thực hiện theo NDCG5.

## Backtest lịch sử của protocol đã chọn

Giữ portfolio Top-5 rank d=0,5, cap35%, H=R=20, phí5bps + slippage5bps mỗi chiều,
vốn100.000. Chỉ thay model/epoch từ protocol; không chỉnh policy theo kết quả mới.

| Năm / seed | Epoch cũ → mới | Return cũ | Return mới | Sharpe cũ → mới | DD cũ → mới |
|---|---:|---:|---:|---:|---:|
| 2022 /42 | 1 →1 | -47,69% | -36,95% | -1,36 →-0,97 | 47,95% →37,46% |
| 2022 /7 | 20 →1 | -47,51% | -39,41% | -1,37 →-1,10 | 48,33% →40,06% |
| 2023 /42 | 2 →8 | +154,30% | +145,33% | 2,96 →2,93 | 10,74% →16,03% |
| 2023 /7 | 7 →7 | +120,53% | +127,02% | 2,35 →2,56 | 20,29% →12,56% |

Năm2022 vẫn lỗ lớn. Một số ret5 jobs dừng sớm và chọn best trained epoch1; không
thay patience hoặc hồi sinh thêm epochs sau khi thấy kết quả. Giữ cả initial
best.pt để audit nhưng không dùng epoch0 làm ứng viên tốt hơn.

2023 seed42: return NDCG5 0,61216 →0,62892, q NDCG5 0,57312 →0,60329; q NDCG10
0,65016 →0,63600. Giảm return2023 là kết quả thật, không lấy max2023 để đổi protocol.

## Đánh giá lại giai đoạn2024–08/2026

Giai đoạn này đã được xem trong decision013. Đây là **post-inspection re-evaluation**,
không còn là test hoàn toàn chưa quan sát. Các model của fold2023 được giữ nguyên
qua2024–2026, không cập nhật scaler hoặc weights và không chọn seed theo kết quả này.

Chạy độc lập từng năm, seed42, sau phí:

| Năm | Return cũ | Return mới | Sharpe mới | Max DD mới |
|---|---:|---:|---:|---:|
| 2024 | +12,40% | +22,10% | 0,82 | 26,48% |
| 2025 | +46,05% | +40,14% | 1,04 | 23,49% |
| 01–08/2026 | +20,94% | +51,65% | 1,64 | 25,06% |

Return2025 giảm, DD2025 giảm40,23% →23,49%. DD2026 tăng20,73% →25,06%.
Năm2024 model mới vẫn thua chia đều20 mã (+33,52%). Không gọi là thắng mọi năm
hoặc mọi metric.

Chạy một danh mục **liên tục01/2024–31/08/2026**, giữ vốn/vị thế/phase qua năm,
thanh lý ở cuối toàn khoảng; không nhân các return standalone trong bảng trên:

| Seed / danh mục | Total return | Sharpe | Max DD | Annual volatility |
|---|---:|---:|---:|---:|
| 42 / Huber cũ | +122,51% | 0,975 | 33,20% | 38,63% |
| **42 / sp005_ret5** | **+195,23%** | **1,293** | **31,37%** | **36,83%** |
| 7 / Huber cũ | +147,79% | 1,074 | 30,06% | 38,94% |
| 7 / sp005_ret5 | +167,72% | 1,193 | 28,92% | 36,87% |
| Chia đều20 | +98,62% | 1,337 | 24,40% | 21,05% |

Lịch gốc cho cải thiện cả return, Sharpe và DD trên cả hai seed, nhưng Sharpe của
seed42 vẫn thấp hơn universe. **+195,23% là tổng toàn khoảng gần2,7 năm**, không
phải lợi nhuận riêng năm2023 hoặc một năm.

Ranking của seed42 trong các năm sau không cải thiện tương ứng:

| Năm | Return NDCG5 cũ → mới | Full return IC cũ → mới | q NDCG10 cũ → mới |
|---|---:|---:|---:|
| 2024 | 0,55975 →0,55391 | 0,04983 →-0,02820 | 0,60727 →0,60499 |
| 2025 | 0,60013 →0,55702 | 0,10242 →-0,01340 | 0,63700 →0,59898 |
| 2026 đến08 | 0,54859 →0,54927 | 0,00555 →-0,00803 | 0,62067 →0,60407 |

Chưa có bằng chứng chất lượng xếp hạng toàn universe tổng quát tốt hơn. Return
danh mục không tương đương với NDCG/IC trung bình từng ngày; không dùng return
cao để bỏ qua các metric suy giảm.

## Kiểm tra lịch bổ sung và giới hạn kết luận

Sau khi có kết quả lịch gốc, chạy **post-hoc sensitivity** offsets0/5/10/15 cho
cả2 models ×2 seeds trên khoảng liên tục, tổng16 trường hợp gồm4 lượt lịch gốc.
Đây không phải các thử nghiệm đã định trước; không dùng chúng để đổi protocol,
seed hoặc chọn offset cao nhất. Bắt đầu bằng tiền mặt và chờ đến offset.

- Cấu hình mới chỉ hơn return đối chứng2/4 offsets ở mỗi seed.
- Mean4 lượt seed42: cũ178,02%, mới166,81%, giảm. Offset15 mới78,42%, cũ174,68%.
- Mean4 lượt seed7: cũ142,82%, mới148,20%, tăng nhẹ; offset15 vẫn kém.
- Các mean là trung bình những backtest riêng, không phải return ensemble hoặc CI.

Vì vậy giữ `sp005_ret5` như **ứng viên có kết quả lịch gốc tốt hơn**, chưa tự thay
gói Huber đã khóa. Độ nhạy lịch và IC yếu làm kết luận cải thiện tổng quát còn hạn
chế. Cần kiểm chứng trên dữ liệu/period chưa quan sát khi có thêm dữ liệu, không
tiếp tục dùng2024–2026 rồi gọi là holdout mới.

## Artifacts và audit

- Train2023: `artifacts/modal/us47-improve-custom-20261125T030333Z-126280`.
- Train2022: `artifacts/modal/us47-improve-custom-20261125T030336Z-ed334e`.
- Tổng hợp: `artifacts/analysis/us47-soft-spearman-20261125`.
- `historical_comparison.csv`, `historical_protocol_means.csv`: toàn bộ24 lượt
  và6 protocol, không bỏ kết quả kém. Từng lượt có forecasts input-only đủ250/251
  ngày; ranking metrics chỉ trên229/230 ngày đủ nhãn.
- `later_comparison.csv`:20 lượt gồm4 model/seed ×3 năm +4 lượt liên tục và4
  benchmark universe. Từng model có668 ngày forecasts2024–08/2026, không lọc ngày
  cuối theo nhãn; metric từng năm purge riêng theo label_end_date.
- `later_continuous_annual_attribution.csv`: phân bổ NAV theo năm của run liên tục.
- `checkpoint_inventory.json`:72 file .pt có hash/size và load/finite verified.
- `historical_audit.json`: 4 control khớp bitwise với model cũ; CPU/GPU metric
  sai khác tối đa0,000126. `selection_trajectory_audit.json`:12 cặp trajectory khớp.
- `protocol_selection.json`: lựa chọn lịch sử được ghi trước khi tính backtest sau2023.
- `historically_selected_strategy.zip`: main seed42 và checkpoint sensitivity7,
  frozen preprocessing, histories, experiments, protocol selection và kết quả.
  Seed7 là model riêng, không phải thành viên ensemble trong strategy JSON.
- `phase_checks.csv`, `phase_summary.csv`, NAV/gross/lệnh/vị thế/cohorts/events cho
  các trường hợp; hai PNG so sánh historical ranking và equity/drawdown sau2023.

Main checkpoint seed42, epoch8, SHA256:
`8bd4998c15a09808ea93ba1c02d84c8bd4c4b1ccff15ecc2d6288648e942d6db`.
Sensitivity seed7 epoch7:
`420675548e95469ff42b2d77c26202218b93e0899edefac014fb36568697bd9f`.

ZIP đã giải nén vào thư mục tạm, load cả hai models cùng preprocessing, dự báo lại
test+reserve từ dữ liệu repo và backtest **một lần liên tục** mỗi seed, không dùng
forecasts cache. NAV sai khác tối đa5,82e-11/2,91e-11; `zip_replay_audit.json`.
Đối chứng seed42 sau2023 tái lập NAV của decision013. Tensors không đổi sau inference.

Code report từng gặp lỗi chuyển string sang Path khi ghi metadata cuối; đã sửa và
hoàn tất metadata/plots trên các forecasts, selection và backtest đã lưu, không
train lại, không đổi lựa chọn sau khi xem later results. Manifest ghi rõ bước này.

436 tests pass: gradient finite-difference, masks/NaN, ties/permutation, target
detach, constant-target skip, constant-score gradient, gradient tới hai encoder,
loss reporting, selection target/cutoff riêng với q diagnostics và checkpoint export.
README vẫn0 bytes; thay đổi có sẵn của người dùng không vào commit, chưa push.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m modal run scripts/train_modal.py \
  --job-plan configs/experiments/us47_soft_spearman_2023.json --search-top-k 10 --epochs 20
# Chạy tương tự plan2022; thay group paths dưới đây bằng thư mục mới được tải về.
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/evaluate_soft_spearman.py \
  artifacts/modal/us47-improve-custom-20261125T030333Z-126280 \
  artifacts/modal/us47-improve-custom-20261125T030336Z-ed334e \
  --output artifacts/analysis/new-soft-spearman-comparison
```
