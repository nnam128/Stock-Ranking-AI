# Khung báo cáo P4AI-DS (CO3135) - Group 10

Khung LaTeX cho **Multi-task Learning for Stock Ranking**, môn
**Programming for Artificial Intelligence and Data Science**, giảng viên
**TRẦN HUY**, lớp **CC01**, **CLC_HK261**.

Format được chép trực tiếp từ source [mẫu Prism được cung cấp](https://prism.openai.com/?u=a2be7451-b86c-491f-9e0b-f3b6eee1edc2&pg=1&m=main.tex&ps=1&d=7):
`article` mặc định 10pt, `vntex`, A4, lề 2,5 cm, logo bìa 4,5 cm,
các khoảng cách và cỡ chữ trên bìa, header/footer `ttfamily`, đường kẻ 0,3pt,
bảng thành viên có viền và caption bên dưới, mục lục sâu 4 cấp.
Không thêm font TeX Gyre, màu nền bảng hay chỉnh khoảng cách đoạn.
Logo `assets/hcmut.png` được lấy từ chính source mẫu; không sao chép nội dung
báo cáo môn Software Engineering.

Đề cương bám proposal hiện có tại
`docs/proposal/proposal_stock_ranking_public_v6.docx` và cách chia module
của repo. Đây chỉ là **khung để viết báo cáo**: chưa thêm dữ liệu, công thức
chi tiết, biểu đồ, số đo, kết quả hay phân công giả định. Các dòng
`To be completed` là gợi ý nội dung cần viết. Tên mục dùng tiếng Anh theo mẫu.

## Cấu trúc

```text
reports/latex/
├── main.tex                       # File gốc, thứ tự các phần
├── setup/
│   ├── metadata.tex               # Môn học, GV, lớp, nhóm, đề tài, link LMS
│   ├── preamble.tex               # Packages, fonts, lề, bảng, caption, links
│   ├── commands.tex               # Macro gợi ý viết nội dung
│   ├── page-style.tex             # Header/footer và cấp mục như mẫu gốc
│   └── t5-unicode.tex             # Tương thích Unicode/T5 cho Tectonic
├── frontmatter/
│   ├── cover.tex                  # Bìa và danh sách 5 thành viên
│   ├── members.tex                # MSSV, email, nhóm, khung phân công
│   ├── abstract.tex
│   └── abbreviations.tex
├── sections/                      # Mỗi section một file, chứa các subsection
│   ├── 01-introduction.tex
│   ├── 02-background-and-related-work.tex
│   ├── 03-problem-formulation-and-requirements.tex
│   ├── 04-data-and-preprocessing.tex
│   ├── 05-feature-engineering.tex
│   ├── 06-proposed-model.tex
│   ├── 07-training-and-validation.tex
│   ├── 08-inference-and-rank-fusion.tex
│   ├── 09-experimental-design-and-evaluation.tex
│   ├── 10-portfolio-backtesting.tex
│   ├── 11-software-architecture-and-demo.tex
│   └── 12-discussion-and-conclusion.tex
├── backmatter/references.tex       # Chỗ thêm nguồn thật sau này
├── appendices/
│   ├── a-feature-manifest.tex
│   ├── b-configuration-and-reproducibility.tex
│   ├── c-supplementary-results.tex
│   └── d-contributions-and-provenance.tex
├── assets/hcmut.png
├── Makefile
└── .gitignore                     # Bỏ qua các file biên dịch
```

## Biên dịch

Chạy từ thư mục `reports/latex`:

```bash
make pdf
```

Makefile ưu tiên Tectonic; nếu không có thì dùng `latexmk` với pdfLaTeX.
PDF được ghi ở `build/main.pdf`. Có thể chạy trực tiếp:

```bash
tectonic --keep-logs --outdir build main.tex
# Hoặc nếu dùng TeX Live / MacTeX:
latexmk -pdf -outdir=build main.tex
```

Khi dùng lệnh trực tiếp, tạo thư mục `build` trước nếu chưa có. Lần chạy
Tectonic đầu tiên có thể cần tải các package LaTeX. Dùng `vntex` và font
T5 gốc như mẫu. File `setup/t5-unicode.tex` ánh xạ ký tự tiếng Việt sang
đúng glyph T5 khi chạy Tectonic/XeTeX; không thay font, cỡ chữ hay layout.
pdfLaTeX dùng cơ chế `vntex/inputenc` gốc và bỏ qua ánh xạ này.

## Dùng trong Prism

1. Upload **toàn bộ nội dung** thư mục `reports/latex`, giữ nguyên thư mục con.
2. Chọn `main.tex` làm file gốc; dùng pdfLaTeX như source mẫu.
3. Sửa `setup/metadata.tex` để đổi thông tin báo cáo, và
   `frontmatter/members.tex` để cập nhật thông tin/phân công của nhóm.
4. Viết nội dung trong từng file `sections/*.tex` và `appendices/*.tex`.
   Thay mỗi `\placeholder{...}` bằng nội dung đã kiểm chứng.
5. Thêm hình/bảng thật khi có kết quả. Hai danh mục đã được setup sẵn;
   List of Figures sẽ trống khi chưa có hình được chèn.

Trong file section có thể thêm `\subsubsection{...}` nếu cần. Để tách một
subsection thành file nhỏ hơn, dùng `\input{đường-dẫn-file}` trong section
cha. Không thêm `\documentclass` hay `\begin{document}` trong file con.

Ví dụ chèn hình **sau khi đã có file thật**:

```tex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.9\linewidth]{assets/model-architecture.pdf}
  \caption{Parallel GRU and Transformer architecture}
  \label{fig:model-architecture}
\end{figure}
```

Phân công đang để `To be assigned` để nhóm tự thống nhất.
References chưa thêm nguồn hay citation giả. Các mục thực
nghiệm và backtest chỉ có tiêu đề cùng gợi ý, không tuyên bố pipeline đã
hoàn thành hoặc mô hình đã đạt một mức hiệu quả nào.
