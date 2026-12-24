# HƯỚNG DẪN THUYẾT TRÌNH & BẢO VỆ ĐỒ ÁN CUỐI KỲ NLP
## Đề tài: Phân tích Cảm xúc theo Khía cạnh Tiếng Việt (Vietnamese ABSA) trên UIT-ViSFD — Tiếp cận Thuần NLP qua 3 Tầng Kiến trúc

> **Tệp trình chiếu đi kèm:** [`presentation/Vietnamese_ABSA_Presentation.pptx`](./Vietnamese_ABSA_Presentation.pptx) (16 slide, tỷ lệ 16:9 widescreen, font **Montserrat** đồng nhất tiếng Việt)  
> **Ứng dụng Demo Live:** `streamlit run app/streamlit_app.py` (4 tab tương tác trực tiếp)  
> **Báo cáo kỹ thuật gốc:** [`REPORT.md`](../REPORT.md) | **Số liệu chuẩn hóa:** `outputs/metrics/comparison_summary.json`

---

## 1. Chiến lược Phân bổ Thời gian (Timeline 10 phút & 15 phút)

Bảng dưới đây giúp nhóm chủ động điều chỉnh nhịp nói tùy theo quy định thời lượng của hội đồng bảo vệ (gói **10 phút tiêu chuẩn** hoặc gói **15 phút chuyên sâu kèm Demo Live 3 phút**):

| Slide | Nội dung trọng tâm | Gói 10 phút (Nhanh + Demo ngắn) | Mốc tích lũy (10p) | Gói 15 phút (Đầy đủ + Demo 3p) | Mốc tích lũy (15p) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | Trang bìa & 4 Chỉ số KPI tổng quan | 0:25 | 00:25 | 0:30 | 00:30 |
| **2** | Đặt vấn đề, 5 thách thức tiếng Việt & Phát biểu toán học | 0:45 | 01:10 | 0:55 | 01:25 |
| **3** | Bộ dữ liệu UIT-ViSFD & Khám phá Ngôn ngữ học (EDA) | 0:45 | 01:55 | 0:55 | 02:20 |
| **4** | Đường ống Tiền xử lý 7 bước Thuần NLP Tiếng Việt | 0:40 | 02:35 | 0:50 | 03:10 |
| **5** | Tổng quan Kiến trúc 3 Tầng Thuần NLP (No LLM API) | 0:35 | 03:10 | 0:45 | 03:55 |
| **6** | Tầng 1 — Học máy Cổ điển & 5 bước Ablation tiền xử lý | 0:40 | 03:50 | 0:50 | 04:45 |
| **7** | Tầng 2 — BiLSTM + Multi-Head & Aspect-Aware Attention | 0:45 | 04:35 | 1:00 | 05:45 |
| **8** | Tầng 3 — PhoBERT-v2 Multi-Task & Tối ưu GPU MX570 2 GB | 0:55 | 05:30 | 1:10 | 06:55 |
| **9** | Kết quả Thực nghiệm 7 Mô hình & Kiểm định McNemar | 0:55 | 06:25 | 1:10 | 08:05 |
| **10** | Phân tích 10 Khía cạnh (Heatmap) & Ma trận Nhầm lẫn | 0:45 | 07:10 | 0:55 | 09:00 |
| **11** | Nghiên cứu Cắt bỏ (Ablation Study Toàn diện) | 0:40 | 07:50 | 0:50 | 09:50 |
| **12** | Phân tích Lỗi Ngôn ngữ học (12 lát cắt & Case Study thật) | 0:45 | 08:35 | 1:00 | 10:50 |
| **13** | Giải thích Mô hình (XAI — Attention Heatmap thực tế) | 0:30 | 09:05 | 0:40 | 11:30 |
| **14** | Demo Hệ thống Streamlit Live *(chuyển sang màn hình app)* | 0:30 *(ảnh chụp)* | 09:35 | **2:30** *(Live Demo)* | 14:00 |
| **15** | Kiểm thử 55/55 Tests, Kết luận & Hướng phát triển | 0:20 | 09:55 | 0:45 | 14:45 |
| **16** | Cảm ơn & Mời Hội đồng Đặt câu hỏi (Q&A) | 0:05 | **10:00** | 0:15 | **15:00** |

> **Mẹo kiểm soát thời gian:** Nếu hội đồng giới hạn chặt 10 phút, trình bày trực tiếp ảnh chụp thật sắc nét trên **Slide 13 & 14**, rồi mời thầy cô xem Demo Live ngay trong phần Q&A. Nếu có 15 phút, hãy chạy Demo Live 2.5–3 phút tại Slide 14 để tạo điểm nhấn cao trào nhất bài báo cáo.

---

## 2. Kịch bản Lời thoại Chi tiết cho Từng Slide (Slide 1 → Slide 16)

### Slide 1 — Trang bìa (Cover)
- **Mục tiêu:** Tạo ấn tượng chuyên nghiệp, khẳng định phạm vi đề tài **thuần NLP** (không phụ thuộc LLM API) và ghim ngay 4 con số kết quả ấn tượng vào tâm trí hội đồng.
- **Lời thoại mẫu:**
  > *"Kính chào quý Thầy Cô trong Hội đồng chấm đồ án. Hôm nay nhóm em xin trình bày đồ án cuối kỳ môn Xử lý Ngôn ngữ Tự nhiên với đề tài: **Phân tích Cảm xúc theo Khía cạnh Tiếng Việt (Vietnamese ABSA) trên bộ dữ liệu UIT-ViSFD theo hướng tiếp cận Thuần NLP qua 3 tầng kiến trúc**. Hệ thống của nhóm được xây dựng và đánh giá trọn vẹn trên **11,122** bình luận thực tế, so sánh có kiểm soát **7 mô hình**, đạt **84.64% Joint Micro-F1** và vượt qua toàn bộ **55/55 bài kiểm thử tự động**."*
- **Câu chuyển:** *"Để làm rõ lý do vì sao bài toán này cần một thiết kế chuyên sâu cho tiếng Việt, em xin đi vào phần đặt vấn đề."*

### Slide 2 — Đặt vấn đề, 5 Thách thức Tiếng Việt & Phát biểu Toán học
- **Mục tiêu:** Chứng minh phân tích cảm xúc cấp văn bản là không đủ, chỉ rõ 5 đặc thù ngôn ngữ học tiếng Việt và công thức hóa chặt chẽ 3 tác vụ (AD, SP, Joint ABSA).
- **Lời thoại mẫu:**
  > *"Trên các sàn thương mại điện tử như Thế Giới Di Động, khách hàng hiếm khi chỉ khen hoặc chê chung chung. Hãy nhìn vào ví dụ kinh điển: **'Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ'**. Câu này chứa 3 khía cạnh với hai thái cực đối lập. Bài toán ABSA tiếng Việt vì thế phải đối mặt 5 thách thức cốt lõi: ranh giới từ ghép như `màn_hình`, mật độ teencode cực cao, mệnh đề tương phản gây lan truyền cực tính, phủ định kép/thành ngữ, và mất cân bằng lớp kép. Về mặt toán học, từ câu đầu vào $X$, mô hình cần ánh xạ ra đồng thời 10 nhãn thuộc $\{None, Negative, Neutral, Positive\}$ cho 10 khía cạnh chuẩn hóa, đo lường bằng 3 tác vụ liên kết là Phát hiện Khía cạnh (AD), Phân loại Cực tính (SP) và khớp trọn bộ ba Joint ABSA."*
- **Câu chuyển:** *"Những thách thức này không chỉ là lý thuyết — số liệu khám phá bộ dữ liệu UIT-ViSFD ngay sau đây sẽ lượng hóa chúng rất rõ nét."*

### Slide 3 — Bộ dữ liệu UIT-ViSFD & Khám phá Ngôn ngữ học (EDA)
- **Mục tiêu:** Trình bày tính chính danh của dữ liệu (0 leakage) và chỉ ra trực tiếp trên biểu đồ `eda_aspect_polarity_dist.png` các con số định hướng thiết kế mô hình.
- **Lời thoại mẫu:**
  > *"Nhóm sử dụng phiên bản phát hành chính thức của UIT-ViSFD gồm **11,122 đánh giá**, chia chuẩn **7,786 Train / 1,112 Dev / 2,224 Test** và đã kiểm định **0 trùng lặp chuỗi gốc** giữa cả 3 tập. Nhìn vào biểu đồ bên dưới, có 4 phát hiện định hình toàn bộ kiến trúc của chúng em: Thứ nhất, **70.66%** bình luận chứa teencode (`ko`, `k`, `đc`, `sài`, `tgdd`). Thứ hai, **85.21%** bình luận đề cập từ 2 khía cạnh trở lên và tới **24.52%** chứa đồng thời cả Positive lẫn Negative trong cùng một câu — chứng minh nén câu về 1 vector duy nhất sẽ thất bại. Thứ ba, nhãn `Neutral` chỉ chiếm **12.1%** (chênh 4.66 lần so với Positive). Và cực đoan nhất là khía cạnh `STORAGE` ở đáy biểu đồ: chỉ có **132 lượt xuất hiện** (tỷ lệ `None:Active` lên tới **83.26:1**)."*
- **Câu chuyển:** *"Chính vì tỷ lệ 70.66% teencode và đặc thù từ ghép tiếng Việt đó, nhóm xây dựng một đường ống tiền xử lý thuần NLP 7 bước chuyên biệt."*

### Slide 4 — Quy trình Tiền xử lý 7 Bước Thuần NLP Tiếng Việt
- **Mục tiêu:** Làm nổi bật độ sâu kỹ thuật tiếng Việt (không phải `.lower()` sơ sài) và minh họa bằng vết biến đổi thật.
- **Lời thoại mẫu:**
  > *"Đường ống tiền xử lý của nhóm gồm **7 bước độc lập có thể bật/tắt** để phục vụ nghiên cứu cắt bỏ. Em xin nhấn mạnh 3 kỹ thuật tinh chỉnh riêng cho tiếng Việt: (1) Chuẩn hóa dấu thanh kiểu cũ sang mới (`hoà → hòa`, `thuỷ → thủy`) có cơ chế bảo vệ âm đầu `qu-`/`gi-` để không bao giờ làm hỏng từ `quỷ` hay `gì`; (2) Thu gọn ký tự kéo dài chuẩn bộ gõ Telex/VNI như `quáaaaa → quá`, `đẹpppppp → đẹp` nhưng giữ nguyên từ hợp lệ `cứu`, `lưu` và thông số `5000`; (3) Từ điển miền smartphone gồm **247 từ đơn và 93 cụm từ** có ranh giới token chặt chẽ, chuyển `ko`, `đc`, `cam` nhưng bảo toàn tuyệt đối `500k`, `4k`, `5000mAh`. Cuối cùng là tách từ `pyvi` nối gạch dưới `màn_hình`, `điện_thoại` để khớp 100% từ điển fastBPE của PhoBERT-v2."*
- **Câu chuyển:** *"Từ nguồn dữ liệu đã chuẩn hóa này, nhóm thiết kế kiến trúc thực nghiệm tiến hóa qua 3 tầng thuần NLP."*

### Slide 5 — Tổng quan Kiến trúc 3 Tầng Thuần NLP (No LLM API)
- **Mục tiêu:** Cho hội đồng bức tranh toàn cảnh 3 tầng mô hình + tính mở rộng kỹ thuật (`ViT5`, `VLSP-2018`).
- **Lời thoại mẫu:**
  > *"Để đánh giá khoa học sự tiến hóa của biểu diễn ngôn ngữ thuần NLP — hoàn toàn không gọi LLM API thương mại — chúng em thiết kế **3 tầng kiến trúc gồm 7 mô hình có đối chứng**: Tầng 1 là Học máy cổ điển với 48,542 đặc trưng TF-IDF kết hợp từ điển ngôn ngữ học; Tầng 2 là Mạng chuỗi sâu BiLSTM tích hợp Self-Attention và cơ chế chú ý riêng cho từng khía cạnh; và Tầng 3 là Transformer tiếng Việt PhoBERT-v2 đa nhiệm. Bên cạnh đó, mã nguồn còn mở rộng sẵn mô-đun sinh chuỗi **ViT5 Seq2Seq** và bộ chuyển đổi liên miền **VLSP-2018 Adapter** đã qua kiểm thử tự động."*
- **Câu chuyển:** *"Bây giờ em xin đi sâu vào thiết kế và thực nghiệm của từng tầng, bắt đầu từ Tầng 1."*

### Slide 6 — Tầng 1: Học máy Cổ điển & 5 Bước Ablation Tiền xử lý
- **Mục tiêu:** Trình bày thiết kế FeatureUnion 48,542 đặc trưng + 2-Stage Decoupled SVM và nhấn mạnh phát hiện khoa học từ 5 bước Ablation tiền xử lý.
- **Lời thoại mẫu:**
  > *"Ở Tầng 1, chúng em hợp nhất Word TF-IDF `(1,2)`, Char-within-word `(3,5)` bắt lỗi chính tả (`youtobe`, `reamel`) và **36 đặc trưng ngôn ngữ học** (phủ định, tương phản, mật độ từ khóa 10 khía cạnh) tạo thành **48,542 đặc trưng**, chạy trên kiến trúc phân tách **2 Giai đoạn**: phát hiện khía cạnh trước kèm tinh chỉnh ngưỡng riêng trên tập Dev (ví dụ hạ ngưỡng `STORAGE` xuống `0.14`), rồi mới phân loại 3 lớp cực tính cân bằng. Bảng Ablation 5 bước bên phải cho thấy hai phát hiện rất đáng chú ý: chuẩn hóa Teencode đem lại bước nhảy mạnh nhất (**+1.22% Joint Micro-F1**, từ 74.47% lên 75.69%), trong khi tách từ `pyvi` lại giảm nhẹ trên TF-IDF thưa vì làm mất tín hiệu chia sẻ giữa `màn_hình` và `màn`; và tách 2 giai đoạn kéo AD Micro-F1 nhảy vọt lên **87.93%** và nâng mạnh khía cạnh hiếm `STORAGE` thêm **+15.62%**."*
- **Câu chuyển:** *"Dù đạt tốc độ cực nhanh chỉ 3.13 ms/mẫu, TF-IDF vẫn là túi từ nên bất lực trước câu nhiều mệnh đề tương phản. Đó là lý do nhóm xây dựng Tầng 2."*

### Slide 7 — Tầng 2: BiLSTM + Multi-Head & Aspect-Aware Attention
- **Mục tiêu:** Giải thích tường minh 10-Query Bahdanau Attention và chứng minh giá trị của nó bằng đối chứng có kiểm soát `bilstm_maxpool`.
- **Lời thoại mẫu:**
  > *"Ở Tầng 2, mỗi từ được biểu diễn bằng nhúng **Gensim FastText 200 chiều** huấn luyện nội miền (độ phủ 100%) ghép với nhánh **Char-CNN đa tỷ lệ** (96 chiều), đi qua **BiLSTM 2 tầng** và **Multi-Head Self-Attention 4 đầu**. Trái tim của kiến trúc là lớp **Aspect-Specific Bahdanau Attention** với **10 vector truy vấn học được $\mathbf{q}_1 \dots \mathbf{q}_{10}$**: mỗi khía cạnh tự tính phân phối chú ý $\boldsymbol{\alpha}_a$ độc lập có tổng bằng 1.0 trên toàn câu, giúp `BATTERY` nhìn vào 'Pin trâu' còn `CAMERA` nhìn riêng vào 'camera chụp đêm quá tệ'. Khi đối chứng cùng backbone với `BiLSTM-MaxPool`, chỉ riêng cơ chế Attention giúp tăng **+1.63% Joint Macro-F1** (77.36% → 78.99%), cứu `STORAGE` tăng **+16.21%** (44.90% → 61.11%) và mở khóa hoàn toàn khả năng giải thích XAI với kích thước gọn nhẹ chỉ **3.99M tham số**."*
- **Câu chuyển:** *"Bước lên Tầng 3, chúng em kết hợp thiết kế 10-Query Attention đó với sức mạnh ngữ nghĩa tiền huấn luyện của PhoBERT-base-v2."*

### Slide 8 — Tầng 3: PhoBERT-v2 Multi-Task & Tối ưu GPU Phổ thông (MX570 2 GB)
- **Mục tiêu:** Làm nổi bật hai đóng góp lớn: (1) Thiết kế kiến trúc đa nhiệm vượt xa PhoBERT Vanilla, (2) Kỹ thuật tối ưu hóa phần cứng thực chiến tăng tốc 4.04× trên GPU laptop 2 GB VRAM.
- **Lời thoại mẫu:**
  > *"Ở Tầng 3, thay vì chỉ dùng vector `[CLS]` đơn thuần, nhóm thiết kế **PhoBERT-v2 Multi-Task**: tổng hợp có trọng số 4 tầng ẩn cuối cùng, trích xuất 10 ngữ cảnh bằng **10-Query Aspect Attention**, nối với `[CLS]` và mean-pool rồi đưa đồng thời qua **3 đầu ra đa nhiệm** (Aspect Detection + Polarity + Joint 4-Class với 5× Multi-Sample Dropout) tối ưu bằng Class-Balanced Focal Loss và hòa trộn xác suất $\alpha = 0.70$ trên Dev. Đặc biệt về kỹ thuật hệ thống, để fine-tune mô hình 137.4M tham số trên GPU laptop **NVIDIA MX570 chỉ có 2 GB VRAM**, chúng em áp dụng đồng bộ *dynamic token-budget length bucketing*, `BF16 AMP`, *fused AdamW* và đóng băng 6 tầng dưới — giúp rút thời gian từ **46.0 xuống 11.4 phút/epoch (nhanh hơn 4.04×)** với VRAM đỉnh chỉ **1,327.5 MB**. Đối chứng trên cùng backbone cho thấy `phobert_multitask` đè bẹp `phobert_vanilla`: **+4.56% Joint Micro-F1**, **+10.69% Joint Macro-F1** và cứu sống `STORAGE` từ **0.00% lên 63.33%**."*
- **Câu chuyển:** *"Xin mời Thầy Cô xem bảng tổng hợp thực nghiệm của cả 7 mô hình và kiểm định ý nghĩa thống kê."*

### Slide 9 — Kết quả Thực nghiệm 7 Mô hình & Kiểm định McNemar
- **Mục tiêu:** Chốt bảng Leaderboard định lượng, nhấn mạnh phát hiện khoa học `BiLSTM+Attn > PhoBERT Vanilla` và xác thực thống kê $p \ll 0.001$.
- **Lời thoại mẫu:**
  > *"Trên tập Test chính thức $N = 2,224$, bức tranh 3 tầng hiện lên rất sắc nét: **Joint Micro-F1** tiến đều từ **75.22%** (T1 `classical_svm`) lên **81.91%** (T2 `bilstm_attention`, +6.69%) và đạt đỉnh **84.64%** ở T3 `phobert_multitask` (+9.42% so với T1; kèm **91.56% AD Micro-F1**, **83.48% Polarity Macro-F1** và **81.85% Joint Macro-F1**); tỷ lệ dự đoán đúng tuyệt đối **cả 10/10 khía cạnh trên cùng 1 bình luận** vượt mốc **50.67%** (tăng gần 18% từ 32.82%). Điểm phát hiện học thuật thú vị nhất trên biểu đồ là mô hình nhỏ **3.99M tham số `bilstm_attention` (81.91%) lại vượt `phobert_vanilla` 135M tham số (80.08%)** với ý nghĩa thống kê $p = 2.39 \times 10^{-4}$ theo kiểm định McNemar. Và tất cả các bước nhảy giữa 3 tầng đại diện đều có $p$-value nhỏ hơn $10^{-13}$ — khẳng định cải thiện là thực chất, không hề do ngẫu nhiên."*
- **Câu chuyển:** *"Đi sâu hơn vào từng khía cạnh và cấu trúc lỗi cực tính, em xin chuyển sang Slide 10."*

### Slide 10 — Phân tích 10 Khía cạnh & Ma trận Nhầm lẫn 4 Lớp
- **Mục tiêu:** Chỉ thẳng vào Heatmap (10/10 #1, cứu `STORAGE`) và Ma trận Nhầm lẫn (giảm −80.9% lỗi đảo cực tính, kéo mạnh lớp `Neutral`).
- **Lời thoại mẫu:**
  > *"Bên trái là bản đồ nhiệt Joint F1 trên từng khía cạnh: hàng cuối cùng của `phobert_multitask` giữ **hạng nhất tuyệt đối ở cả 10/10 khía cạnh**, cao nhất tại `CAMERA` (**89.06%**), `GENERAL` (**87.52%**) và `BATTERY` (**87.05%**). Nhìn sang cột `STORAGE` ngoài cùng bên phải sẽ thấy rõ nhất giá trị của kiến trúc: ô màu vàng sáng `0.0%` là sự sụp đổ hoàn toàn của `phobert_vanilla`, trong khi `bilstm_attention` và `phobert_multitask` kéo vọt lên **61.1%** và **63.3%**. Bên phải là ma trận nhầm lẫn và phân rã lỗi: từ Tầng 1 lên Tầng 3, tổng số lỗi giảm **−37.6%** (2,561 xuống 1,599), đặc biệt lỗi nghiêm trọng nhất là **đảo ngược cực tính `Pos ↔ Neg` giảm tới −80.9%** (từ 351 xuống chỉ còn 67 ô trên tổng 22,240 ô — tức 0.30%), đồng thời F1 lớp khó `Neutral` tăng mạnh **+19.85%** (50.29% → 70.14%)."*
- **Câu chuyển:** *"Để tổng kết đóng góp riêng rẽ của từng thành phần kỹ thuật, em xin trình bày tổng hợp Nghiên cứu Cắt bỏ."*

### Slide 11 — Nghiên cứu Cắt bỏ (Ablation Study Toàn diện)
- **Mục tiêu:** Đúc kết 4 quy luật khoa học cô đọng từ cả hai phía: Tiền xử lý (Panel A) và Kiến trúc sâu (Panel B).
- **Lời thoại mẫu:**
  > *"Biểu đồ cắt bỏ tóm tắt 4 quy luật quan trọng mà thực nghiệm kiểm chứng được: (1) Ở khâu tiền xử lý, chuẩn hóa Teencode tiếng Việt là đòn bẩy số 1 cho mô hình cổ điển (+1.22% F1), còn `pyvi` nên chọn lọc theo từng tầng thay vì áp cứng; (2) Phân tách 2-Stage + ngưỡng Dev cứu mạnh AD F1 và khía cạnh hiếm; (3) Trong mạng sâu, **kiến trúc trích xuất ngữ cảnh theo khía cạnh quan trọng ngang ngửa sức mạnh backbone** (`BiLSTM+Attn` thắng `PhoBERT CLS-only`); và (4) Kết hợp đa nhiệm + Focal Loss + Last-4-Layer + 10-Query Attention trên PhoBERT tạo ra cộng hưởng lớn nhất (+10.69% Joint Macro-F1)."*
- **Câu chuyển:** *"Vậy cụ thể trên ngôn ngữ tự nhiên tiếng Việt, Tầng 3 đã giải quyết được những câu khó nào và còn vướng trần ngôn ngữ học ở đâu?"*

### Slide 12 — Phân tích Lỗi Ngôn ngữ học (12 Lát cắt & Case Study Thực tế)
- **Mục tiêu:** Chứng minh chiều sâu thuần NLP qua 12 lát cắt ngôn ngữ học và 2 ví dụ thật rất đắt giá từ tập Test (`ID=926` & `ID=1110`).
- **Lời thoại mẫu:**
  > *"Nhóm chia tập Test thành **12 lát cắt ngôn ngữ học**. Nhìn trên biểu đồ, lát cắt **'Tương phản + Trái chiều Pos & Neg'** là phép thử khắc nghiệt nhất: Tầng 1 SVM tụt sâu xuống **68.67%**, trong khi Tầng 2 nhảy lên **81.45%** và Tầng 3 đạt **82.23% (+13.56%)**. Tương tự trên câu dài hơn 44 từ, Tầng 3 vượt tới **+12.20%**. Hai ví dụ thật ở dưới minh họa rất sống động: ở **Test ID=926**, thành ngữ phủ định kép **'Nhân viên của tgdd thứ 2 thì k ở đâu thứ nhất'** đánh lừa BiLSTM gán `SER&ACC: Negative` vì thấy chữ `k`, nhưng PhoBERT hiểu đúng đây là lời khen tuyệt đối (đúng 4/4). Hay ở **Test ID=1110**, liên từ ít gặp **'song'** đảo chiều 4 lời khen máy sang 1 lời chê thái độ nhân viên — chỉ duy nhất PhoBERT đúng 5/5. Các lỗi còn lại chủ yếu nằm ở ranh giới mờ như lối nói rào đón *'cũng ổn'*, *'cũng được'* giữa Positive và Neutral."*
- **Câu chuyển:** *"Không chỉ dự đoán đúng, hệ thống của nhóm còn mở được 'hộp đen' để chứng minh vì sao mô hình đưa ra quyết định đó."*

### Slide 13 — Giải thích Mô hình (XAI — Attention Heatmap Thực tế)
- **Mục tiêu:** Trình chiếu ảnh chụp thật từ Tab 2 Streamlit và đọc đúng trọng số Attention định lượng chứng minh không có hiện tượng lan truyền cực tính.
- **Lời thoại mẫu:**
  > *"Đây là ảnh chụp trực tiếp từ Tab 2 của ứng dụng Demo khi nhập câu tương phản **'Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ'**. Có thể thấy hai hệ thống chú ý hoàn toàn không trộn lẫn tín hiệu giữa các mệnh đề: với `BATTERY (Positive)` (BiLSTM **92.1%** / PhoBERT **98.1%**), BiLSTM dồn **94.8%** trọng số vào đúng 2 từ `trâu` (53.9%) và `Pin` (41.0%) — còn cụm camera nhận `0.0%`; với `SCREEN (Positive)` (**95.2%** / **95.8%**), mô hình khóa chặt `màn` + `đẹp` (**79.3%**); còn với `CAMERA (Negative)` (**68.7%** / **76.8%**), BiLSTM tập trung **98.5%** vào cụm `camera chụp đêm quá tệ`, còn PhoBERT dồn **93.4%** vào đúng vế sau liên từ tương phản `nhưng` — trong khi ở Tab 1, mô hình Tầng 1 SVM bị nhiễu và chỉ đoán `CAMERA: Neutral 34.3%`."*
- **Câu chuyển:** *"Và toàn bộ quy trình từ tiền xử lý, so sánh 3 tầng, giải thích XAI đến khám phá lỗi đều được tích hợp trong ứng dụng Demo Streamlit sau đây."*

### Slide 14 — Demo Hệ thống Trực quan (Streamlit Live 3-Tier & Error Explorer)
- **Mục tiêu:** Chuyển cảnh mượt sang trình duyệt Demo Live (gói 15p) hoặc giới thiệu trực tiếp 2 ảnh chụp thật Tab 1 & Tab 4 (gói 10p) kèm bảng độ trễ thực tế.
- **Lời thoại mẫu:**
  > *"Ứng dụng Streamlit tích hợp bộ suy luận hợp nhất `UnifiedABSAPredictor` với 4 tab: so sánh trực tiếp 3 tầng kèm vết tiền xử lý 7 bước ở Tab 1, bản đồ nhiệt XAI ở Tab 2, bảng xếp hạng Plotly tương tác ở Tab 3, và bộ khám phá lỗi theo 12 lát cắt ở Tab 4. Về tốc độ thực tế: SVM đạt **3.13 ms/mẫu**, BiLSTM+Attn **9.37 ms/mẫu** (đạt 96.8% F1 của PhoBERT nhưng nhỏ hơn 34 lần), và PhoBERT Multi-Task **54.81 ms/mẫu** trên GPU MX570. Sau đây em xin phép chuyển sang màn hình Demo trực tiếp trong 2.5 phút."* *(Thực hiện kịch bản Demo mục 3 bên dưới).*
- **Câu chuyển:** *"Quay trở lại bài trình bày, em xin điểm qua chất lượng kiểm thử kỹ thuật và tổng kết đồ án."*

### Slide 15 — Kiểm thử Chất lượng (55/55 Tests), Kết luận & Hướng phát triển
- **Mục tiêu:** Khẳng định tính kỷ luật kỹ thuật phần mềm (55/55 pytest PASS, 39/39 compile OK, 0 leakage) và trình bày 4 đóng góp + 4 hướng mở rộng thực tế.
- **Lời thoại mẫu:**
  > *"Toàn bộ mã nguồn gồm **39 tệp Python** biên dịch sạch không lỗi, vượt qua **55/55 bài kiểm thử tự động** phủ kín tiền xử lý, độ đo toán học, xác thực trọng số Attention, suy luận E2E 3 tầng và giao diện Streamlit HTTP 200 OK. Tóm lại, đồ án đã hoàn thành 4 đóng góp chính: đường ống chuẩn hóa tiếng Việt chuyên biệt, thực nghiệm kiểm soát 7 mô hình qua 3 tầng, kỹ thuật tối ưu PhoBERT nhanh gấp 4.04× trên GPU 2 GB VRAM, và phân tích lỗi + XAI toàn diện. Hướng phát triển sắp tới nhóm đề xuất: fine-tune đầy đủ mô-đun `ViT5-base` trên GPU lớn hơn, tăng cường dữ liệu & Ordinal Loss cho lớp `Neutral`/`STORAGE`, chuyển giao đa miền sang `VLSP-2018`, và chưng cất tri thức từ PhoBERT sang BiLSTM gọn nhẹ cho thiết bị biên."*
- **Câu chuyển:** *"Phần trình bày của nhóm đến đây là kết thúc."*

### Slide 16 — Cảm ơn & Hỏi Đáp (Q&A)
- **Mục tiêu:** Kết thúc gọn gàng, lịch sự, giữ nguyên 3 con số đinh trên màn hình để hội đồng dễ đối chiếu khi đặt câu hỏi.
- **Lời thoại mẫu:**
  > *"Em xin chân thành cảm ơn quý Thầy Cô đã lắng nghe. Với kết quả **84.64% Joint Micro-F1**, giảm **−80.9% lỗi đảo cực tính** và tối ưu tăng tốc **4.04×** trên phần cứng phổ thông, nhóm rất mong nhận được các câu hỏi và góp ý quý báu từ Hội đồng để hoàn thiện hệ thống tốt hơn ạ."*

---

## 3. Kịch bản Chạy Demo Live Streamlit (3 Phút Ấn Tượng Trước Hội Đồng)

### Chuẩn bị TRƯỚC giờ bảo vệ (bắt buộc làm trước 5 phút!)
1. Mở PowerShell tại thư mục gốc `e:\Agent_Staff\vietnamese-absa\`:
   ```powershell
   $env:PYTHONIOENCODING="utf-8"
   .\.venv\Scripts\streamlit.exe run app/streamlit_app.py --server.port 8501 --theme.base light
   ```
2. Mở trình duyệt tại `http://localhost:8501`, **bấm chạy sẵn 1 lần** trên câu mẫu để `@st.cache_resource` nạp sẵn cả 3 checkpoint (`classical_svm`, `bilstm_attention`, `phobert_multitask`) vào RAM/VRAM — đảm bảo khi demo trước thầy cô, tốc độ phản hồi dưới **0.2 giây**!
3. Thu gọn thanh sidebar nếu màn hình máy chiếu nhỏ (`1280×720`) để không gian hiển thị rộng nhất.

### Quy trình Thao tác Live 3 Phút (4 Bước tạo cao trào)
- **Phút 0:00 – 0:55 | Tab 1 (So sánh 3 Tầng + Vết Tiền xử lý):**
  1. Chọn kịch bản dựng sẵn **"Mệnh đề tương phản"** (*"Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ"*) hoặc gõ trực tiếp câu có teencode thầy cô đề xuất (ví dụ: *"Dt pin trau, man dep nhung cam chup dem ko dc net, nv tgdd tu van ok"*).
  2. Mở mục **Vết Tiền xử lý 7 bước** cho hội đồng thấy `ko dc → không được`, `nv tgdd → nhân viên thế giới di động`, `màn hình → màn_hình`.
  3. Chỉ rõ 3 thẻ kết quả đặt cạnh nhau: nhấn mạnh cách Tầng 2 và Tầng 3 tách rạch ròi `BATTERY: Positive`, `SCREEN: Positive`, `CAMERA: Negative` cùng xác suất tự tin và độ trễ mili-giây.
- **Phút 0:55 – 1:45 | Tab 2 (Attention Heatmap — Điểm nhấn XAI):**
  1. Chuyển sang **Tab 2**, chọn câu tương phản vừa chạy.
  2. Chỉ trực tiếp dải màu tô đậm trên từng từ cho 3 khía cạnh `BATTERY`, `SCREEN`, `CAMERA` của BiLSTM+Attn và PhoBERT Multi-Task: chỉ rõ `BATTERY` chỉ tô đậm `Pin` + `trâu`, còn `CAMERA` chỉ tô đậm `camera chụp đêm quá tệ`.
  3. So sánh nhanh với top đặc trưng n-gram TF-IDF của SVM để thấy sự khác biệt giữa tuyến tính toàn cục và chú ý ngữ cảnh.
- **Phút 1:45 – 2:20 | Tab 3 (Benchmark & Ablation tương tác):**
  1. Di chuột lên biểu đồ Plotly để hiển thị tooltip số liệu thực của 7 mô hình (`84.64%` vs `81.91%` vs `75.22%`) và bảng kiểm định McNemar.
- **Phút 2:20 – 3:00 | Tab 4 (Khám phá Lỗi Ngôn ngữ học):**
  1. Chọn bộ lọc lát cắt **"Tương phản + Cảm xúc trái chiều (Pos & Neg)"** (`n=258`).
  2. Chỉ một mẫu thật trên tập Test (như `ID=926` hoặc `ID=1110`) nơi Tầng 1/Tầng 2 sai nhưng Tầng 3 đúng 100%, mời giảng viên nhập thử một câu tự do bất kỳ nếu thầy cô muốn kiểm thử trực tiếp!

### Phương án Dự phòng (Backup Plan Khi Có Sự Cố)
- **Tình huống A — Máy chiếu không đủ độ phân giải hoặc Streamlit khởi động chậm:** Giữ nguyên **Slide 13** (`ui_tab2_attention.png`) và **Slide 14** (`ui_tab1_comparison.png`, `ui_tab4_errors.png`) — tất cả đều là ảnh chụp thật độ phân giải Retina (`2×`) từ chính ứng dụng chạy trên checkpoint thật, không hề là ảnh minh họa giả.
- **Tình huống B — Cổng 8501 bị chiếm:** Chạy ngay `--server.port 8515`.
- **Tình huống C — GPU bận/hết VRAM khi đang chiếu slide:** `UnifiedABSAPredictor` tự động chạy ổn định hoàn toàn trên CPU (~159 ms/mẫu cho PhoBERT, < 10 ms cho BiLSTM/SVM), không bao giờ crash.

---

## 4. Top 12 Câu Hỏi Q&A Hóc Búa Từ Hội Đồng & Câu Trả Lời Chuẩn Xác

### Câu 1: Tại sao nhóm không dùng LLM (GPT-4, Gemini, Qwen) hay Prompting mà lại xây dựng hệ thống thuần NLP 3 tầng?
- **Trả lời chuẩn:**
  > *"Thưa Thầy/Cô, có 4 lý do cốt lõi: (1) Đúng trọng tâm học thuật của môn NLP — hiểu sâu bản chất biểu diễn ngôn ngữ từ đặc trưng thống kê (TF-IDF), mạng chuỗi (BiLSTM+Attention) đến Pre-trained Transformer (PhoBERT) thay vì coi LLM như hộp đen; (2) Hiệu năng triển khai thực tế: mô hình của nhóm chạy hoàn toàn nội bộ (offline), **0 đồng chi phí API**, độ trễ chỉ **3.13 ms (SVM), 9.37 ms (BiLSTM) và 54.81 ms (PhoBERT)** trên GPU laptop 2 GB, nhanh hơn hàng chục đến hàng trăm lần so với gọi LLM; (3) Độ chính xác có kiểm chứng nghiêm ngặt đạt **84.64% Joint Micro-F1** trên 2,224 mẫu Test chuẩn UIT-ViSFD; và (4) Khả năng diễn giải tường minh nhờ phân phối trọng số Attention cấp token ($\sum \alpha_{a,t} = 1.0$) mà các LLM đóng nguồn không cung cấp được."*

### Câu 2: Tại sao ở Tầng 1 (Bảng Ablation), bước tách từ `pyvi` lại làm Joint Micro-F1 giảm −0.83% (75.69% → 74.86%), nhưng nhóm vẫn giữ `pyvi` cho Tầng 2 và Tầng 3?
- **Trả lời chuẩn:**
  > *"Đây là một phát hiện thực nghiệm rất thú vị của nhóm. Ở Tầng 1 dùng TF-IDF tuyến tính trên không gian thưa, khi `pyvi` ghép cứng `màn hình → màn_hình`, mô hình coi `màn_hình` và cách viết tắt `màn` (trong 'màn đẹp') là hai chiều vector hoàn toàn trực giao, làm giảm chia sẻ thống kê — trong khi Word bigram `(1,2)` vốn đã tự bắt được cụm `'màn hình'` rồi. Ngược lại, ở Tầng 3, **PhoBERT-base-v2 được tiền huấn luyện trên văn bản tiếng Việt đã tách từ bằng RDRSegmenter/pyvi** với bộ từ vựng fastBPE chứa trực tiếp các token như `màn_hình`, `điện_thoại`, `nhân_viên`. Do đó, không dùng `pyvi` cho Tầng 1 nhưng bắt buộc dùng `pyvi` cho PhoBERT là quyết định tối ưu dựa trên bằng chứng thực nghiệm chứ không áp dụng máy móc."*

### Câu 3: Tại sao `bilstm_attention` chỉ có 3.99M tham số lại thắng `phobert_vanilla` tới 135M tham số (81.91% vs 80.08% Joint Micro-F1, $p = 2.39 \times 10^{-4}$)?
- **Trả lời chuẩn:**
  > *"Nguyên nhân nằm ở **nút thắt cổ chai biểu diễn (representational bottleneck)** của vector `[CLS]` đơn nhất. EDA của nhóm cho thấy **85.21%** bình luận có từ 2 khía cạnh trở lên và **24.52%** chứa cả khen lẫn chê trong cùng một câu. Khi `phobert_vanilla` ép toàn bộ thông tin 10 khía cạnh vào duy nhất 1 vector 768 chiều `[CLS]` rồi dùng một tầng tuyến tính dự đoán thẳng 40 logits, các tín hiệu trái chiều triệt tiêu nhau và lớp hiếm `STORAGE` (tỷ lệ 83.26:1) bị đè sụp đổ hoàn toàn về **0.00% F1**. Trong khi đó, `bilstm_attention` có **10 vector truy vấn Attention riêng biệt** tách ngữ cảnh cho từng khía cạnh kết hợp Focal Loss và ngưỡng Dev, đạt **61.11%** ở `STORAGE` và **78.99% Joint Macro-F1** (vượt tới **+7.83%** so với `phobert_vanilla` 71.16%)."*

### Câu 4: Cơ chế 10-Query Aspect-Specific Attention hoạt động ra sao và khác gì với Multi-Head Self-Attention thông thường?
- **Trả lời chuẩn:**
  > *"Multi-Head Self-Attention học quan hệ tương tác giữa các từ với nhau trong câu ($T \times T$, ví dụ nối từ phủ định `'không'` với tính từ `'mượt'`). Tuy nhiên nó vẫn cho ra một chuỗi $T$ vector ẩn, chưa biết gom cụm từ nào cho khía cạnh nào. Lớp **10-Query Aspect-Specific Bahdanau Attention** đặt phía sau khởi tạo 10 vector truy vấn học được $\mathbf{q}_1 \dots \mathbf{q}_{10}$ ứng với 10 khía cạnh; mỗi truy vấn $\mathbf{q}_a$ tính điểm chú ý $e_{a,t}$ trên mọi token $t$ và qua `masked softmax` (triệt tiêu padding về 0.0) tạo ra phân phối $\boldsymbol{\alpha}_a$ có tổng bằng đúng **1.0** (`attention_max_sum_error = 0.0`). Nhờ đó sinh ra 10 vector ngữ cảnh tách biệt $\mathbf{c}_1 \dots \mathbf{c}_{10}$ — như trên câu kiểm chứng, `BATTERY` dồn **94.81%** trọng số vào `trâu`+`Pin` và gần như bằng 0 (`< 0.00003`) trên cụm camera."*

### Câu 5: Nhóm làm thế nào để fine-tune PhoBERT-base-v2 (137.44M tham số) trên GPU laptop MX570 chỉ có 2 GB VRAM mà không bị Out-of-Memory?
- **Trả lời chuẩn:**
  > *"Trên GPU MX570 2 GB VRAM, chạy cấu hình mặc định mất tới **46.0 phút/epoch** hoặc tràn VRAM ngay. Nhóm kết hợp 4 kỹ thuật tối ưu hệ thống chuẩn mực: (1) **Dynamic token-budget length bucketing** (`max_tokens_per_batch = 1280`): gom các câu có độ dài gần nhau vào cùng batch, giảm độ dài đệm trung bình từ ~95 xuống chỉ **40.7 token** (vì p50 dữ liệu chỉ là 30 từ); (2) **BF16 Automatic Mixed Precision** (MX570 kiến trúc Ampere sm_86 hỗ trợ gốc BF16); (3) **Fused AdamW** tích hợp nhân CUDA; và (4) **Đóng băng tầng Embedding + 6 tầng Transformer dưới ở FP16**, chỉ mở băng 6 tầng ngữ nghĩa cao nhất + đầu đa nhiệm (**44.96M tham số huấn luyện**). Kết quả rút ngắn thời gian còn **11.4 phút/epoch (nhanh hơn 4.04×)**, VRAM đỉnh chỉ **1,327.5 MB** và vẫn đạt **84.64% Joint Micro-F1**."*

### Câu 6: Sự khác biệt giữa `Polarity Macro-F1 (Gold)`, `Polarity Macro-F1 (E2E)` và `Joint Micro-F1` là gì? Tại sao chọn `Joint Micro-F1` làm thước đo chính?
- **Trả lời chuẩn:**
  > *"Để tránh làm phồng điểm số, nhóm báo cáo minh bạch cả 3 góc nhìn: `Polarity Macro-F1 (Gold)` (**83.48%**) tính trên toàn bộ **6,722** cặp khía cạnh thật của tập Test — nếu mô hình bỏ sót khía cạnh (dự đoán `None`), hệ thống phạt thẳng là sai (FN). `Polarity Macro-F1 (E2E)` (**87.62%**) chỉ đo độ chính xác cảm xúc có điều kiện trên tập giao các khía cạnh đã phát hiện đúng. Còn **Joint Micro-F1 (84.64%)** là thước đo tiêu chuẩn quốc tế của SemEval, VLSP và bài báo gốc UIT-ViSFD: một dự đoán chỉ được tính là True Positive khi khớp đồng thời **cả khía cạnh lẫn cực tính**, nên phạt công bằng cả 3 loại lỗi AD FN, AD FP và sai cực tính. Song hành với đó, nhóm luôn báo cáo **Joint Macro-F1 (81.85%)** để phản ánh trung thực hiệu năng trên khía cạnh đuôi dài như `STORAGE`."*

### Câu 7: Khía cạnh `STORAGE` cực hiếm (1.19%, tỷ lệ 83.26:1, chỉ 27 mẫu Test) đã được giải quyết bằng cách nào?
- **Trả lời chuẩn:**
  > *"Đây là bài toán mất cân bằng cực đoan nhất bộ dữ liệu (chỉ có 91 mẫu dương trong Train, 14 mẫu Dev, 27 mẫu Test). Nhóm giải quyết đồng bộ qua 4 lớp phòng vệ: (1) **Class-Balanced Focal Loss** ($\gamma = 1.0$) giảm trọng số các mẫu `None` dễ đoán để gradient tập trung vào các ca hiếm; (2) **Kiến trúc Đa nhiệm tách đầu AD và Polarity** giúp đầu AD học riêng rẽ dấu hiệu nhận diện khía cạnh (`bộ nhớ`, `dung lượng`, `GB`, `lưu trữ`) không bị trộn với 3 lớp cảm xúc; (3) **Truy vấn Attention riêng $\mathbf{q}_{\text{STORAGE}}$** giữ bộ nhớ đặc trưng độc lập cho khía cạnh này; và (4) **Tinh chỉnh ngưỡng quyết định riêng từng khía cạnh trên tập Dev**. Kết quả là từ mức sụp đổ **0.00%** của `phobert_vanilla`, `classical_svm` đạt **52.46%**, `bilstm_attention` đạt **61.11%** và `phobert_multitask` đạt **63.33%** (AD F1 đạt **76.67%**)."*

### Câu 8: Việc tinh chỉnh ngưỡng (`Dev Threshold Tuning`) và hòa trộn xác suất ($\alpha = 0.70$) có gây rò rỉ dữ liệu (data leakage) vào tập Test không?
- **Trả lời chuẩn:**
  > *"Hoàn toàn không ạ. Nhóm tuân thủ quy trình kiểm soát rò rỉ nghiêm ngặt ở 2 cấp: (1) Cấp dữ liệu: chạy script kiểm định chứng minh trùng lặp chuỗi gốc chính xác giữa `Train–Dev = 0`, `Train–Test = 0`, `Dev–Test = 0`; (2) Cấp siêu tham số: toàn bộ ngưỡng quyết định 10 khía cạnh $\tau_1 \dots \tau_{10}$, hệ số hòa trộn $\alpha_{\text{fuse}} = 0.70$ của PhoBERT, `beta = 0.50` của BiLSTM và chọn epoch tốt nhất (Early Stopping) đều **tối ưu hoàn toàn trên tập Dev ($N = 1,112$)**, sau đó đóng băng 100% các tham số đó vào checkpoint trước khi đánh giá một lần duy nhất trên tập Test ($N = 2,224$). Đặc biệt điểm Test của `phobert_multitask` (**84.64%**) còn cao hơn nhẹ so với Dev (**83.63%**), chứng tỏ mô hình tổng quát hóa rất tốt, không bị quá khớp vào ngưỡng Dev."*

### Câu 9: Tại sao lớp `Neutral` luôn khó nhất (Gold F1 50.29% ở SVM lên 70.14% ở PhoBERT) và lỗi còn lại nằm ở đâu?
- **Trả lời chuẩn:**
  > *"Lớp `Neutral` gặp 3 rào cản ngôn ngữ học tự nhiên: (1) Mất cân bằng dữ liệu — chỉ chiếm **12.1%** tổng nhãn (4,101/33,910), trong đó gần 40% tập trung riêng ở khía cạnh `PRICE` (1,608 mẫu dạng 'trong tầm giá'); (2) Ranh giới chủ quan của lối nói rào đón tiếng Việt (*hedging*) như `'cũng ok'`, `'cũng được'`, `'tạm ổn'` (minh họa ở Test `ID=436`) khiến ngay cả người gán nhãn cũng dễ bất đồng; và (3) Cảm xúc trái chiều ngay bên trong cùng 1 khía cạnh (Test `ID=383`: khen pin trâu nhưng chê không có sạc nhanh → gán Neutral). Nhờ Focal Loss và ngữ cảnh sâu, nhóm đã kéo `Neutral` Gold F1 tăng tới **+19.85%** (50.29% → 70.14%), và đề xuất dùng **Ordinal Loss / Earth Mover's Loss** (tận dụng thứ tự tuyến tính `Neg < Neu < Pos`) trong hướng phát triển tiếp theo."*

### Câu 10: Trong bảng McNemar, cặp `bilstm_maxpool` vs `bilstm_attention` có $p = 1.000$ ở cấp ô, vậy thêm Attention vào BiLSTM có thực sự cần thiết không?
- **Trả lời chuẩn:**
  > *"Đây là một điểm cần phân tích tinh tế: trên toàn bộ 22,240 ô (trong đó tới 70% là lớp `None`), hai mô hình có số ô thắng-thua cân bằng (`n10 = 532`, `n01 = 532`) nên phép kiểm định độ chính xác tổng thể cấp ô cho $p = 1.000$. Tuy nhiên, khi đi sâu vào các độ đo chuyên biệt cho ABSA mất cân bằng, `bilstm_attention` vượt trội rõ rệt ở 3 phương diện: (1) Nâng **Joint Macro-F1 thêm +1.63%** (77.36% → 78.99%) và cứu khía cạnh hiếm `STORAGE` nhảy vọt **+16.21%** (44.90% → 61.11%); (2) Tăng **Polarity Accuracy +1.12%** (81.88% → 83.00%); và (3) Quan trọng nhất, mở khóa cơ chế **giải thích Attention trực quan trên từng khía cạnh** mà `MaxPool` toàn cục hoàn toàn không có."*

### Câu 11: Nhóm đã triển khai `ViT5Seq2SeqABSA` và `VLSP-2018 Adapter` nhưng chưa huấn luyện full trên tập dữ liệu, vậy giá trị của chúng là gì?
- **Trả lời chuẩn:**
  > *"Nhóm thiết kế đồ án theo chuẩn một framework NLP mở rộng thay vì script chạy một lần. Với `ViT5Seq2SeqABSA`, việc fine-tune đầy đủ mô hình Encoder-Decoder 226M tham số kèm beam-search decoding vượt quá giới hạn phần cứng 2 GB VRAM của MX570 trong khung thời gian thực tế, nhưng nhóm đã xây dựng hoàn chỉnh kiến trúc, bộ tuần tự hóa `serialize_labels` và bộ phân tích cú pháp chống lỗi `parse_seq2seq_output` đã pass **100% kiểm thử round-trip trên 50 vector ngẫu nhiên** trong `tests/test_models.py` — chỉ cần đưa lên GPU $\ge 8$ GB và chạy một lệnh CLI `--model vit5`. Tương tự, `vlsp_adapter.py` chuyển đổi trực tiếp chuẩn nhãn `{ENTITY#ATTRIBUTE, polarity}` của VLSP-2018 (Nhà hàng / Khách sạn) sang cùng schema JSONL, chứng minh toàn bộ đường ống không hề bị bó cứng vào miền điện thoại."*

### Câu 12: Nếu doanh nghiệp (như Thế Giới Di Động) muốn đưa hệ thống này vào vận hành thực tế với hàng triệu bình luận/ngày, nhóm tư vấn chọn tầng nào?
- **Trả lời chuẩn:**
  > *"Tùy vào ngân sách hạ tầng và yêu cầu độ trễ, 3 tầng của nhóm tạo thành một phổ đánh đổi (Pareto frontier) rõ ràng cho doanh nghiệp: (1) **Phân tích BI chạy theo lô (batch analytics) cần độ chính xác tối đa**: chọn **`phobert_multitask`** (**84.64% Joint F1**, giảm −80.9% lỗi đảo cực tính, 54.81 ms/mẫu GPU); (2) **Hệ thống cảnh báo thời gian thực (realtime) hoặc triển khai chi phí thấp trên CPU/Edge**: chọn **`bilstm_attention`** — chỉ **3.99M tham số (~16 MB checkpoint)**, nhỏ hơn **34 lần** PhoBERT, độ trễ chỉ **9.37 ms/mẫu**, nhưng giữ được tới **96.8% năng lực Joint Micro-F1** (81.91%) và vẫn có XAI giải thích cho bộ phận CSKH; (3) **Lọc sơ bộ siêu tốc hàng chục triệu dòng trên CPU thuần**: dùng **`classical_svm`** (**3.13 ms/mẫu**). Về lâu dài, áp dụng **Knowledge Distillation** từ `phobert_multitask` sang `bilstm_attention` là giải pháp sản xuất tối ưu nhất."*

---

## 5. Checklist Kiểm tra Nhanh Trước Khi Lên Bục Bảo Vệ
- [ ] Đã cài đặt font **Montserrat** từ `presentation/fonts/` trên máy tính trình chiếu (nếu đổi sang máy khác ngoài máy phát triển, copy kèm thư mục `presentation/fonts/` hoặc xuất thêm bản PDF dự phòng từ PowerPoint).
- [ ] Mở thử `presentation/Vietnamese_ABSA_Presentation.pptx` ở chế độ trình chiếu toàn màn hình (`F5`) và lướt nhanh 16 slide kiểm tra dấu tiếng Việt, hình ảnh sắc nét.
- [ ] Khởi động trước ứng dụng Streamlit (`http://localhost:8501`) và chạy ấm sẵn cache 3 mô hình trên câu mẫu tương phản.
- [ ] Đọc lướt phần **Speaker Notes** tích hợp sẵn trong từng slide PowerPoint (chế độ *Presenter View* `Alt + F5`) để không bao giờ quên con số khi thuyết trình.
