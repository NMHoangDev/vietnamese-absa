# BÁO CÁO ĐỒ ÁN CUỐI KỲ XỬ LÝ NGÔN NGỮ TỰ NHIÊN (NLP)

## PHÂN TÍCH CẢM XÚC THEO KHÍA CẠNH TIẾNG VIỆT (VIETNAMESE ABSA) TRÊN BỘ DỮ LIỆU UIT-ViSFD: TIẾP CẬN THUẦN NLP QUA 3 TẦNG KIẾN TRÚC

---

## Tóm tắt (Abstract)

Phân tích Cảm xúc theo Khía cạnh (*Aspect-Based Sentiment Analysis — ABSA*) cho tiếng Việt trên bình luận thương mại điện tử đặt ra nhiều thách thức ngôn ngữ học sâu sắc: mật độ đa khía cạnh cao với các mệnh đề tương phản mang cảm xúc trái chiều trong cùng một câu, tỷ lệ teencode và tiếng lóng lớn, hiện tượng phủ định kép/thành ngữ, cùng tình trạng mất cân bằng nhãn cực đoan ở lớp trung tính (*Neutral*) và khía cạnh hiếm (*STORAGE*). Đồ án này xây dựng một hệ thống **thuần NLP hoàn chỉnh** (không phụ thuộc LLM API thương mại) trên bộ dữ liệu chuẩn **UIT-ViSFD** gồm **11,122** đánh giá điện thoại thông minh tiếng Việt (10 khía cạnh × 4 nhãn cực tính), đồng thời so sánh có kiểm soát **7 mô hình trải rộng trên 3 tầng kiến trúc**:
1. **Tầng 1 (Học máy Cổ điển Thuần NLP)**: Kết hợp đặc trưng Word TF-IDF `(1,2)`, Character-within-word TF-IDF `(3,5)` và 36 đặc trưng ngôn ngữ học tiếng Việt (tổng **48,542 đặc trưng**) với kiến trúc phân tách 2 giai đoạn (*2-Stage Calibrated LinearSVC* và *Logistic Regression*) kèm tinh chỉnh ngưỡng trên tập Dev.
2. **Tầng 2 (Mạng Chuỗi Sâu — Deep Sequence NLP)**: Khởi tạo nhúng từ miền chuyên biệt *Gensim FastText 200d* kết hợp nhánh *Char-CNN* đa tỷ lệ, bộ mã hóa *BiLSTM 2 tầng*, *Multi-Head Self-Attention* và cơ chế **Aspect-Specific Additive (Bahdanau) Attention** với 10 vector truy vấn khía cạnh học được, được kiểm chứng đối chứng với biến thể `BiLSTM-MaxPool`.
3. **Tầng 3 (Pre-trained Vietnamese Transformer)**: `vinai/phobert-base-v2` nâng cấp với *Last-4-Layer Weighted Pooling*, *10-Query Aspect-Specific Attention Pooling*, kiến trúc đa nhiệm 3 đầu ra (*Aspect Detection + Polarity + Joint 4-Class với 5× Multi-Sample Dropout*) tối ưu cho GPU phổ thông (NVIDIA GeForce MX570 2 GB VRAM, tăng tốc `4.04×` nhờ *dynamic length bucketing* + `BF16` + *fused AdamW*), được đối chứng với biến thể `PhoBERT Vanilla (CLS-only)` và mở rộng mô-đun sinh chuỗi `ViT5Seq2SeqABSA`.

Trên tập kiểm thử chính thức UIT-ViSFD ($N = 2,224$), kết quả cho thấy sự vượt trội rõ rệt và có ý nghĩa thống kê rất cao ($p \ll 0.001$ theo kiểm định McNemar) qua từng tầng: **Joint Micro-F1** tăng từ **75.22%** (`classical_svm`) lên **81.91%** (`bilstm_attention`, $+6.69\%$) và đạt **84.64%** (`phobert_multitask`, $+9.42\%$ so với Tầng 1, $+2.73\%$ so với Tầng 2); **Exact-Match Review Ratio** tăng từ **32.82%** lên **50.67%**; và số lỗi **đảo ngược cực tính nghiêm trọng (`Pos ↔ Neg`) giảm 80.9%** (từ 351 xuống chỉ còn 67 lỗi). Đặc biệt, nghiên cứu cắt bỏ chứng minh thiết kế đa nhiệm + Attention theo khía cạnh giúp `phobert_multitask` vượt `phobert_vanilla` tới **+4.56% Joint Micro-F1**, **+10.69% Joint Macro-F1** và giải cứu hoàn toàn khía cạnh hiếm `STORAGE` từ **0.00%** lên **63.33%** Joint F1.

---

## 1. Đặt vấn đề & Phát biểu Bài toán (Problem Formulation)

### 1.1. Động lực và Thách thức của ABSA Tiếng Việt
Khác với bài toán phân loại cảm xúc cấp văn bản (*Document-level Sentiment Analysis*) chỉ gán một nhãn tổng quát cho toàn bộ bình luận, người dùng trên các sàn thương mại điện tử (như Thế Giới Di Động) thường đánh giá đồng thời nhiều thuộc tính sản phẩm với sắc thái trái ngược trong cùng một câu — ví dụ: *"Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ"*. Việc nén toàn bộ bình luận vào một nhãn duy nhất đánh mất thông tin ra quyết định cho cả nhà sản xuất lẫn người tiêu dùng.

Trong bối cảnh tiếng Việt, bài toán ABSA mang 5 đặc thù ngôn ngữ học cốt lõi:
1. **Ranh giới từ phức (Word Boundary Ambiguity)**: Tiếng Việt là ngôn ngữ đơn lập; các từ ghép như `màn_hình`, `điện_thoại`, `nhân_viên`, `cảm_ứng`, `sạc_nhanh` mang nghĩa hoàn chỉnh khác hẳn từng âm tiết rời.
2. **Mật độ Teencode, viết tắt và biến thể dấu thanh cực cao**: Bình luận thực tế tràn ngập viết tắt (`ko`, `k`, `đc`, `đt`, `tgdd`, `cam`, `nv`, `sài`), kéo dài ký tự (`đẹpppppp`, `quáaaaa`), lỗi dấu thanh cũ/mới (`hoà`/`hòa`, `thuỷ`/`thủy`) và emoji.
3. **Mệnh đề tương phản và lan truyền cực tính (Polarity Bleed)**: Các liên từ tương phản (`nhưng`, `tuy nhiên`, `song`, `cơ mà`, `chỉ tiếc là`) tạo ra cảm xúc trái chiều trên từng mệnh đề; các mô hình Bag-of-Words hoặc global pooling dễ bị trộn lẫn tín hiệu cảm xúc giữa các khía cạnh.
4. **Phạm vi phủ định & thành ngữ tiếng Việt**: Các từ phủ định (`không`, `chưa`, `chẳng`, `k`) có thể đảo nghĩa tính từ đi sau (`không mượt`, `chưa nét`) hoặc nằm trong cấu trúc khen ngợi tu từ/phủ định kép (`khỏi chê`, `thứ 2 thì k ở đâu thứ nhất`).
5. **Mất cân bằng lớp kép (Dual Class Imbalance)**: Lớp `None` áp đảo ở các khía cạnh hiếm (tỷ lệ `None:Active` lên tới **83.26:1** ở `STORAGE`), đồng thời trong các khía cạnh được đề cập, nhãn `Neutral` chỉ chiếm **12.1%** và mang ranh giới ngữ nghĩa mơ hồ với `Positive`/`Negative`.

### 1.2. Phát biểu Toán học Bài toán
Cho một bình luận tiếng Việt đầu vào $X = (w_1, w_2, \dots, w_T)$ và tập cố định $A = 10$ khía cạnh chuẩn hóa:
$$\mathcal{A} = \{\text{BATTERY}, \text{CAMERA}, \text{DESIGN}, \text{FEATURES}, \text{GENERAL}, \text{PERFORMANCE}, \text{PRICE}, \text{SCREEN}, \text{SER\&ACC}, \text{STORAGE}\}$$

Mỗi khía cạnh $a \in \mathcal{A}$ được gán một nhãn $y_a \in \mathcal{Y} = \{0, 1, 2, 3\}$ tương ứng với `{0: None, 1: Negative, 2: Neutral, 3: Positive}`. Bài toán ABSA kết hợp (*Joint Aspect Detection & Sentiment Polarity Classification*) tìm hàm ánh xạ:
$$f_{\theta}: X \longmapsto \hat{\mathbf{y}} = (\hat{y}_1, \hat{y}_2, \dots, \hat{y}_{10}) \in \{0, 1, 2, 3\}^{10}$$

Bài toán được phân rã tự nhiên thành hai tác vụ con liên kết chặt chẽ và một tác vụ tổng hợp:
- **Tác vụ 1 — Phát hiện Khía cạnh (Aspect Detection — AD)**: Phân loại đa nhãn nhị phân $z_a = \mathbb{I}(y_a > 0) \in \{0, 1\}^{10}$.
- **Tác vụ 2 — Phân loại Cực tính (Sentiment Polarity — SP)**: Phân loại 3 lớp $p_a \in \{1, 2, 3\}$ trên các cặp $(i, a)$ được đề cập ($y_{i,a} > 0$).
- **Tác vụ 3 — ABSA Tổng hợp (Joint ABSA)**: Khớp chính xác tập bộ ba $\mathcal{G} = \{(i, a, y_{i,a}) \mid y_{i,a} > 0\}$ so với $\mathcal{P} = \{(i, a, \hat{y}_{i,a}) \mid \hat{y}_{i,a} > 0\}$.

---

## 2. Bộ dữ liệu UIT-ViSFD & Phân tích Khám phá Ngôn ngữ học (EDA)

### 2.1. Tổng quan Bộ dữ liệu và Kiểm định Không Rò rỉ (Zero-Leakage Audit)
Đồ án sử dụng phiên bản phát hành chính thức của **UIT-ViSFD** (*Vietnamese Smartphone Feedback Dataset*, Phan et al., 2021 — nguồn `LuongPhan/UIT-ViSFD`) được tải, phân tích nhãn `{ASPECT#Polarity}` và lưu tại `data/processed/{train,dev,test}.jsonl` bởi `scripts/prepare_data.py`. Toàn bộ số liệu dưới đây trích xuất trực tiếp từ `data/processed/eda_stats.json`:

| Tập dữ liệu | Số lượng đánh giá | Tỷ lệ | 1★ | 2★ | 3★ | 4★ | 5★ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | **7,786** | 70.01% | 1,271 | 567 | 1,012 | 1,266 | 3,670 |
| **Dev** | **1,112** | 10.00% | 172 | 81 | 156 | 188 | 515 |
| **Test** | **2,224** | 20.00% | 388 | 181 | 258 | 397 | 1,000 |
| **Tổng cộng** | **11,122** | **100.00%** | **1,831** | **829** | **1,426** | **1,851** | **5,185** |

- **Kiểm định rò rỉ dữ liệu**: Trùng lặp chuỗi gốc chính xác (*exact raw overlap*) giữa `Train–Dev = 0`, `Train–Test = 0`, `Dev–Test = 0`. (Sau khi chuẩn hóa chữ thường chỉ có 3 câu ngắn trùng giữa Train–Dev và 5 câu giữa Train–Test, chiếm `< 0.08%`).
- **Dòng `{OTHERS}`**: Có **170** bình luận chỉ mang nhãn `{OTHERS}` ngoài 10 khía cạnh chuẩn hóa, được biểu diễn chính xác bằng vector toàn `0` (`[0]*10`) để đánh giá khả năng từ chối tạo ảo giác khía cạnh của mô hình.
- **Khả năng tổng quát hóa sang VLSP-2018**: Hệ thống tích hợp thêm `src/data/vlsp_adapter.py` hỗ trợ đọc/chuyển đổi chuẩn nhãn `{ENTITY#ATTRIBUTE, polarity}` của **VLSP-2018 ABSA** (12 khía cạnh Nhà hàng / Khách sạn) sang cùng định dạng JSONL thống nhất.

### 2.2. Phân bố 10 Khía cạnh & Mất cân bằng Cực tính

![Phân bố 10 khía cạnh và cực tính trên UIT-ViSFD](outputs/figures/eda_aspect_polarity_dist.png)

Tổng cộng trên 11,122 đánh giá có **33,910** lượt đề cập cặp `(Aspect, Polarity)`: **Positive = 19,124 (56.4%)**, **Negative = 10,685 (31.5%)**, và **Neutral = 4,101 (12.1%)** (tỷ lệ chênh lệch Positive:Neutral là **4.66:1**).

| Khía cạnh | Số lượt đề cập | Tỷ lệ xuất hiện | Negative | Neutral | Positive | Tỷ lệ `None:Active` | Tỷ lệ lệch Cực tính | Đặc điểm ngữ nghĩa nổi bật |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **GENERAL** | 6,936 | 62.36% | 1,370 | 407 | 5,159 | 0.60 : 1 | 12.68× | Khía cạnh phổ biến nhất, thiên Positive mạnh |
| **PERFORMANCE** | 5,894 | 52.99% | 2,160 | 552 | 3,182 | 0.89 : 1 | 5.76× | Game, lag, nóng máy, tốc độ xử lý |
| **BATTERY** | 5,122 | 46.05% | 1,746 | 492 | 2,884 | 1.17 : 1 | 5.86× | Từ khóa rõ (`pin`, `trâu`, `sạc`, `tuột`) |
| **FEATURES** | 3,734 | 33.57% | **2,351** | 283 | 1,100 | 1.98 : 1 | 8.31× | **Khía cạnh duy nhất thiên Negative** (vân tay, wifi, loa, lỗi phần mềm) |
| **CAMERA** | 3,030 | 27.24% | 886 | 395 | 1,749 | 2.67 : 1 | 4.43× | Tín hiệu từ vựng rất rõ (`cam`, `chụp`, `nét`) |
| **PRICE** | 2,882 | 25.91% | 431 | **1,608** | 843 | 2.86 : 1 | 3.73× | **Khía cạnh duy nhất thiên Neutral** (`trong tầm giá...`) |
| **SER&ACC** | 2,878 | 25.88% | 732 | 147 | 1,999 | 2.86 : 1 | 13.60× | Nhân viên TGDD/ĐMX, bảo hành, tai nghe, cáp sạc |
| **DESIGN** | 1,963 | 17.65% | 438 | 117 | 1,408 | 4.67 : 1 | 12.03× | Ngoại hình, cầm chắc tay, sang trọng |
| **SCREEN** | 1,339 | 12.04% | 542 | 85 | 712 | 7.31 : 1 | 8.38× | Khá hiếm, dễ nhầm với `DESIGN` (`đẹp`) |
| **STORAGE** | **132** | **1.19%** | 29 | 15 | 88 | **83.26 : 1** | 5.87× | **Đuôi dài cực đoan** (chỉ 27 mẫu trong Test: 6 Neg, 3 Neu, 18 Pos) |

### 2.3. Thống kê Hiện tượng Ngôn ngữ học (Linguistic EDA)
- **Mật độ đa khía cạnh**: Trung bình **3.049 khía cạnh/đánh giá** (độ lệch chuẩn $1.464$, trung vị $3.0$, tối đa $9$); có tới **85.21%** bình luận (9,477 mẫu) nhắc từ $\ge 2$ khía cạnh trở lên.
- **Xung đột cảm xúc nội câu**: **24.52%** bình luận (2,727 mẫu) đồng thời chứa cả khía cạnh `Positive` và khía cạnh `Negative` — chứng minh bằng thực nghiệm rằng biểu diễn vector đơn cấp câu (*global pooling / CLS-only*) bị nghẽn cổ chai biểu diễn nghiêm trọng.
- **Độ dài câu (`text_segmented`)**: Trung bình **36.39** token (p25 = 23, trung vị = 30, p75 = 43, p95 = 79, p99 = 108, max = 201). Ngưỡng `max_length = 128` bao phủ tới **99.65%** toàn bộ bộ dữ liệu.
- **Hiện tượng ngôn ngữ mạng**:
  - **Teencode / tiếng lóng**: xuất hiện trong **70.66%** bình luận (7,859 mẫu). Top biến thể phổ biến nhất: `ko` (2,948), `ok` (2,797), `k` (1,753), `đc` (1,560), `sài` (1,184), `dc` (720), `đt` (645), `tgdd` (579), `cam` (519), `rất ok` (480), `tuột` (333), `vs` (324), `sp` (247), `nv` (169), `bin` (150).
  - **Phủ định**: **63.35%** bình luận (7,046 mẫu).
  - **Mệnh đề tương phản**: **27.79%** bình luận theo từ điển chuẩn EDA (và **39.7%** trên tập Test khi mở rộng bao gồm `mà`, `song`).
  - **Emoji cảm xúc**: **4.86%** bình luận (540 mẫu; `emoji_pos = 823`, `emoji_neg = 202`, `emoji_neu = 45`).

---

## 3. Quy trình Tiền xử lý Thuần NLP Tiếng Việt

Mô-đun `src/data/preprocess.py` và `src/data/teencode.py` xây dựng đường ống tiền xử lý **7 bước độc lập** (có cờ bật/tắt `normalize_teencode`, `word_segment`, `map_emoji`, `lowercase` phục vụ trực tiếp nghiên cứu cắt bỏ và hiển thị vết biến đổi theo thời gian thực qua `VietnamesePreprocessor.trace()`):

```mermaid
flowchart LR
    S0["Văn bản gốc<br/>(Raw Review)"] --> S1["1. Unicode NFC<br/>& Dọn khoảng trắng"]
    S1 --> S2["2. Chuẩn hóa dấu thanh<br/>hoà -> hòa, thuỷ -> thủy<br/>(Bảo vệ qu-/gi-)"]
    S2 --> S3["3. Ánh xạ Emoji/Emoticon<br/>👍 -> emoji_pos<br/>😡 -> emoji_neg"]
    S3 --> S4["4. Thu gọn ký tự kéo dài<br/>đẹpppppp quáaaaa -> đẹp quá<br/>(Bảo vệ cứu/lưu/5000)"]
    S4 --> S5["5. Chuẩn hóa Teencode<br/>247 từ đơn + 93 cụm từ<br/>(Bảo vệ 500k/4k/5000mAh)"]
    S5 --> S6["6. Giữ/Chuyển chữ thường<br/>(Mặc định giữ chữ hoa<br/>cho PhoBERT & tên hãng)"]
    S6 --> S7["7. Tách từ Tiếng Việt<br/>pyvi.ViTokenizer<br/>màn hình -> màn_hình"]
```

Các điểm kỹ thuật tinh chỉnh chuyên sâu cho tiếng Việt:
- **An toàn âm vị học dấu thanh**: Chỉ chuẩn hóa âm tiết mở kiểu cũ sang mới (`oà/oá/.../oẹ/uỳ/...`) khi không theo sau bởi phụ âm cuối (`toàn`, `hoàng`) và bảo vệ âm đầu `qu-`/`gi-` (`quà`, `quý`, `quỷ`, `gì`).
- **Thu gọn kéo dài chuẩn bộ gõ Telex/VNI**: Xử lý cả lặp ký tự đồng nhất (`đẹpppppp` $\to$ `đẹp`) lẫn nguyên âm mang dấu theo sau bởi nguyên âm gốc (`quáaaaa` $\to$ `quá`, `tệeee` $\to$ `tệ`) mà không làm hỏng các từ hợp lệ có vần `ưu` (`cứu`, `lưu`, `bưu`) hoặc nguyên âm đôi (`hòa`, `của`, `sữa`).
- **Từ điển Teencode miền smartphone có ranh giới an toàn**: Gồm **247** mục từ đơn và **93** cụm từ đa âm tiết đặc thù đánh giá điện thoại, áp dụng ranh giới token nghiêm ngặt để không làm biến dạng thông số kỹ thuật (`500k`, `4k`, `5000mAh`, `A50`, `3G/4G`).
- **Chiến lược đầu vào khác biệt giữa các tầng**:
  - Tầng 1 (`classical_svm`, `classical_logreg`) sử dụng `text_norm` kết hợp đặc trưng từ/ký tự và từ vựng ngôn ngữ học (được chứng minh tối ưu qua nghiên cứu cắt bỏ mục 7.1).
  - Tầng 2 (`bilstm_attention`) và Tầng 3 (`phobert_multitask`, `phobert_vanilla`) sử dụng `text_segmented` với từ ghép nối gạch dưới (`màn_hình`, `điện_thoại`, `nhân_viên`) tương thích 100% với bộ từ vựng tiền huấn luyện *fastBPE* của PhoBERT-v2.

---

## 4. Kiến trúc 3 Tầng Mô hình (Three-Tier NLP Architectures)

### 4.1. Tầng 1: Học máy Cổ điển Thuần NLP (`src/models/classical/`)
Để thiết lập đường cơ sở (*baseline*) tốc độ cực nhanh, dễ giải thích trên CPU, chúng tôi thiết kế đường ống kết hợp đặc trưng `FeatureUnion` tạo ra **48,542 đặc trưng**:
1. **Word TF-IDF `(1, 2)`** (`sublinear_tf=True`): nắm bắt cụm từ khía cạnh–cảm xúc (`pin trâu`, `chụp đêm`, `không mượt`).
2. **Character-within-word (`char_wb`) TF-IDF `(3, 5)`**: bắt các biến thể hình thái, lỗi chính tả (`youtobe`, `reamel`, `khồg`, `miềm`) và từ ngoài từ điển (OOV).
3. **36 Đặc trưng Ngôn ngữ học Thuần NLP** (`MaxAbsScaler`): đếm dấu hiệu phủ định (15 từ), tổ hợp phủ định–cảm xúc (26 cụm), liên từ tương phản (18 cụm), mật độ từ khóa chuyên biệt cho 10 khía cạnh, từ điển cực tính/rào đón (*hedging*), dấu câu/emoji và cấu trúc độ dài câu.

Trên không gian đặc trưng này, chúng tôi xây dựng **kiến trúc Phân tách 2 Giai đoạn (2-Stage Decoupled Pipeline)** cho từng khía cạnh $a \in \{1..10\}$:
- **Giai đoạn 1 (Aspect Detection)**: Bộ phân loại nhị phân `CalibratedClassifierCV(LinearSVC)` (hoặc `LogisticRegression`) dự đoán xác suất $P(z_a = 1 \mid X)$; ngưỡng quyết định $\tau_a \in [0.10, 0.85]$ được **tinh chỉnh riêng cho từng khía cạnh trên tập Dev** nhằm tối ưu F1 (đặc biệt hạ ngưỡng xuống $\tau_{\text{STORAGE}} = 0.14$ để cứu Recall khía cạnh hiếm).
- **Giai đoạn 2 (Sentiment Polarity)**: Bộ phân loại 3 lớp (`class_weight="balanced"`) chỉ huấn luyện trên các mẫu có đề cập khía cạnh $a$ ($y_{i,a} > 0$), cho xác suất $P(p_a = c \mid z_a = 1, X)$ với $c \in \{1, 2, 3\}$.
- **Xác suất hợp nhất 4 lớp**: $P(y_a = 0) = 1 - P(z_a = 1)$ và $P(y_a = c) = P(z_a = 1) \cdot P(p_a = c \mid z_a = 1)$.
- **Biến thể đối chứng**: `classical_svm_direct4` (phân loại thẳng 4 lớp không tách giai đoạn).

### 4.2. Tầng 2: Mạng Chuỗi Sâu — BiLSTM + Multi-Head Self-Attention + Aspect-Specific Attention (`src/models/bilstm/`)

```mermaid
flowchart TD
    IN["Chuỗi từ text_segmented (T <= 128)"] --> WE["Word Embedding (200d)<br/>Khởi tạo Gensim FastText nội miền<br/>(vocab=4,353, cov=100%)"]
    IN --> CC["Multi-Scale Char-CNN<br/>char_emb=32d, kernels=(2,3,4)<br/>32 filters/kernel -> 96d"]
    WE --> CAT["Concat (296d) + SpatialDropout1D"]
    CC --> CAT
    CAT --> BLSTM["2-Layer Bidirectional LSTM<br/>hidden=192 -> H: [B, T, 384]"]
    BLSTM --> MHSA["Multi-Head Self-Attention (4 heads)<br/>+ Residual + LayerNorm + FFN"]
    MHSA --> AATT["Aspect-Specific Bahdanau Attention<br/>10 Learnable Queries q_1..q_10<br/>alpha: [B, 10, T] (sum_t = 1.0)"]
    AATT --> CTX["10 Context Vectors c_a: [B, 10, 384]"]
    CTX --> HEAD["Vectorized Multi-Task Heads (MSD)<br/>Joint 4c + AD Binary + Polarity 3c"]
    HEAD --> OUT["Calibrated Probs [B, 10, 4]<br/>+ Dev Threshold Tuning (beta=0.50)"]
```

Cơ chế **Aspect-Specific Additive (Bahdanau) Attention** với 10 vector truy vấn $\mathbf{q}_a \in \mathbb{R}^{d_a}$ ($a=1..10$) tính trọng số chú ý chuẩn hóa có mặt nạ (*masked softmax*) trên các token hợp lệ $\mathcal{V}$:
$$e_{a,t} = \mathbf{v}_a^\top \tanh\left(\mathbf{W}_h \mathbf{h}_t + \mathbf{W}_q \mathbf{q}_a + \mathbf{b}\right), \qquad \alpha_{a,t} = \frac{\exp(e_{a,t}) \cdot \mathbb{I}(t \in \mathcal{V})}{\sum_{t' \in \mathcal{V}} \exp(e_{a,t'})}, \qquad \mathbf{c}_a = \sum_{t=1}^{T} \alpha_{a,t} \mathbf{h}_t$$

Nhờ mỗi khía cạnh sở hữu một phân phối chú ý $\boldsymbol{\alpha}_a$ độc lập ($\sum_{t \in \mathcal{V}} \alpha_{a,t} = 1.0$), mạng có thể đồng thời tập trung vào *"Pin trâu"* cho `BATTERY` và *"camera chụp đêm quá tệ"* cho `CAMERA` mà không bị xung đột ngữ cảnh.
- **Biến thể đối chứng (`bilstm_maxpool`)**: Giữ nguyên nhúng từ FastText + Char-CNN + 2-layer BiLSTM (3,522,008 tham số so với 3,986,520 tham số của `bilstm_attention`), thay Self-Attention + Aspect-Specific Attention bằng *Masked Max+Mean Pooling* để đo lường thuần khiết đóng góp của cơ chế Attention.

### 4.3. Tầng 3: Pre-trained Vietnamese Transformer — PhoBERT Multi-Task & ViT5 Seq2Seq (`src/models/transformer/`)

```mermaid
flowchart TD
    TXT["text_segmented (fastBPE, max_len=128)"] --> ENC["Backbone: vinai/phobert-base-v2<br/>12 Transformer Layers (137.4M params)<br/>Bottom-6 + Emb Frozen (FP16), Top-6 Unfrozen (BF16)"]
    ENC --> L4["Last-4-Layer Learnable Weighted Pooling<br/>H_weighted = sum_{l=9..12} w_l * H^(l)"]
    L4 --> QATT["10-Query Aspect-Specific Attention Pooling<br/>alpha: [B, 10, T] -> Context c_a: [B, 10, 768]"]
    QATT --> CAT3["Concat [c_a ; h_CLS ; h_mean] -> Projection"]
    CAT3 --> H1["Head 1: Aspect Detection<br/>(10 Binary Logits, BCE)"]
    CAT3 --> H2["Head 2: Sentiment Polarity<br/>(10 x 3 Masked Focal/CE)"]
    CAT3 --> H3["Head 3: Joint 4-Class<br/>(10 x 4, 5x Multi-Sample Dropout)"]
    H1 --> FUSE["Probability Fusion (Dev alpha=0.70)<br/>+ Per-Aspect Dev Thresholds"]
    H2 --> FUSE
    H3 --> FUSE
```

**Hàm mất mát Đa nhiệm (Multi-Task Loss)** kết hợp giám sát phân rã và giám sát liên kết, sử dụng *Class-Balanced Focal Loss* ($\gamma = 1.0$, `label_smoothing = 0.02`) để chống áp đảo của lớp `None` và tăng độ nhạy cho lớp hiếm `Neutral` và khía cạnh `STORAGE`:
$$\mathcal{L} = \mathcal{L}_{\text{joint}} + 0.5 \, \mathcal{L}_{\text{AD}} + 0.5 \, \mathcal{L}_{\text{pol}}$$

Ở giai đoạn suy luận, xác suất hợp nhất được kết hợp từ đầu ra Joint 4-class $\mathbf{p}^{(\text{joint})}$ và đầu ra phân rã $\mathbf{p}^{(\text{dec})}$ với hệ số hòa trộn $\alpha_{\text{fuse}} = 0.70$ tối ưu trên tập Dev:
$$P(y_a = c) = \alpha_{\text{fuse}} \, p^{(\text{joint})}_{a,c} + (1 - \alpha_{\text{fuse}}) \, p^{(\text{dec})}_{a,c}, \quad c \in \{0,1,2,3\}$$

- **Kỹ thuật tối ưu phần cứng VRAM hạn chế (NVIDIA MX570 2 GB)**: Áp dụng đồng thời *dynamic token-budget length bucketing* (`max_tokens_per_batch = 1280`, giảm độ dài đệm trung bình từ ~95 xuống `40.7` token), `BF16 AMP`, *fused AdamW*, đóng băng lớp nhúng & 6 tầng dưới ở nửa chính xác (`44.96M` tham số huấn luyện trên tổng `137.44M`), giúp rút ngắn thời gian huấn luyện từ **46.0 phút/epoch xuống 11.4 phút/epoch (tăng tốc 4.04×)** với VRAM đỉnh chỉ **1,327.5 MB**.
- **Biến thể đối chứng (`phobert_vanilla`)**: Cùng backbone `vinai/phobert-base-v2`, cùng chiến lược mở băng 6 tầng trên, `BF16`, *fused AdamW* và *length bucketing*, nhưng chỉ dùng biểu diễn vector `[CLS]` duy nhất đưa qua một đầu ra tuyến tính 4 lớp (`10 × 4`).
- **Kiến trúc Generative Seq2Seq (`ViT5Seq2SeqABSA`, `src/models/transformer/seq2seq_vit5.py`)**: Triển khai hoàn chỉnh đường ống sinh chuỗi sử dụng `VietAI/vit5-base` với đầu vào `"absa: <text_norm>"` và đích chuẩn hóa `"BATTERY#Positive ; CAMERA#Negative ; SCREEN#Positive"` (hoặc `"NONE"`), kèm bộ tuần tự hóa `serialize_labels` và bộ phân tích cú pháp chống lỗi `parse_seq2seq_output` đã kiểm thử round-trip 100%. (Do giới hạn thực tế 2.0 GB VRAM trên MX570 không đủ fine-tune full encoder-decoder ViT5-base 226M tham số trong khung thời gian hợp lý, mô-đun sẵn sàng chạy CLI `--model vit5` trên GPU $\ge 8$ GB).

---

## 5. Thiết lập Thực nghiệm & Hệ thống Đánh giá

### 5.1. Phần cứng và Cấu hình Huấn luyện
- **Phần cứng**: CPU Intel Core i7-1255U (10 nhân / 12 luồng, 15.69 GB RAM), GPU **NVIDIA GeForce MX570 (2.0 GB VRAM, Compute Capability 8.6, hỗ trợ BF16)**, Windows 11, Python 3.13.5, PyTorch 2.14.1+cu126, Transformers 4.57.6, Scikit-learn 1.9.1, `SEED = 42`.
- **Siêu tham số chính**:
  - `classical_svm`: `C_ad = 0.5`, `ad_cw = None`, `C_pol = 1.0`, `pol_cw = balanced`, ngưỡng Dev riêng cho 10 khía cạnh (`0.14` cho `STORAGE` đến `0.54` cho `CAMERA`).
  - `classical_logreg`: `C_ad = 4.0`, `C_pol = 2.0`, `class_weight = balanced`.
  - `bilstm_attention` / `bilstm_maxpool`: `embed_dim = 200` (Gensim FastText nội miền), `hidden_dim = 192`, 2 tầng BiLSTM, 4 đầu Self-Attention, `batch_size = 64`, AdamW `lr = 2e-3`, tối đa 20 epoch (`patience = 5`, best epoch = 17 cho `attention` / 20 cho `maxpool`), `beta = 0.50`.
  - `phobert_multitask`: 6 epoch (`best_epoch = 6`, 68.52 phút), `lr_backbone = 4e-5`, `lr_head = 3e-4`, `weight_decay = 0.01`, `warmup_ratio = 0.1`, `eff_batch = 32`, `fusion_alpha = 0.70`, ngưỡng Dev (`0.35` cho `PRICE` đến `0.75` cho `PERFORMANCE`).
  - `phobert_vanilla`: 4 epoch (`best_epoch = 3`, 42.57 phút), cùng cấu hình tối ưu trên MX570.

### 5.2. Định nghĩa Các Độ đo Chuẩn hóa (`src/evaluation/metrics.py`)
1. **Aspect Detection (AD Micro/Macro F1)**: Đánh giá nhị phân $\mathbb{I}(y_{i,a} > 0)$ trên toàn bộ $2,224 \times 10 = 22,240$ ô.
2. **Sentiment Polarity (Macro-F1 & Accuracy)**:
   - *Gold-Active (`polarity_macro_f1`)*: Đánh giá 3 lớp `{Neg, Neu, Pos}` trên toàn bộ **6,722** cặp thực tế $y_{i,a} > 0$ (các ca bỏ sót $\hat{y}_{i,a}=0$ bị tính là sai/FN — không làm phồng điểm).
   - *End-to-End Intersection (`polarity_e2e_macro_f1`)*: Đánh giá độ chính xác cực tính có điều kiện trên giao điểm $(y_{i,a} > 0) \wedge (\hat{y}_{i,a} > 0)$.
3. **Joint ABSA (Độ đo Chính — Chuẩn SemEval / VLSP / UIT-ViSFD)**:
   - **Joint Micro-F1**: Khớp chính xác tuyệt đối tập bộ ba $(i, a, \text{polarity})$ với $\text{polarity} > 0$:
     $$F_{1,\text{micro}}^{\text{joint}} = \frac{2 |\mathcal{G} \cap \mathcal{P}|}{|\mathcal{G}| + |\mathcal{P}|}$$
   - **Joint Macro-F1**: Trung bình cộng của Joint F1 trên tất cả 10 khía cạnh (phản ánh công bằng hiệu năng trên khía cạnh hiếm `STORAGE` và `SCREEN`).
   - **4-Class Macro-F1**: Trung bình 4-class Macro-F1 (`{None, Neg, Neu, Pos}`) trên 10 khía cạnh.
   - **Exact-Match Review Ratio**: Tỷ lệ đánh giá dự đoán chính xác hoàn hảo **cả 10/10 khía cạnh cùng lúc**.
4. **Kiểm định Ý nghĩa Thống kê**: Kiểm định **McNemar ghép cặp** có hiệu chỉnh liên tục (*continuity-corrected $\chi^2$*) trên cả cấp ô `(review, aspect)` và cấp toàn bộ bình luận (*exact review match*).

---

## 6. Kết quả Thực nghiệm Toàn diện (Experimental Results)

### 6.1. Bảng So sánh Tổng hợp 7 Mô hình (Dev & Test UIT-ViSFD)

![So sánh hiệu năng 3 tầng kiến trúc trên tập Test UIT-ViSFD](outputs/figures/model_comparison_bar.png)

| Mô hình | Tầng | Dev Joint Micro-F1 | Test AD Micro-F1 | Test AD Macro-F1 | Test Pol Macro-F1 (Gold) | Test Pol Acc (Gold) | Test Pol Macro-F1 (E2E) | **Test Joint Micro-F1** | **Test Joint Macro-F1** | 4-Class Macro-F1 | Exact Review | Latency (ms/mẫu) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `classical_logreg` | Tầng 1 | 74.58% | 87.58% | 84.98% | 72.26% | 75.54% | 76.55% | 73.60% | 69.83% | 65.24% | 31.79% | **2.65** |
| `classical_svm_direct4` | Tầng 1 | 75.78% | 85.44% | 80.11% | 69.64% | 70.92% | 79.12% | 74.94% | 69.54% | 61.32% | 33.41% | 2.77 |
| `classical_svm` | Tầng 1 | 76.38% | 87.93% | 85.52% | 72.50% | 77.76% | 76.53% | 75.22% | 71.68% | 62.94% | 32.82% | 3.13 |
| `bilstm_maxpool` | Tầng 2 | 81.87% | 90.47% | 87.69% | 80.52% | 81.88% | 84.89% | 81.69% | 77.36% | 72.97% | 44.60% | 3.33 |
| `bilstm_attention` | Tầng 2 | 82.46% | 90.55% | 87.72% | 80.93% | 83.00% | 84.93% | 81.91% | 78.99% | 73.79% | 44.92% | 9.37 |
| `phobert_vanilla` | Tầng 3 | 80.89% | 89.92% | 80.29% | 74.87% | 80.50% | 79.51% | 80.08% | 71.16% | 62.58% | 43.44% | 51.23 |
| **`phobert_multitask`** | **Tầng 3** | **83.63%** | **91.56%** | **89.47%** | **83.48%** | **84.57%** | **87.62%** | **84.64%** | **81.85%** | **77.39%** | **50.67%** | 54.81 |

**Các nhận định nổi bật**:
1. **Khoảng cách năng lực rõ rệt giữa 3 tầng**: Bước nhảy từ Tầng 1 (`classical_svm`: 75.22%) lên Tầng 2 (`bilstm_attention`: 81.91%) mang lại **+6.69% Joint Micro-F1**, **+8.43% Polarity Macro-F1** và **+12.10% Exact-Match Review** nhờ nắm bắt trật tự từ và ngữ cảnh phủ định/tương phản. Bước nhảy từ Tầng 2 lên Tầng 3 (`phobert_multitask`: 84.64%) tiếp tục cộng thêm **+2.73% Joint Micro-F1**, **+2.86% Joint Macro-F1** và **+5.75% Exact-Match Review** (vượt mốc 50% bình luận đúng trọn vẹn cả 10 khía cạnh) nhờ tri thức ngữ nghĩa tiếng Việt tiền huấn luyện trên kho ngữ liệu lớn.
2. **Phát hiện kiến trúc quan trọng (`bilstm_attention` > `phobert_vanilla`)**: Đáng chú ý, mô hình Tầng 2 chỉ có **3.99M tham số** (`bilstm_attention`, 81.91% Joint Micro / 78.99% Joint Macro) **vượt qua hoàn toàn** mô hình Transformer 135M tham số dùng `[CLS]` đơn thuần (`phobert_vanilla`: 80.08% Joint Micro / 71.16% Joint Macro, $p = 2.39 \times 10^{-4}$). Điều này khẳng định rằng trong bài toán đa khía cạnh, **kiến trúc trích xuất ngữ cảnh chuyên biệt theo từng khía cạnh (Aspect-Specific Attention) và tối ưu đa nhiệm quan trọng không kém sức mạnh của backbone tiền huấn luyện**.
3. **Đánh đổi Độ chính xác – Độ trễ**: `classical_svm` (3.13 ms/mẫu trên CPU) nhanh gấp ~17.5× so với `phobert_multitask` (54.81 ms/mẫu trên GPU MX570, ~159 ms/mẫu trên CPU); trong khi `bilstm_attention` (9.37 ms/mẫu, chỉ 3.99M tham số, ~16 MB checkpoint) đại diện cho điểm cân bằng tối ưu cho triển khai biên (*edge deployment*), đạt tới **96.8%** năng lực Joint Micro-F1 của PhoBERT Multi-Task với kích thước nhỏ hơn **34×**.

### 6.2. Hiệu năng Chi tiết trên từng Khía cạnh (10 Canonical Aspects)

![Bản đồ nhiệt Joint ABSA F1 theo 10 khía cạnh](outputs/figures/per_aspect_f1_heatmap.png)

Bảng dưới đây trình bày **Joint (Aspect, Polarity) F1 (%)** trên tập Test ($N = 2,224$) của cả 7 mô hình:

| Khía cạnh | Support (Test) | `classical_logreg` | `classical_svm_direct4` | `classical_svm` | `bilstm_maxpool` | `bilstm_attention` | `phobert_vanilla` | **`phobert_multitask`** | $\Delta$ (T3 − T1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BATTERY** | 1,014 | 75.74% | 79.52% | 79.05% | 84.30% | 85.85% | 83.62% | **87.05%** | +8.00% |
| **CAMERA** | 588 | 76.18% | 76.90% | 76.62% | 86.53% | 88.17% | 80.72% | **89.06%** | +12.44% |
| **DESIGN** | 398 | 67.30% | 67.66% | 69.36% | 82.45% | 80.32% | 77.79% | **84.10%** | **+14.74%** |
| **FEATURES** | 711 | 69.59% | 71.25% | 72.39% | 78.74% | 78.59% | 74.60% | **80.60%** | +8.21% |
| **GENERAL** | 1,381 | 76.43% | 78.18% | 77.60% | 85.31% | 84.83% | 84.78% | **87.52%** | +9.92% |
| **PERFORMANCE** | 1,172 | 74.78% | 75.78% | 75.96% | 81.64% | 81.85% | 80.17% | **84.56%** | +8.60% |
| **PRICE** | 569 | 71.77% | 71.04% | 71.94% | 76.11% | 75.90% | 75.68% | **79.50%** | +7.56% |
| **SCREEN** | 269 | 62.79% | 65.25% | 65.33% | 77.68% | 77.19% | 74.77% | **79.37%** | **+14.04%** |
| **SER&ACC** | 593 | 75.12% | 72.94% | 76.14% | 75.93% | 76.08% | 79.48% | **83.36%** | +7.22% |
| **STORAGE** | 27 | 48.57% | 36.84% | 52.46% | 44.90% | 61.11% | **0.00%** | **63.33%** | +10.87% |
| **Macro Avg** | **6,722** | 69.83% | 69.54% | 71.68% | 77.36% | 78.99% | 71.16% | **81.85%** | **+10.17%** |

- **`phobert_multitask` đứng số 1 tuyệt đối trên cả 10/10 khía cạnh**, đạt đỉnh ở `CAMERA` (**89.06%**, AD F1 = **96.13%**), `GENERAL` (**87.52%**) và `BATTERY` (**87.05%**, AD F1 = **96.82%**).
- **Cú bứt phá lớn nhất trên các khía cạnh ngữ cảnh ngầm**: `DESIGN` (**+14.74%**), `SCREEN` (**+14.04%**) và `CAMERA` (**+12.44%**) cải thiện mạnh nhất vì cùng một tính từ *"đẹp"*, *"mượt"*, *"sáng"* có thể áp dụng cho thiết kế, màn hình hoặc ảnh chụp — điều mà TF-IDF Bag-of-Words không thể phân tách ngữ cảnh cục bộ.
- **Khía cạnh dịch vụ & phụ kiện (`SER&ACC`)**: Đây là khía cạnh Tầng 2 (`76.08%`) gần như không vượt Tầng 1 (`76.14%`), nhưng Tầng 3 `phobert_multitask` bứt phá lên **83.36% (+7.28%)** nhờ khả năng hiểu ngữ nghĩa dài hạn về thái độ nhân viên, bảo hành và phụ kiện đi kèm.
- **Hiện tượng sụp đổ khía cạnh đuôi dài `STORAGE`**: Với chỉ 91 mẫu dương trong Train và 27 mẫu trong Test, `phobert_vanilla` sụp đổ hoàn toàn về **0.00%** (luôn dự đoán `None`), `classical_svm_direct4` chỉ đạt **36.84%**, `bilstm_maxpool` chỉ đạt **44.90%**. Ngược lại, các mô hình có cơ chế cân bằng lớp + Attention chuyên biệt + ngưỡng Dev giải cứu ấn tượng: `classical_svm` (2-stage) đạt **52.46%**, `bilstm_attention` nhảy vọt lên **61.11% (+16.21% so với MaxPool)** và `phobert_multitask` đạt **63.33%** (AD F1 = **76.67%**).

### 6.3. Hiệu năng Theo từng Lớp Cực tính (Giải quyết Nút thắt Lớp Neutral)

| Mô hình | Gold-Active `Negative` F1 | Gold-Active `Neutral` F1 | Gold-Active `Positive` F1 | E2E `Negative` F1 | E2E `Neutral` F1 | E2E `Positive` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `classical_svm` | 79.53% | 50.29% | 87.67% | 85.79% | 53.25% | 90.56% |
| `phobert_vanilla` | 84.12% | 50.13% | 90.36% | 90.81% | 54.30% | 93.43% |
| `bilstm_attention` | 85.60% | 65.44% | 91.74% | 92.22% | 68.35% | 94.23% |
| **`phobert_multitask`** | **87.55%** | **70.14%** | **92.75%** | **93.79%** | **73.25%** | **95.81%** |

Lớp **`Neutral`** là điểm yếu lớn nhất của các mô hình cổ điển và Transformer cơ bản (cả `classical_svm` lẫn `phobert_vanilla` đều kẹt ở ~50% Gold F1). Kiến trúc đa nhiệm với Focal Loss có trọng số lớp của `bilstm_attention` và `phobert_multitask` nâng điểm `Neutral` lần lượt lên **65.44%** và **70.14%** (**+19.85%** trên Gold-Active và **+20.00%** trên E2E so với Tầng 1!).

---

## 7. Nghiên cứu Cắt bỏ & Kiểm định Ý nghĩa Thống kê

![Nghiên cứu cắt bỏ tiền xử lý và kiến trúc mô hình](outputs/figures/ablation_study.png)

### 7.1. Khảo sát Cắt bỏ Tiền xử lý & Đặc trưng Thuần NLP (5 Bước — `classical_ablation.json`)

| Bước | Cấu hình Thực nghiệm | Số Đặc trưng | Test AD Micro-F1 | Test Pol Macro-F1 | Test Joint Micro-F1 | Test Joint Macro-F1 | Exact Review |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | Raw text + Word TF-IDF (1,2), Direct 4-Class | 31,504 | 84.70% | 69.35% | 74.47% | 70.33% | 32.51% |
| **2** | + Chuẩn hóa Teencode & Tiếng lóng Tiếng Việt | 29,291 | 85.47% (+0.77%) | 70.55% (+1.20%) | **75.69% (+1.22%)** | 71.60% (+1.27%) | **33.68%** |
| **3** | + Tách từ `pyvi` (`màn_hình`, `điện_thoại`) | 28,541 | 84.92% (−0.55%) | 69.96% (−0.59%) | 74.86% (−0.83%) | 70.69% (−0.91%) | 32.55% |
| **4** | + Char `char_wb` (3,5) + 36 Đặc trưng NN (Direct 4c) | 48,542 | 85.44% (+0.52%) | 69.64% (−0.32%) | 74.94% (+0.08%) | 69.54% (−1.15%) | 33.41% |
| **5** | **+ Phân tách 2-Stage + Tinh chỉnh Ngưỡng Dev** | 48,542 | **87.93% (+3.23%)** | **72.50% (+3.15%)** | 75.22% (+0.75%) | **71.68% (+1.35%)** | 32.82% |

**Phân tích khoa học từ các con số thực tế**:
1. **Tác động lớn nhất ở bước chuẩn hóa Teencode (Bước 1 $\to$ 2)**: Giảm nhiễu từ vựng từ 31,504 xuống 29,291 từ (hội tụ `ko`/`k`/`kh` $\to$ `không`, `đc`/`dc` $\to$ `được`, `đt`/`dt` $\to$ `điện thoại`), lập tức tăng **+1.22% Joint Micro-F1** và **+1.27% Joint Macro-F1**.
2. **Sự khác biệt thú vị của tách từ `pyvi` trên mô hình tuyến tính vs Transformer (Bước 2 $\to$ 3)**: Trong không gian thưa TF-IDF tuyến tính, việc ghép cứng `màn_hình` làm mất tín hiệu chia sẻ với từ đơn `màn` khi người dùng viết tắt *"màn đẹp"* (vốn đã được Word bigram `(1,2)` bao phủ), khiến F1 giảm nhẹ `−0.83%`. Ngược lại, với PhoBERT-base-v2 (được tiền huấn luyện trên văn bản đã tách từ `rdrsegmenter`/`pyvi`), `text_segmented` là bắt buộc để khớp bảng từ vựng fastBPE.
3. **Sức mạnh của 2-Stage + Dev Threshold Tuning (Bước 4 $\to$ 5)**: Tách riêng bài toán phát hiện khía cạnh giúp **AD Micro-F1 nhảy vọt +2.49%** (lên 87.93%), **AD Macro-F1 tăng +5.41%** (80.11% $\to$ 85.52%), **Polarity Macro-F1 tăng +2.86%** và khía cạnh hiếm `STORAGE` tăng **+15.62%** (từ 36.84% lên 52.46%).

### 7.2. Khảo sát Cắt bỏ Kiến trúc Sâu (Tier 2 & Tier 3)
- **Tầng 2 (`bilstm_attention` vs `bilstm_maxpool`)**: Thêm Multi-Head Self-Attention + 10-Query Aspect-Specific Attention cải thiện AD Micro **+0.08%**, Polarity Macro **+0.41%** (+1.12% Acc), Joint Micro **+0.22%**, **Joint Macro +1.63%** (`77.36%` $\to$ `78.99%`), đặc biệt tăng **+16.21%** trên khía cạnh hiếm `STORAGE` (`44.90%` $\to$ `61.11%`) và mở khóa khả năng diễn giải trọng số token cho từng khía cạnh.
- **Tầng 3 (`phobert_multitask` vs `phobert_vanilla`)**: Trên cùng backbone `vinai/phobert-base-v2` và cùng cấu hình tối ưu GPU, kiến trúc Last-4-Layer Pooling + 10-Query Aspect Attention + Multi-Task Dual Heads + 5× MSD + Dev Threshold Tuning tạo ra bước nhảy khổng lồ:
  - AD Micro / Macro F1: **+1.64% / +9.18%**
  - Polarity Macro-F1 (Gold / E2E): **+8.61% / +8.11%**
  - **Joint Micro / Macro F1: +4.56% / +10.69%**
  - **4-Class Macro-F1: +14.81%** | **Exact Review: +7.23%**
  - **`STORAGE` Joint F1: +63.33%** (0.00% $\to$ 63.33%).

### 7.3. Kiểm định Ý nghĩa Thống kê (Paired McNemar's Test)

| Cặp So sánh (Model A vs Model B) | Cấp Ô `(Review, Aspect)` ($n_{10} / n_{01}$) | $\chi^2_{\text{cell}}$ | $p$-value (Cell) | Cấp Bình luận ($n_{10} / n_{01}$) | $\chi^2_{\text{review}}$ | $p$-value (Review) | Kết luận ($\alpha = 0.01$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `classical_logreg` vs `classical_svm` | 272 / **389** | 20.36 | $6.43 \times 10^{-6}$ | 66 / 89 | 3.12 | $7.72 \times 10^{-2}$ | `classical_svm` tốt hơn rõ ở cấp ô |
| `classical_svm` vs **`bilstm_attention`** | 598 / **1,283** | 248.73 | **$4.92 \times 10^{-56}$** | 152 / **421** | 125.35 | **$4.27 \times 10^{-29}$** | **Tầng 2 vượt trội tuyệt đối ($p \ll 0.001$)** |
| `bilstm_maxpool` vs `bilstm_attention` | 532 / 532 | 0.00 | $1.000$ | 194 / 201 | 0.09 | $7.63 \times 10^{-1}$ | Hòa về cell accuracy; Attention thắng Macro-F1 (+1.63%) & XAI |
| `phobert_vanilla` vs **`bilstm_attention`** | 758 / **909** | 13.50 | **$2.39 \times 10^{-4}$** | 262 / 295 | 1.84 | $1.75 \times 10^{-1}$ | **BiLSTM+Attn vượt PhoBERT Vanilla ($p < 0.001$)** |
| `phobert_vanilla` vs **`phobert_multitask`** | 414 / **842** | 145.17 | **$1.98 \times 10^{-33}$** | 156 / **317** | 54.12 | **$1.88 \times 10^{-13}$** | **Multi-Task + Attn vượt trội tuyệt đối ($p \ll 0.001$)** |
| `bilstm_attention` vs **`phobert_multitask`** | 546 / **823** | 55.64 | **$8.69 \times 10^{-14}$** | 199 / **327** | 30.66 | **$3.07 \times 10^{-8}$** | **Tầng 3 vượt trội Tầng 2 ($p \ll 0.001$)** |
| `classical_svm` vs **`phobert_multitask`** | 513 / **1,475** | 464.55 | **$4.92 \times 10^{-103}$** | 130 / **527** | 238.68 | **$7.61 \times 10^{-54}$** | **Tầng 3 vượt trội toàn diện ($p \ll 0.001$)** |

---

## 8. Phân tích Lỗi Ngôn ngữ học Chuyên sâu (Pure-NLP Error Analysis)

### 8.1. Đánh giá Định lượng theo 12 Lát cắt Ngôn ngữ học trên Tập Test

![Hiệu năng Joint Micro-F1 theo lát cắt ngôn ngữ học](outputs/figures/linguistic_error_slices.png)

| Lát cắt Ngôn ngữ học | Số mẫu Test ($n$) | Tỷ lệ | T1: `classical_svm` | T2: `bilstm_attention` | T3: `phobert_vanilla` | **T3: `phobert_multitask`** | $\Delta$ (T3 − T1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Toàn bộ tập Test (`all`)** | 2,224 | 100.0% | 75.22% | 81.91% | 80.08% | **84.64%** | +9.42% |
| **Mệnh đề tương phản** (`nhưng`/`tuy`/`mà`) | 884 | 39.7% | 70.90% | 79.01% | 76.61% | **82.38%** | **+11.48%** |
| **Tương phản + Trái chiều (Pos & Neg)** | 258 | 11.6% | **68.67%** | 81.45% | 76.78% | **82.23%** | **+13.56%** |
| **Câu phủ định** (`không`/`chưa`/`ko`) | 1,286 | 57.8% | 71.03% | 79.46% | 76.83% | **82.22%** | **+11.19%** |
| **Đa khía cạnh dày đặc ($\ge 3$)** | 1,351 | 60.7% | 77.20% | 83.94% | 81.30% | **86.23%** | +9.03% |
| **Đơn khía cạnh ($= 1$)** | 290 | 13.0% | 61.54% | 69.26% | 71.45% | **76.35%** | **+14.81%** |
| **Teencode / Tiếng lóng / Kéo dài** | 1,433 | 64.4% | 74.41% | 81.62% | 78.92% | **84.13%** | +9.72% |
| **Đánh giá chứa khía cạnh hiếm** (`STORAGE`/`SER&ACC`) | 615 | 27.7% | 78.88% | 83.37% | 81.37% | **85.93%** | +7.05% |
| **Câu ngắn ($\le 22$ từ)** | 522 | 23.5% | 80.94% | 86.28% | 83.83% | **86.90%** | +5.96% |
| **Câu trung bình (23–44 từ)** | 1,166 | 52.4% | 76.63% | 82.66% | 81.76% | **85.76%** | +9.13% |
| **Câu dài ($> 44$ từ)** | 536 | 24.1% | **69.04%** | 77.65% | 74.67% | **81.24%** | **+12.20%** |

- **Đánh giá trực tiếp nhóm cột Khía cạnh Hiếm (`STORAGE + SER&ACC`) vs Phổ biến (`GENERAL + BATTERY`)**:
  - Khía cạnh hiếm (Joint Macro-F1): `classical_svm` **64.30%** $\to$ `bilstm_attention` **68.59%** $\to$ `phobert_multitask` **73.35%** (trong khi `phobert_vanilla` tụt xuống **39.74%**).
  - Khía cạnh phổ biến (Joint Macro-F1): `classical_svm` **78.32%** $\to$ `bilstm_attention` **85.34%** $\to$ `phobert_multitask` **87.29%**.
- **Ba phát hiện ngôn ngữ học đắt giá**:
  1. **Mệnh đề tương phản trái chiều** là "thuốc thử vàng" phân tầng mô hình: Tầng 1 tụt giảm nghiêm trọng từ 75.22% xuống **68.67%**, trong khi Tầng 2 (`81.45%`, **+12.78%**) và Tầng 3 (`82.23%`, **+13.56%**) gần như giữ vững phong độ nhờ Attention tách biệt từng mệnh đề.
  2. **Độ dài câu và phụ thuộc xa**: Khi câu dài $> 44$ từ, Tầng 1 mất tới **−11.90%** so với câu ngắn (80.94% $\to$ 69.04%), trong khi Tầng 3 chỉ giảm **−5.66%** (86.90% $\to$ 81.24%).
  3. **Câu đơn khía cạnh (`single_aspect`, n=290)**: Đạt F1 thấp nhất trên mọi mô hình (`61.54%` $\to$ `76.35%`) vì các câu rất ngắn hoặc hàm ý mơ hồ dễ gây dự đoán thừa (*False Positive Aspect*) cho `GENERAL`.

### 8.2. Ma trận Nhầm lẫn 4 Lớp & Phân rã Loại Lỗi qua 3 Tầng

![Ma trận nhầm lẫn 4 lớp và phân rã lỗi ABSA](outputs/figures/confusion_matrix_best.png)

| Mô hình | Tổng số lỗi ô (trên 22,240 ô) | Bỏ sót Khía cạnh (AD FN) | Dự đoán thừa (AD FP) | Nhầm lớp `Neutral` | **Đảo ngược Cực tính (`Pos ↔ Neg`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `classical_svm` | **2,561** | 612 (23.9%) | 1,066 (41.6%) | 532 (20.8%) | **351 (13.7%)** |
| `bilstm_attention` | **1,876** (−26.7%) | 554 (29.5%) | 733 (39.1%) | 476 (25.4%) | **113 (6.0%)** |
| `phobert_vanilla` | **2,027** (−20.9%) | 646 (31.9%) | 716 (35.3%) | 500 (24.7%) | 165 (8.1%) |
| **`phobert_multitask`** | **1,599 (−37.6%)** | 572 (35.8%) | **562 (35.1%)** | **398 (24.9%)** | **67 (4.2%, −80.9%)** |

Trên `phobert_multitask`, **70.9%** tổng số lỗi còn lại là lỗi ranh giới phát hiện khía cạnh (AD FN + AD FP = 1,134 lỗi), **24.9%** là nhầm lẫn ranh giới lớp `Neutral` (398 lỗi), và chỉ còn **4.2%** (67/22,240 ô — tương đương **0.30%**) là lỗi đảo ngược cực tính `Pos ↔ Neg` (29 `Neg→Pos` và 38 `Pos→Neg`).

### 8.3. Phân tích Định tính 7 Ví dụ Bình luận Thực tế từ Tập Test UIT-ViSFD

#### A. Các ca điển hình Tầng 3 (`phobert_multitask`) vượt trội Tầng 1 & Tầng 2

1. **Ví dụ #1 — Thành ngữ phủ định kép tiếng Việt (Test `ID=926`, 4★)**:
   > *"Máy xài tốt, đẹp nhưng cho 4 sao vì bắt sóng quá yếu và vân tay k đc nhạy. Nhân viên của tgdd thứ 2 thì k ở đâu thứ nhất"*
   - **Gold**: `{DESIGN: Pos, FEATURES: Neg, GENERAL: Pos, SER&ACC: Pos}`
   - **SVM (T1)**: Bỏ sót `GENERAL`.
   - **BiLSTM+Attn (T2)**: Bị từ phủ định `k` (`không`) trong thành ngữ *"thứ 2 thì k ở đâu thứ nhất"* đánh lừa, dự đoán sai **`SER&ACC: Negative`**.
   - **PhoBERT Multi-Task (T3)**: **Đúng 100% (4/4)** — hiểu đúng ngữ nghĩa khen ngợi của thành ngữ tiếng Việt.

2. **Ví dụ #2 — Mệnh đề tương phản dài với 4 khía cạnh khen và 1 khía cạnh chê dịch vụ (Test `ID=1110`, 1★)**:
   > *"Mới mua đt hôm thứ 6, điện thoại khá mượt, pin tốt, kiểu dáng sang trọng. Nói chung đánh giá ban đầu về máy khá ok song cho 1 sao vì thái độ phục vụ của nhân viên. Tư vấn kiểu quát vào mặt, không hài lòng chút nào."*
   - **Gold**: `{BATTERY: Pos, DESIGN: Pos, GENERAL: Pos, PERFORMANCE: Pos, SER&ACC: Neg}`
   - **SVM (T1) & BiLSTM+Attn (T2)**: Cả hai đều bị áp đảo bởi 4 mệnh đề khen trước đó nên dự đoán sai **`SER&ACC: Positive`**.
   - **PhoBERT Multi-Task (T3)**: **Đúng 100% (5/5)** — tách chuẩn xác liên từ tương phản ít gặp *"song"* cùng cụm *"quát vào mặt, không hài lòng"*.

3. **Ví dụ #3 — Bình luận dày đặc 6 khía cạnh + teencode (`đc`, `ko`) + lỗi chính tả (`youtobe`) (Test `ID=915`, 4★)**:
   > *"Mới mua đc 3 ngày. Cảm nhận máy tạm ổn thôi do bắt wifi ko mạnh lắm. Màn hình đẹp, chạy mượt nhanh khỏi chê. Nhưng pin ko tương xứng với 4.000, do mình ko chơi game xem ít youtobe mà ngày nào cũng phải sạc. Lúc sạc máy nóng kinh khủng. Cho 4 sao ủng hộ hàng việt."*
   - **Gold**: `{BATTERY: Neg, FEATURES: Neg, GENERAL: Neu, PERFORMANCE: Pos, SCREEN: Pos, SER&ACC: Pos}`
   - **SVM (T1)**: Đảo ngược cực tính **`BATTERY: Pos`** và **`FEATURES: Pos`** (lan truyền cực tính từ *"đẹp, mượt, nhanh"*) và bỏ sót `GENERAL`.
   - **BiLSTM+Attn (T2)**: Đúng 5/6 khía cạnh (kể cả `GENERAL: Neutral`), chỉ bỏ sót khía cạnh ẩn ý `SER&ACC` (*"ủng hộ hàng việt"*).
   - **PhoBERT Multi-Task (T3)**: **Đúng 100% (6/6)**.

4. **Ví dụ #4 — Khía cạnh cực hiếm `STORAGE` + cảm xúc `PERFORMANCE: Neutral` biến đổi theo thời gian (Test `ID=1213`, 4★)**:
   > *"Pin không đc như kì vọng... Ban đầu chơi game rất mượt k giật lag, nhưng về sau thì cảm ứng k nhạy lắm... Điểm cộng là ngoại hình được, camera net, chụp ảnh đẹp, bộ lưu trữ lớn, xử lý nhanh"*
   - **Gold**: `{BATTERY: Neg, CAMERA: Pos, DESIGN: Pos, FEATURES: Neg, PERFORMANCE: Neu, STORAGE: Pos}`
   - **SVM (T1)**: Bỏ sót hoàn toàn **`STORAGE`**, đoán nhầm `PERFORMANCE: Pos` và tạo ảo giác `GENERAL: Pos`.
   - **BiLSTM+Attn (T2) & PhoBERT Multi-Task (T3)**: Cả hai đều **đúng 100% (6/6)**, bắt trọn **`STORAGE: Positive`** (*"bộ lưu trữ lớn"*) và trung hòa chính xác **`PERFORMANCE: Neutral`**.

#### B. Các ca khó cả 3 tầng cùng mắc lỗi (Trần ngôn ngữ học hiện tại)

5. **Ví dụ #5 — Nhập nhằng ranh giới phân loại khía cạnh `BATTERY` vs `SER&ACC` (Test `ID=910`, 5★)**:
   > *"Máy rất cân bằng , chỉ tiếc chụp đêm k đc đẹp và cáp sạc chưa đc nâng cấp lên USB Type C . nhưng bù lại vẫn có sạc nhanh . tạm chấp nhận đc :)"*
   - **Gold**: `{CAMERA: Neg, GENERAL: Pos, SER&ACC: Neg}`
   - **PhoBERT (T3)**: `{BATTERY: Neu, CAMERA: Neg, GENERAL: Pos}` (BiLSTM và SVM cũng đều gán sang `BATTERY`).
   - **Chẩn đoán**: Từ *"cáp sạc"* vừa thuộc phụ kiện (`SER&ACC`) vừa thuộc hệ thống sạc (`BATTERY`), kết hợp với *"sạc nhanh"* ngay sau khiến cả 3 mô hình ánh xạ sang `BATTERY` thay vì `SER&ACC`.

6. **Ví dụ #6 — Ranh giới chủ quan `Positive` vs `Neutral` ở lối nói giảm tiếng Việt (*Hedging*) (Test `ID=436`, 4★)**:
   > *"Mn bảo loa rè nhưng mình dùng loa cũng ok mà. Đâu như mn nói. Cam chụp cũng được, máy cũng khá mượt, pin cũng ổn. Mỗi tội bộ nhớ hơi nhỏ."*
   - **Gold**: `{BATTERY: Pos, CAMERA: Pos, FEATURES: Pos, GENERAL: Pos, PERFORMANCE: Pos, STORAGE: Neg}`
   - **PhoBERT (T3)**: Bắt chính xác `STORAGE: Neg` và `CAMERA: Pos`, nhưng gán `BATTERY/FEATURES/PERFORMANCE` thành **`Neutral`** (BiLSTM cũng gán `Neutral`).
   - **Chẩn đoán**: Các cấu trúc rào đón *"cũng ok"*, *"cũng được"*, *"cũng khá mượt"*, *"cũng ổn"* trong tiếng Việt nằm ngay ranh giới mờ giữa khen nhẹ (`Positive`) và trung tính (`Neutral`), ngay cả giữa các người gán nhãn cũng dễ có sai khác (*inter-annotator disagreement*).

7. **Ví dụ #7 — Cảm xúc trái chiều bên trong cùng một khía cạnh (Intra-Aspect Mixed Sentiment) (Test `ID=383`, 4★)**:
   > *"...pin cực kì trâu 4000 mà như 4200 4500, mặc dù bị nhân viên lừa mua máy này nhưng thấy ok ... chỉ tiếc là k có sạc nhanh vs chip k đc mạnh lắm"*
   - **Gold**: `{BATTERY: Neu, GENERAL: Pos, PERFORMANCE: Neu, SER&ACC: Neg}`
   - **PhoBERT (T3)**: `{BATTERY: Neg, GENERAL: Pos, PERFORMANCE: Neu}` (bỏ sót `SER&ACC` do ngữ cảnh dài và nghiêng `BATTERY` sang `Negative`).
   - **Chẩn đoán**: Khía cạnh `BATTERY` vừa được khen mạnh (*"pin cực kì trâu"*) vừa bị chê ở cuối câu (*"k có sạc nhanh"*); nhãn tổng hợp của người gán là `Neutral`, nhưng mô hình bị chi phối bởi mệnh đề phủ định đặt gần cuối câu.

---

## 9. Phân tích Khả năng Diễn giải Attention (XAI & Interpretability)

Một ưu điểm nổi bật của đồ án là cả 3 tầng đều hỗ trợ cơ chế giải thích dự đoán theo từng khía cạnh (trực quan hóa trực tiếp trên Tab 2 của ứng dụng Streamlit):
- **Tầng 1 (Classical SVM)**: Trả về trọng số tuyến tính đóng góp cao nhất ($w_j \cdot x_j$) theo từng n-gram từ/ký tự cho giai đoạn AD và giai đoạn Polarity.
- **Tầng 2 (`bilstm_attention`) & Tầng 3 (`phobert_multitask`)**: Trả về phân phối trọng số chú ý chuẩn hóa $\alpha_{a,t}$ ($\sum_t \alpha_{a,t} = 1.0$, sai số chuẩn hóa $= 0.0$; ở PhoBERT, các subword `@@` của fastBPE được gộp lại thành trọng số cấp từ hoàn chỉnh qua `merge_subword_attention`).

### Minh họa Định lượng trên 2 Câu Kiểm chứng Tương phản & Phủ định (`bilstm_attention_samples.json` & `phobert_multitask`)

**Câu 1**: *"Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ"*
- **`bilstm_attention`** (dự đoán đúng 10/10 khía cạnh):
  - `BATTERY` $\to$ **Positive** (92.14%): dồn **94.81%** khối lượng chú ý vào đúng 2 từ khóa **`trâu` (0.5385)** + **`Pin` (0.4096)**; trọng số trên phần mệnh đề camera (`camera chụp đêm quá tệ`) đều `< 0.00003`!
  - `SCREEN` $\to$ **Positive** (95.17%): dồn **79.31%** vào **`màn` (0.4717)** + **`đẹp` (0.3214)** (và `nhưng` 0.1037 làm ranh giới mệnh đề).
  - `CAMERA` $\to$ **Negative** (68.68%): dồn **98.45%** vào trọn cụm **`đêm` (0.2272)**, **`chụp` (0.2209)**, **`quá` (0.1903)**, **`camera` (0.1892)**, **`tệ` (0.1569)** — hoàn toàn phớt lờ *"Pin trâu, màn đẹp"* (`< 0.003`).
- **`phobert_multitask`** (dự đoán đúng 10/10 khía cạnh với độ tin cậy cao hơn ở `CAMERA`):
  - `BATTERY` $\to$ **Positive (85.7%)**: tập trung **85.5%** vào `trâu` và `Pin`.
  - `SCREEN` $\to$ **Positive (91.3%)**: tập trung vào `màn_hình` và `đẹp`.
  - `CAMERA` $\to$ **Negative (82.0%)**: tập trung vào `camera`, `chụp`, `quá`, `tệ`.

**Câu 2**: *"Máy thiết kế đẹp nhưng chơi game không hề mượt, rất hay bị giật lag"* (`bilstm_attention_samples.json`)
- `DESIGN` $\to$ **Positive (94.43%)**: dồn **92.65%** trọng số vào **`Máy_thiết_kế` (0.5169)** và **`đẹp` (0.4096)**.
- `PERFORMANCE` $\to$ **Negative (74.73%)**: tập trung đồng thời vào cấu trúc phủ định **`mượt` (0.1778)** + **`hề` (0.1694)** + **`không` (0.1509)** + **`game` (0.1256)**, chứng minh mô hình tự học được phạm vi tác động của từ phủ định tiếng Việt *"không hề mượt"*.

---

## 10. Ứng dụng Demo Tương tác & Hướng Phát triển Tương lai

### 10.1. Ứng dụng Demo Trực quan (`app/streamlit_app.py`)
Hệ thống cung cấp ứng dụng web **Streamlit** tích hợp `UnifiedABSAPredictor` (nạp lười các checkpoint đã huấn luyện) gồm 4 tab học thuật:
1. **Tab 1 — Dự đoán & So sánh 3 Tầng**: Kiểm thử trực tiếp câu tiếng Việt tự do hoặc 6 kịch bản ngôn ngữ học dựng sẵn, soi vết tiền xử lý 7 bước và đối chiếu bảng dự đoán + độ trễ của SVM / BiLSTM+Attn / PhoBERT Multi-Task.
2. **Tab 2 — Trực quan hóa Attention & XAI**: Hiển thị heatmap tô màu trực tiếp trên chuỗi token theo từng khía cạnh cho BiLSTM & PhoBERT, đối sánh với top đặc trưng TF-IDF của SVM.
3. **Tab 3 — Bảng Tổng kết & Ablation Study**: Biểu đồ Plotly tương tác từ `comparison_summary.json` và `classical_ablation.json`.
4. **Tab 4 — Khám phá Lỗi Ngôn ngữ học**: Lọc các mẫu lỗi thực tế từ `error_analysis.json` theo 12 lát cắt ngôn ngữ học và xem đối chiếu Gold vs 3 tầng.

### 10.2. Hạn chế và Hướng Phát triển Tương lai
1. **Huấn luyện đầy đủ mô hình sinh chuỗi `ViT5-base` & `PhoBERT-large`**: Khi có hạ tầng GPU $\ge 12$–24 GB VRAM, mở băng toàn bộ 12 tầng PhoBERT-v2 / 24 tầng PhoBERT-large và fine-tune đầy đủ mô-đun `ViT5Seq2SeqABSA` đã xây dựng để so sánh trực diện giữa mô hình phân biệt (*discriminative*) và mô hình sinh (*generative*).
2. **Tăng cường dữ liệu thuần NLP cho khía cạnh đuôi dài (`STORAGE`) và lớp `Neutral`**: Áp dụng *aspect-preserving back-translation* hoặc thay thế đồng nghĩa có kiểm soát cho `STORAGE` (chỉ có 91 mẫu Train) và thử nghiệm hàm mất mát *Ordinal / Earth Mover's Loss* phản ánh đúng thứ tự tuyến tính `Negative < Neutral < Positive` để thu hẹp 398 lỗi nhầm lớp `Neutral`.
3. **Mở rộng sang trích xuất bộ ba Aspect–Opinion–Sentiment (ASTE) & liên miền VLSP-2018**: Kết hợp `src/data/vlsp_adapter.py` để đánh giá khả năng chuyển giao tri thức đa miền (*cross-domain transfer*) từ UIT-ViSFD (điện thoại) sang VLSP-2018 (nhà hàng, khách sạn).
4. **Chưng cất tri thức (Knowledge Distillation)**: Chưng cất xác suất mềm từ `phobert_multitask` (137M tham số, 84.64% F1) sang `bilstm_attention` (3.99M tham số, 9.37 ms/mẫu) để đạt độ chính xác tiệm cận Transformer ở tốc độ thời gian thực trên thiết bị biên.

---

## 11. Tài liệu Tham khảo (References)

1. Luc Phan, et al. (2021). *SA2SL: From Aspect-Based Sentiment Analysis to Social Listening System for Business Intelligence* (UIT-ViSFD Dataset). **KSEM 2021** / UIT-NLP (`LuongPhan/UIT-ViSFD`).
2. Dat Quoc Nguyen & Anh Tuan Nguyen (2020). *PhoBERT: Pre-trained language models for Vietnamese*. **Findings of EMNLP 2020**, pp. 1037–1042.
3. Long Phan, et al. (2022). *ViT5: Pretrained Text-to-Text Transformer for Vietnamese Language Generation*. **NAACL-HLT 2022 Student Research Workshop**, pp. 136–142.
4. Huyen Trang Phan, et al. (2018). *VLSP 2018 Shared Task: Sentiment Analysis (Aspect-Based Sentiment Analysis for Vietnamese)*. **Journal of Computer Science and Cybernetics (VLSP 2018)**.
5. Dzmitry Bahdanau, Kyunghyun Cho & Yoshua Bengio (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. **ICLR 2015**.
6. Tsung-Yi Lin, Priya Goyal, Ross Girshick, Kaiming He & Piotr Dollár (2017). *Focal Loss for Dense Object Detection*. **ICCV 2017**, pp. 2980–2988.
7. Hiroshi Inoue (2019). *Multi-Sample Dropout for Accelerated Training and Better Generalization*. **arXiv:1905.09788**.
8. Quinn McNemar (1947). *Note on the sampling error of the difference between correlated proportions or percentages*. **Psychometrika**, 12(2), 153–157.
