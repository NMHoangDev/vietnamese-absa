# Hiểu Vietnamese ABSA từ A đến Z

> Tài liệu dành cho người mới bắt đầu, dựa trên mã nguồn và artifact trong repo `vietnamese-absa` đang có tại máy này. Bạn không cần biết học sâu trước khi đọc. Các kết quả thực nghiệm được ghi rõ là kết quả lưu trong repo, không phải kết quả vừa được tái huấn luyện hoặc đo lại trên máy của bạn.

## Mục lục

1. [Cách đọc và mục tiêu](#1-cách-đọc-và-mục-tiêu)
2. [Project giải quyết vấn đề gì?](#2-project-giải-quyết-vấn-đề-gì)
3. [Các khái niệm nền tảng](#3-các-khái-niệm-nền-tảng)
4. [Đầu vào và đầu ra chính xác](#4-đầu-vào-và-đầu-ra-chính-xác)
5. [Dữ liệu UIT-ViSFD](#5-dữ-liệu-uit-visfd)
6. [Tiền xử lý tiếng Việt](#6-tiền-xử-lý-tiếng-việt)
7. [Tầng 1: SVM và Logistic Regression](#7-tầng-1-svm-và-logistic-regression)
8. [Tầng 2: BiLSTM và Attention](#8-tầng-2-bilstm-và-attention)
9. [Tầng 3: PhoBERT Multi-task](#9-tầng-3-phobert-multi-task)
10. [Huấn luyện diễn ra thế nào?](#10-huấn-luyện-diễn-ra-thế-nào)
11. [Đánh giá mô hình](#11-đánh-giá-mô-hình)
12. [Kết quả và cách diễn giải](#12-kết-quả-và-cách-diễn-giải)
13. [Bản đồ thư mục và code](#13-bản-đồ-thư-mục-và-code)
14. [Theo dấu một câu qua hệ thống](#14-theo-dấu-một-câu-qua-hệ-thống)
15. [Cài đặt và chạy demo](#15-cài-đặt-và-chạy-demo)
16. [Sử dụng 4 tab](#16-sử-dụng-4-tab)
17. [Tự huấn luyện và tái lập](#17-tự-huấn-luyện-và-tái-lập)
18. [Kiểm thử và xử lý lỗi](#18-kiểm-thử-và-xử-lý-lỗi)
19. [Giới hạn và điểm cần hiểu đúng](#19-giới-hạn-và-điểm-cần-hiểu-đúng)
20. [Demo và câu hỏi bảo vệ](#20-demo-và-câu-hỏi-bảo-vệ)
21. [Lộ trình tự học và bảng thuật ngữ](#21-lộ-trình-tự-học-và-bảng-thuật-ngữ)

## 1. Cách đọc và mục tiêu

Hãy đọc tài liệu theo ba lượt:

- **Lượt 1:** phần 2–6 để hiểu bài toán và dữ liệu.
- **Lượt 2:** phần 7–12 để hiểu mô hình học gì, dự đoán thế nào và được đánh giá ra sao.
- **Lượt 3:** phần 13–20, vừa đọc vừa mở code và chạy demo.

Sau khi đọc, bạn nên tự trả lời được: đầu vào là gì, nhãn đến từ đâu, ba mô hình khác nhau ở đâu, checkpoint là gì, F1 đo điều gì, và vì sao mô hình đôi khi sai.

Phạm vi chính là **ABSA trên review điện thoại tiếng Việt và demo Streamlit**. Một số báo cáo/hình trong repo còn nhắc sản phẩm ViPulse; chúng không phải điều kiện để chạy ứng dụng ABSA này.

## 2. Project giải quyết vấn đề gì?

Đọc câu sau:

> Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ.

Nếu chỉ gán một nhãn cho cả câu, ta phải chọn tích cực, tiêu cực hoặc trung lập. Chọn nhãn nào cũng làm mất một phần thông tin.

ABSA là **Aspect-Based Sentiment Analysis**, tức phân tích cảm xúc theo khía cạnh. Thay vì chỉ hỏi “khách có thích điện thoại không?”, ta hỏi “khách nói gì về pin, màn hình, camera… và thái độ đối với từng phần là gì?”.

Với câu trên, cách hiểu mong muốn là:

| Khía cạnh | Bằng chứng trong câu | Nhãn mong muốn |
|---|---|---|
| Pin | Pin trâu | Positive |
| Màn hình | màn đẹp | Positive |
| Camera | chụp đêm quá tệ | Negative |
| Bộ nhớ | Không được nhắc tới | None |

Đây là ví dụ giải thích bài toán, không phải cam kết mọi mô hình đều dự đoán đúng như bảng.

Project triển khai **ba họ kiến trúc để so sánh**: học máy cổ điển, mạng chuỗi BiLSTM và Transformer PhoBERT. Cùng một câu có thể được đưa qua cả ba. Từ “tầng” ở đây không có nghĩa SVM chạy xong rồi tự chuyển câu khó cho BiLSTM/PhoBERT; repo này không triển khai cascade định tuyến như vậy.

## 3. Các khái niệm nền tảng

### 3.1. NLP, Machine Learning và Deep Learning

**NLP** là xử lý ngôn ngữ tự nhiên bằng máy tính: phân loại văn bản, tách từ, dịch, hỏi đáp, phân tích cảm xúc…

**Machine Learning**, hay học máy, là cách học quy luật từ ví dụ. Ta đưa nhiều review kèm đáp án vào thuật toán. Thuật toán điều chỉnh tham số để dự đoán tốt hơn trên dữ liệu chưa gặp.

**Deep Learning**, hay học sâu, dùng mạng neural nhiều lớp để học biểu diễn. BiLSTM và PhoBERT thuộc nhóm này. SVM là học máy cổ điển.

### 3.2. Học có giám sát

Một ví dụ gồm hai phần:

```text
X: "Pin tụt nhanh"
y: BATTERY = Negative
```

`X` là đầu vào. `y` là nhãn đúng do bộ dữ liệu cung cấp, còn gọi là **gold label** hoặc ground truth. Đầu ra mô hình là `y_pred`, khác với nhãn thật `y_true`.

Đây là học có giám sát vì quá trình học được hướng dẫn bằng nhãn. Mô hình không tự biết thế nào là đáp án đúng nếu dữ liệu không cung cấp tiêu chuẩn.

### 3.3. Train, inference và checkpoint

| Khái niệm | Hiểu đơn giản | Có thay đổi trọng số không? |
|---|---|---|
| Training | Học từ ví dụ có đáp án | Có |
| Inference | Áp dụng mô hình đã học cho câu mới | Thông thường không |
| Evaluation | So dự đoán với đáp án trên một tập dữ liệu | Không cập nhật trọng số |
| Checkpoint | File lưu trạng thái mô hình đã học | Là kết quả lưu xuống đĩa |

`train_bilstm.py` là **code dạy mô hình**. `model.pt` là **kết quả sau khi dạy**. Có code train không có nghĩa đã có checkpoint; có checkpoint tải từ tác giả không có nghĩa bạn đã tự chạy huấn luyện.

### 3.4. Model, parameter và hyperparameter

- **Model:** hàm biến đầu vào thành dự đoán.
- **Parameter:** giá trị được học, chẳng hạn trọng số neural hoặc hệ số SVM.
- **Hyperparameter:** lựa chọn cấu hình như số tầng LSTM, learning rate, batch size.
- **Feature:** thông tin đầu vào dạng số, ví dụ TF-IDF của cụm “pin trâu”.
- **Embedding:** vector số tương đối ngắn biểu diễn từ hoặc token.

## 4. Đầu vào và đầu ra chính xác

Quy ước trung tâm nằm trong [src/config.py](src/config.py). Toàn bộ pipeline phải dùng cùng thứ tự sau:

| Vị trí trong vector (bắt đầu từ 0) | Mã | Ý nghĩa |
|---|---|---|
| 0 | BATTERY | Pin và sạc |
| 1 | CAMERA | Camera |
| 2 | DESIGN | Thiết kế |
| 3 | FEATURES | Tính năng |
| 4 | GENERAL | Nhận xét tổng quan |
| 5 | PERFORMANCE | Hiệu năng |
| 6 | PRICE | Giá cả |
| 7 | SCREEN | Màn hình |
| 8 | SER&ACC | Dịch vụ và phụ kiện |
| 9 | STORAGE | Bộ nhớ |

Mỗi khía cạnh nhận đúng một trong bốn nhãn:

```text
0 = None      : không đề cập
1 = Negative  : tiêu cực
2 = Neutral   : có đề cập nhưng trung lập
3 = Positive  : tích cực
```

**None khác Neutral.** “Camera của máy là 50 MP” có thể là nhận xét trung lập về camera. “Pin dùng được lâu” không nói về camera, nên CAMERA là None.

Vector minh họa của câu ở phần 2:

```text
[3, 1, 0, 0, 0, 0, 0, 3, 0, 0]
 pin cam             màn
```

Đổi nhầm thứ tự cột là lỗi nghiêm trọng: điểm camera có thể bị hiểu thành thiết kế.

Mô hình còn có thể trả về bốn xác suất cho mỗi khía cạnh, ví dụ:

```text
BATTERY: [0.05, 0.10, 0.15, 0.70]
          None  Neg   Neu   Pos
```

Đây là ví dụ giả định. Xác suất mô hình không phải sự bảo đảm: giá trị 0.70 không tự chứng minh độ đúng thực tế là 70%.

Trong mạng neural, kích thước thường được viết `[B, A, C]`:

- `B`: số câu trong một batch.
- `A = 10`: số khía cạnh.
- `C = 4`: số nhãn mỗi khía cạnh.

Một review có nhiều khía cạnh hoạt động đồng thời. Có thể mô tả bài toán là **phát hiện khía cạnh đa nhãn**, kết hợp **phân loại cảm xúc nhiều lớp cho từng khía cạnh**. Đây là phân loại danh mục khía cạnh cố định, không phải tìm chính xác vị trí mọi cụm aspect trong câu như tác vụ gán nhãn từng token.

## 5. Dữ liệu UIT-ViSFD

### 5.1. Bộ dữ liệu dùng để làm gì?

UIT-ViSFD là bộ review điện thoại tiếng Việt mà project dùng để huấn luyện và đánh giá. Repo có cả CSV gốc, dữ liệu xử lý và thống kê EDA.

| Tập | Số review | Vai trò |
|---|---:|---|
| Train | 7.786 | Học trọng số và xây dựng từ vựng/đặc trưng |
| Dev | 1.112 | Chọn cấu hình, checkpoint tốt nhất và ngưỡng |
| Test | 2.224 | Đánh giá cuối cùng |
| Tổng | 11.122 | Tổng ba tập |

Đừng dùng Test để liên tục chọn cấu hình rồi vẫn gọi đó là kết quả độc lập. Khi đã dùng đáp án Test để quyết định thiết kế, bạn làm suy yếu ý nghĩa kiểm thử.

### 5.2. Dạng gốc và dạng xử lý

Trong CSV gốc có nội dung review và nhãn dạng:

```text
{BATTERY#Positive};{CAMERA#Negative};
```

[src/data/download.py](src/data/download.py) đọc các tag này thành từ điển và vector 10 phần tử. Nhãn `{OTHERS}` không tương ứng với 10 khía cạnh nên có thể tạo vector toàn 0.

JSONL là định dạng mỗi dòng là một đối tượng JSON độc lập. Ví dụ **minh họa schema**, không phải trích nguyên một mẫu của dataset:

```json
{"id": 1, "text": "pin ko trâu", "text_norm": "pin không trâu", "text_segmented": "pin không trâu", "labels": {"BATTERY": 1, "CAMERA": 0, "DESIGN": 0, "FEATURES": 0, "GENERAL": 0, "PERFORMANCE": 0, "PRICE": 0, "SCREEN": 0, "SER&ACC": 0, "STORAGE": 0}, "label_vector": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0], "n_stars": 2}
```

`n_stars` là điểm sao đi kèm; đầu vào của ba mô hình ABSA chính là văn bản. Đừng nhầm mô hình đang đọc sao để suy ra cảm xúc.

### 5.3. EDA và mất cân bằng dữ liệu

**EDA** là phân tích khám phá: đếm số câu, nhãn, độ dài, teencode, khía cạnh phổ biến/hiếm. Xem [data/processed/eda_stats.json](data/processed/eda_stats.json).

Ví dụ GENERAL được nhắc nhiều, STORAGE rất ít. Nếu một mô hình luôn dự đoán None cho STORAGE, nó có thể đạt tỷ lệ đúng theo ô khá cao nhưng không giúp phát hiện một review nào về bộ nhớ.

Đó là lý do project dùng trọng số lớp, loss phù hợp, ngưỡng riêng từng khía cạnh và nhiều độ đo ngoài accuracy.

### 5.4. Rò rỉ dữ liệu

Rò rỉ là khi thông tin từ phần đánh giá lọt vào quá trình học/chọn mô hình. Ví dụ học bộ từ vựng TF-IDF trên cả Train và Test, hoặc dùng Test để chỉnh ngưỡng.

Báo cáo repo nêu không có trùng raw text chính xác giữa ba tập. Điều này không chứng minh mọi dạng rò rỉ đã bị loại: vẫn phải xét câu gần trùng, dữ liệu chuẩn hóa trùng, nguồn thu thập và cách fit đặc trưng.

## 6. Tiền xử lý tiếng Việt

Mã chính: [src/data/preprocess.py](src/data/preprocess.py), từ điển tại [src/data/teencode.py](src/data/teencode.py).

Máy tính không tự hiểu `ko`, `không`, `k` là các biến thể gần nghĩa. Chuẩn hóa giúp giảm số dạng mà mô hình phải học, nhưng làm quá mạnh có thể xóa mất ý nghĩa.

### 6.1. Bảy bước

| Bước | Việc làm | Ví dụ / lý do |
|---|---|---|
| 1 | Unicode NFC, dọn khoảng trắng/URL | Hai chuỗi nhìn giống nhau có thể có mã Unicode khác nhau |
| 2 | Chuẩn hóa vị trí dấu thanh | `hoà` → `hòa`, có quy tắc bảo vệ các âm hợp lệ |
| 3 | Đổi emoji/emoticon thành token | `😭` → `emoji_neg` |
| 4 | Rút gọn ký tự kéo dài | `đẹpppppp` → `đẹp` |
| 5 | Chuẩn hóa teencode | `ko` → `không`, `đt` → `điện thoại` |
| 6 | Tùy chọn chuyển chữ thường | Mặc định pipeline bảo toàn hoa/thường |
| 7 | Tách từ bằng PyVi | `màn hình` có thể thành `màn_hình` |

Từ điển trong tài liệu repo mô tả 247 mục đơn và 93 cụm từ. Số mục này là thiết kế của project, không có nghĩa đã bao phủ mọi kiểu viết tiếng Việt.

### 6.2. Vì sao cần tách từ?

Khoảng trắng tiếng Việt thường ngăn âm tiết, không luôn ngăn từ. “Điện thoại” là một từ ghép dù có khoảng trắng. Nối thành `điện_thoại` giúp biểu diễn phù hợp với mô hình và tokenizer PhoBERT.

**PyVi word segmentation khác tokenizer subword của PhoBERT.** Một bước nhận diện từ ghép tiếng Việt; bước sau có thể chia từ thành các mảnh token để đưa vào Transformer.

### 6.3. Ví dụ một câu đi qua pipeline

```text
Gốc:
Đt đẹpppp nhưng pin ko trâu 😭

Rút gọn:
Đt đẹp nhưng pin ko trâu 😭

Chuẩn hóa:
Điện thoại đẹp nhưng pin không trâu emoji_neg

Tách từ:
Điện_thoại đẹp nhưng pin không trâu emoji_neg
```

Đây là minh họa. Cách viết hoa hoặc cách PyVi tách một câu cụ thể có thể khác; Tab 1 cho biết đầu ra thực tế.

### 6.4. Những điều không nên làm máy móc

- Không xóa `không`, `chưa`, `nhưng`: đó là thông tin cảm xúc quan trọng.
- Không xóa hết số: `128GB`, `5000mAh` có ý nghĩa.
- Không coi mọi từ lặp là lỗi; tên hãng/từ tiếng Anh có thể có chữ kép hợp lệ.
- Không thay pipeline sau khi train rồi kỳ vọng checkpoint vẫn hoạt động giống cũ.

Hàm `preprocess_pair()` trả cả `text_norm` và `text_segmented`. Predictor hiển thị trace gom thành bốn nhóm dễ đọc; không mâu thuẫn với bảy thao tác nội bộ.

## 7. Tầng 1: SVM và Logistic Regression

### 7.1. Biến chữ thành số bằng TF-IDF

SVM không đọc trực tiếp chữ như người. Trước hết văn bản được chuyển thành vector đặc trưng.

**Bag of Words** đếm từ, bỏ phần lớn thứ tự. Hai câu có cùng từ nhưng đổi vị trí có thể có vector giống nhau. **N-gram** giữ một phần thứ tự bằng các cụm liên tiếp:

```text
Câu: pin không tốt
Unigram: pin | không | tốt
Bigram: pin không | không tốt
```

TF-IDF tăng trọng số từ/cụm thường xuất hiện trong một văn bản nhưng ít phổ biến trên toàn bộ tập. Dạng công thức trực giác:

```text
TF-IDF(t, d) = TF(t, d) × IDF(t)
IDF(t) tăng khi từ t hiếm trong tập văn bản.
```

Đừng lấy công thức giản lược này để tính đúng từng số của sklearn: cấu hình thực tế còn có smoothing, chuẩn hóa vector và `sublinear_tf`.

### 7.2. Ba nhóm đặc trưng trong repo

Mã tại [src/models/classical/features.py](src/models/classical/features.py):

- Word TF-IDF n-gram `(1, 2)`.
- Char TF-IDF `char_wb`, n-gram `(3, 5)`: các mảnh ký tự bên trong ranh giới từ, hữu ích với biến thể chữ.
- 36 đặc trưng ngôn ngữ: phủ định, tương phản, từ khóa khía cạnh, tín hiệu cảm xúc, độ dài…

`FeatureUnion` ghép các nhóm vector. Checkpoint SVM hiện ghi nhận **48.542 đặc trưng**, không phải số cố định cho mọi lần train.

Vector này thường **thưa (sparse)**: phần lớn giá trị bằng 0 vì một review chỉ chứa ít từ so với toàn bộ từ vựng.

### 7.3. SVM học gì?

Về trực giác, SVM học một ranh giới để tách các nhóm ví dụ. Với mô hình tuyến tính, điểm số có dạng:

```text
score = w1×x1 + w2×x2 + ... + wn×xn + b
```

`x` là đặc trưng của câu; `w` và `b` là giá trị được học. SVM cố tìm ranh giới có biên phân tách tốt, đồng thời chấp nhận một mức sai số có kiểm soát. Tham số `C` điều chỉnh sự đánh đổi này.

`LinearSVC` không tự cung cấp xác suất theo cùng cách Logistic Regression. Repo dùng `CalibratedClassifierCV` để hiệu chỉnh điểm SVM thành xác suất, khi số mẫu đủ để làm việc đó.

### 7.4. Vì sao tách hai giai đoạn?

Mỗi khía cạnh có:

1. Bộ phát hiện: câu có đề cập khía cạnh không?
2. Bộ cảm xúc: nếu có, đó là Negative, Neutral hay Positive?

Ví dụ với BATTERY:

```text
p_active = 0.8
P(Negative | active) = 0.1
P(Neutral  | active) = 0.2
P(Positive | active) = 0.7

P(None)     = 1 - 0.8 = 0.20
P(Negative) = 0.8×0.1 = 0.08
P(Neutral)  = 0.8×0.2 = 0.16
P(Positive) = 0.8×0.7 = 0.56
```

Đây là tính toán minh họa, tổng bằng 1. Việc tách giúp bộ cảm xúc tập trung vào các mẫu thực sự có nhắc khía cạnh. Repo cũng có baseline phân loại thẳng 4 lớp để đối chứng.

### 7.5. Ngưỡng theo khía cạnh

Không nhất thiết `p_active >= 0.5` mới coi là có đề cập. Project chọn ngưỡng riêng trên Dev. Metadata checkpoint SVM hiện ghi ngưỡng BATTERY 0.33 và STORAGE 0.14.

Hạ ngưỡng thường tăng khả năng bắt được trường hợp hiếm, nhưng cũng có thể tăng báo nhầm. Đây là đánh đổi precision–recall.

### 7.6. Logistic Regression và giải thích đặc trưng

Logistic Regression cũng là mô hình tuyến tính, học trực tiếp xác suất qua hàm logistic/softmax phù hợp. Project dùng nó như một lựa chọn so sánh với SVM.

Giải thích tầng 1 dựa vào đóng góp `x_j × w_j` của đặc trưng. Nó **không phải attention neural**. Với mô hình hai giai đoạn và xác suất đã calibration, đóng góp tuyến tính cũng không nên được diễn giải là phân rã nhân quả chính xác của xác suất cuối cùng.

**Chi tiết thực tế:** [metadata SVM](outputs/models/classical_svm/metadata.json) đang ghi `text_field = text_segmented`. Nếu tài liệu khác nói SVM luôn dùng `text_norm`, hãy ưu tiên cấu hình checkpoint và code predictor cho lần chạy cụ thể.

## 8. Tầng 2: BiLSTM và Attention

### 8.1. Embedding: biểu diễn từ bằng vector dày

Thay vì vector hàng chục nghìn chiều, mỗi từ được ánh xạ sang vector, ví dụ 200 số. Những từ dùng trong ngữ cảnh tương tự có thể học được các biểu diễn gần nhau.

**Word2Vec CBOW** dự đoán từ trung tâm từ ngữ cảnh. **Skip-gram** làm theo chiều ngược lại. **FastText** khai thác thêm các mảnh ký tự để học biểu diễn từ, giúp xử lý một số biến thể hiếm.

Trong repo, hàm `build_embedding_matrix()` hỗ trợ nhiều nguồn: file pretrained, Gensim FastText/Word2Vec nội miền, SVD-PPMI hoặc Xavier ngẫu nhiên. Log [bilstm_attention_history.json](outputs/metrics/bilstm_attention_history.json) ghi lần thực nghiệm lưu sẵn dùng `gensim_fasttext`, 200 chiều.

`gensim` không được liệt kê trong requirements hiện tại. Nếu không có thư viện này, chế độ `auto` có thể chuyển sang phương án khác. Vì vậy chỉ chạy lại lệnh mặc định chưa chắc tái tạo đúng embedding của thí nghiệm cũ.

### 8.2. Từ vựng, OOV và padding

`word_vocab.json` ánh xạ từ sang ID. Từ chưa có gọi là **OOV**, thường đi qua token `<UNK>`. `char_vocab.json` là từ vựng ký tự.

Các câu có độ dài khác nhau nên batch cần chèn `<PAD>`. **Mask** đánh dấu vị trí thật để mô hình không coi padding là từ có nghĩa. Câu quá dài có thể bị cắt theo `max_len`.

### 8.3. Char-CNN

Char-CNN đọc các ký tự trong từng từ, dùng các bộ lọc kích thước 2, 3, 4 để lấy tín hiệu cục bộ. Đây là nhánh neural ký tự, khác với Char TF-IDF tầng 1.

Cấu hình Attention hiện có:

```text
Word embedding: 200 chiều
Char embedding: 32 chiều
3 nhóm kernel × 32 filters = 96 chiều đặc trưng ký tự
Ghép word + char: 296 chiều / token
```

### 8.4. LSTM và BiLSTM

LSTM đọc chuỗi và duy trì trạng thái để giữ/quên thông tin. Các cổng điều tiết giúp học quan hệ qua nhiều bước tốt hơn một mạng hồi quy đơn giản trong nhiều trường hợp.

BiLSTM đọc hai chiều: từ trái sang phải và từ phải sang trái. Biểu diễn tại “pin” vì thế có thể chứa ngữ cảnh trước và sau nó. Cấu hình hiện có 2 tầng, hidden size 192 cho mỗi chiều; đầu ra ghép là 384 chiều/token.

### 8.5. Self-Attention và Aspect Attention

**Self-Attention** cho các vị trí trong câu trao đổi thông tin. Mô hình có thể liên hệ “pin” với “tụt nhanh” dù không nằm sát nhau. Repo có khối Multi-Head Self-Attention với residual, LayerNorm và FFN.

**Aspect Attention** tạo một cách tổng hợp riêng cho mỗi khía cạnh. Có 10 query học được; query BATTERY và CAMERA có thể đặt trọng số khác nhau lên cùng câu.

```text
context_aspect = tổng(alpha_token × hidden_token)
```

`alpha` được chuẩn hóa trên token hợp lệ, thường có tổng gần 1 sau sai số số học. Padding phải có trọng số 0.

BiLSTM dùng dạng additive/Bahdanau attention. Không cần học thuộc công thức ngay: hãy hiểu nó tính mức phù hợp giữa query của khía cạnh và từng token, rồi lấy trung bình có trọng số.

### 8.6. Đầu ra đa nhiệm

Mạng học đồng thời ba đầu ra: Joint 4 lớp, Aspect Detection nhị phân và Polarity 3 lớp. Dự đoán kết hợp phân phối Joint và phân phối ghép từ AD/Polarity.

Checkpoint có `ensemble_beta = 0.5` và ngưỡng riêng từng khía cạnh. Chữ “ensemble” ở đây là trộn các đầu ra trong mô hình, không có nghĩa đang gộp cả SVM và PhoBERT.

### 8.7. MaxPool để làm gì?

`bilstm_maxpool` là biến thể đối chứng dùng tổng hợp max/mean thay cho cơ chế aspect attention của bản chính. So sánh hai bản giúp đánh giá lợi ích của **tập hợp thay đổi kiến trúc**, không tự chứng minh chỉ một thành phần duy nhất gây toàn bộ chênh lệch.

## 9. Tầng 3: PhoBERT Multi-task

### 9.1. Pretraining khác fine-tuning

PhoBERT là backbone ngôn ngữ tiếng Việt đã được VinAI tiền huấn luyện. Project lấy backbone đó, bổ sung các đầu ra ABSA và **fine-tune** trên UIT-ViSFD.

Nói đúng: “fine-tune PhoBERT cho ABSA”. Không nói “tự huấn luyện PhoBERT từ đầu” nếu chỉ thực hiện pipeline này.

Tải model từ Hugging Face là tải tài nguyên, không phải gửi từng câu lên API để nhờ dự đoán. Khi đủ checkpoint, tokenizer và thư viện, suy luận có thể diễn ra trên máy.

### 9.2. Transformer và token theo ngữ cảnh

Transformer dùng attention để xây dựng biểu diễn dựa trên ngữ cảnh. Vector cho một token có thể thay đổi khi câu xung quanh thay đổi. Điều này hữu ích với phủ định, tương phản và từ đa nghĩa.

Tokenizer có thể chia từ thành subword, chẳng hạn một từ hiếm thành nhiều mảnh. PhoBERT dùng quy ước fastBPE với dấu nối mảnh `@@`. Project có hàm gộp attention về cấp từ để hiển thị dễ đọc hơn.

### 9.3. Kiến trúc ABSA bổ sung

```text
Văn bản đã tách từ
  → tokenizer PhoBERT
  → backbone PhoBERT-base-v2
  → tổng hợp có trọng số 4 lớp hidden cuối
  → attention riêng cho 10 khía cạnh
  → kết hợp ngữ cảnh toàn cục có cổng học được
  → ba head: AD, Polarity, Joint
  → trộn xác suất và áp dụng ngưỡng
```

- **Last-4 Weighted Pooling:** học tỷ trọng để kết hợp bốn lớp cuối.
- **Aspect Attention:** query riêng cho mỗi khía cạnh, dạng scaled dot-product.
- **Global fusion:** bổ sung thông tin tổng quan từ CLS/mean bằng một cổng học được.
- **Multi-Sample Dropout:** dùng nhiều mask dropout khi huấn luyện ở head để điều chuẩn.

Trong cấu hình hiện tại: `max_length = 128`, `fusion_alpha = 0.7`. Đây là hệ số trộn đầu ra, không phải độ chính xác 70%.

### 9.4. PhoBERT Vanilla và ViT5

`phobert_vanilla` dùng CLS và một head phân loại 4 lớp, là đối chứng đơn giản hơn bản multi-task.

ViT5 là hướng mở rộng sinh chuỗi, ví dụ sinh `BATTERY#Positive ; CAMERA#Negative`. Repo có serializer/parser và code train, nhưng không có nghĩa đã có checkpoint ViT5 hay kết quả benchmark ViT5 trong bảng bảy mô hình chính.

### 9.5. Những file PhoBERT cần có

```text
outputs/models/phobert_multitask/
├── model_weights.pt
├── absa_config.json
├── backbone_config/config.json
└── tokenizer/
```

Trọng số phải khớp kiến trúc, số khía cạnh và tokenizer. Không đổi tên file PhoBERT gốc thành `model_weights.pt` để thay cho checkpoint ABSA đã fine-tune.

Tại thời điểm viết, file bạn bổ sung có kích thước **549.814.363 byte** và đã đúng đường dẫn. Đây mới là kiểm tra tồn tại, chưa phải kiểm tra nạp thành công. Lần thử qua terminal của trợ lý bị dừng ở Python gốc không tồn tại của `.venv`, trước khi có thể chạy mô hình.

## 10. Huấn luyện diễn ra thế nào?

### 10.1. Một vòng học neural

```text
Lấy batch từ Train
 → forward: tính dự đoán
 → loss: đo sai so với nhãn
 → backward: tính gradient
 → optimizer: cập nhật trọng số
 → lặp lại
```

- **Batch:** nhóm câu xử lý cùng lúc.
- **Epoch:** một lượt đi qua tập huấn luyện.
- **Loss:** hàm phạt sai số, không đồng nhất với F1.
- **Gradient:** tín hiệu cho biết cần thay đổi trọng số theo hướng nào.
- **Learning rate:** độ lớn bước cập nhật.

SVM/LogReg cũng tối ưu mục tiêu học, nhưng không dùng toàn bộ vòng học neural này theo cùng cách.

### 10.2. Loss đa nhiệm

BiLSTM/PhoBERT kết hợp mục tiêu Joint, AD và Polarity:

```text
Loss_total = Loss_joint + lambda_AD×Loss_AD + lambda_POL×Loss_POL
```

Polarity loss tập trung vào khía cạnh có nhắc tới trong gold. AD giúp học có/không; Joint giúp học kết quả cuối cùng.

**Class weights** tăng đóng góp tương đối của lớp hiếm. **Focal loss** giảm ảnh hưởng của nhiều ví dụ dễ và tập trung hơn vào ví dụ khó. **Label smoothing** làm nhãn mục tiêu bớt tuyệt đối để điều chuẩn. Các cơ chế này có thể giúp nhưng không bảo đảm luôn tốt hơn.

### 10.3. Tránh overfitting

Overfitting là học rất tốt trên Train nhưng kém trên dữ liệu mới. Project sử dụng các kỹ thuật như dropout, weight decay, chọn checkpoint theo Dev và early stopping.

Early stopping dừng khi chất lượng Dev không cải thiện sau một số lần đánh giá. Không chọn checkpoint tốt nhất dựa trên Test.

### 10.4. Ngưỡng, seed và phần cứng

Ngưỡng AD được tinh chỉnh trên Dev, khác với cập nhật trọng số mạng bằng backpropagation.

`SEED = 42` hỗ trợ tái lập các thao tác ngẫu nhiên. Nó không bảo đảm kết quả giống từng bit giữa mọi GPU, phiên bản thư viện và thuật toán.

Repo hỗ trợ CUDA nếu có và CPU nếu không. Batch lớn cần nhiều RAM/VRAM hơn. Gradient accumulation cộng gradient qua nhiều batch nhỏ; mixed precision giảm bộ nhớ trong một số điều kiện; gradient checkpointing đánh đổi thêm tính toán để giảm VRAM. “Checkpointing” này khác với file checkpoint lưu mô hình.

## 11. Đánh giá mô hình

Mã chuẩn nằm trong [src/evaluation/metrics.py](src/evaluation/metrics.py). Đây là phần cần hiểu để không đọc sai bảng kết quả.

### 11.1. Aspect Detection F1

Chỉ xét khía cạnh có xuất hiện không, chưa xét cảm xúc. Gold BATTERY=Positive, dự đoán BATTERY=Negative vẫn được coi là phát hiện đúng BATTERY ở tác vụ AD.

### 11.2. Joint ABSA F1

Đòi hỏi đúng **cả khía cạnh và cảm xúc**. Ta so tập bộ ba `(review, aspect, polarity)` có nhãn khác None.

Ví dụ gold có ba bộ:

```text
BATTERY=Positive, SCREEN=Positive, CAMERA=Negative
```

Mô hình dự đoán:

```text
BATTERY=Positive, SCREEN=Positive, CAMERA=Positive, PRICE=Negative
```

Khi đó:

- TP = 2: BATTERY và SCREEN đúng.
- FP = 2: CAMERA=Positive sai và PRICE=Negative thừa.
- FN = 1: bỏ lỡ bộ CAMERA=Negative thật.

```text
Precision = TP/(TP+FP) = 2/4 = 0.50
Recall    = TP/(TP+FN) = 2/3 ≈ 0.667
F1        = 2PR/(P+R) ≈ 0.571
```

Đoán sai cảm xúc có thể tạo **một FP và một FN**: sinh ra một bộ sai và bỏ lỡ một bộ đúng.

### 11.3. Micro, Macro và Exact Match

| Độ đo | Cách hiểu |
|---|---|
| Joint Micro-F1 | Gộp TP/FP/FN trên toàn bộ tập rồi tính F1 |
| Joint Macro-F1 | Tính Joint F1 từng khía cạnh rồi lấy trung bình |
| 4-class Macro-F1 | Trung bình F1 các lớp, có tính None, theo cách cài đặt của repo |
| Exact Review Match | Tỷ lệ review mà toàn bộ 10 nhãn đều đúng |

Micro chịu ảnh hưởng mạnh từ các khía cạnh xuất hiện nhiều. Macro khiến khía cạnh hiếm cũng có trọng lượng ngang các khía cạnh khác trong phép trung bình.

**84,64% Joint Micro-F1 không có nghĩa 84,64% review đúng hoàn toàn.** Artifact PhoBERT có Exact Review Match khoảng 50,67%.

### 11.4. Polarity Gold, intersection và oracle

Tên cột dễ gây hiểu nhầm. Trong code hiện tại:

- `given_gold_aspect`: lấy các ô có gold khác None, dùng nhãn dự đoán cuối cùng; nếu mô hình dự đoán None thì vẫn bị tính sai/bỏ lỡ.
- `end_to_end_polarity`: chỉ xét giao các ô mà **cả gold và dự đoán đều active**. Nó bỏ qua nhiều trường hợp phát hiện khía cạnh sai, nên không thay thế Joint F1.
- `oracle_given_gold_from_prob`: khi có xác suất, lấy nhãn tốt nhất trong ba cảm xúc trên các ô gold-active, tạm bỏ quyết định None.

Vì vậy cột mang tên E2E có thể cao hơn cột Gold trong bảng repo. Hãy giải thích tập ô được tính thay vì suy đoán từ tên.

### 11.5. Confusion matrix và McNemar

Confusion matrix đếm gold ở hàng, dự đoán ở cột. Đường chéo là đúng; ô Positive→Negative là một loại lỗi đảo cực tính. Nhiều ô None→None có thể khiến bức tranh tổng thể trông đẹp hơn khả năng nhận biết cảm xúc thực sự.

McNemar so hai mô hình trên **cùng các ví dụ**, chú ý những trường hợp một mô hình đúng còn mô hình kia sai. Repo có mức cell, active cell và review.

P-value nhỏ không phải “xác suất mô hình đúng”, không chứng minh lợi ích kinh doanh, và không tự kiểm định trực tiếp chênh lệch F1. Các ô thuộc cùng một review còn có thể phụ thuộc nhau; nên đọc cả phân tích mức review và quy mô cải thiện, không chỉ p-value.

### 11.6. Ablation và error analysis

**Ablation** là bỏ/đổi một hoặc một nhóm thành phần rồi so sánh. Muốn quy chênh lệch cho một thành phần, cần kiểm soát các điều kiện khác.

**Error analysis** phân tích mô hình sai ở đâu. Repo có 12 lát cắt: tương phản, tương phản kèm cảm xúc trái chiều, phủ định, đa khía cạnh, đơn khía cạnh, teencode, khía cạnh hiếm/phổ biến, độ dài và toàn tập.

Một câu có thể thuộc nhiều lát cắt, nên không cộng số lượng các lát cắt thành tổng dataset. Ngưỡng độ dài thực tế trong code là ngắn ≤22, trung bình 23–44, dài >44 theo số token dùng ở bộ phân tích; một số docstring mô tả cũ có thể khác.

## 12. Kết quả và cách diễn giải

Nguồn: [outputs/metrics/comparison_summary.json](outputs/metrics/comparison_summary.json). Đây là **artifact thực nghiệm đi kèm repo**, chưa được đo lại trong phiên làm việc này.

| Mô hình | Joint Micro-F1 | Exact Review | Độ trễ lưu trong artifact (ms/mẫu) |
|---|---:|---:|---:|
| PhoBERT Multi-task | 84,64% | 50,67% | 54,81 |
| BiLSTM Attention | 81,91% | 44,92% | 9,37 |
| BiLSTM MaxPool | 81,69% | 44,60% | 3,33 |
| PhoBERT Vanilla | 80,08% | 43,44% | 51,23 |
| SVM 2-stage | 75,22% | 32,82% | 3,13 |
| SVM direct 4-class | 74,94% | 33,41% | 2,77 |
| Logistic Regression | 73,60% | 31,79% | 2,65 |

Đọc đúng các con số:

- PhoBERT hơn SVM khoảng **9,42 điểm phần trăm** Joint Micro-F1; không gọi là tăng 9,42% tương đối.
- BiLSTM Attention hơn MaxPool khoảng 0,22 điểm phần trăm; đây là cải thiện nhỏ ở Micro-F1, cần xem thêm Macro, độ trễ và kiểm định.
- PhoBERT Multi-task hơn Vanilla không chỉ khác attention mà khác nhiều thành phần kiến trúc.
- Độ trễ phụ thuộc thiết bị, batch size, warm-up và phạm vi đo. Không hứa máy bạn chạy đúng 54,81 ms.
- Thời gian hiển thị trên UI có thể gồm giải thích, hoặc không gồm cold-load checkpoint; không đồng nhất với mọi benchmark.

## 13. Bản đồ thư mục và code

```text
vietnamese-absa/
├── app/
│   ├── streamlit_app.py          # Ứng dụng 4 tab
│   └── components.py             # HTML/CSS, presets, Plotly, heatmap
├── src/
│   ├── config.py                 # Schema nhãn và đường dẫn
│   ├── data/
│   │   ├── download.py           # Download/kiểm tra CSV, parse nhãn
│   │   ├── dataset.py            # Đọc JSONL, Dataset, tiện ích nhãn
│   │   ├── preprocess.py         # Pipeline chuẩn hóa
│   │   ├── teencode.py           # Từ điển và tín hiệu ngôn ngữ
│   │   └── vlsp_adapter.py       # Đọc/chuyển schema VLSP
│   ├── models/
│   │   ├── classical/            # features.py, model.py
│   │   ├── bilstm/               # vocab.py, model.py, train.py
│   │   └── transformer/          # model.py, train.py, seq2seq_vit5.py
│   ├── inference/predictor.py    # Adapter suy luận thống nhất
│   └── evaluation/
│       ├── metrics.py            # Định nghĩa độ đo và McNemar
│       ├── error_analysis.py     # Lát cắt và phân loại lỗi
│       └── visualizations.py     # Sinh biểu đồ
├── scripts/
│   ├── prepare_data.py
│   ├── train_classical.py
│   ├── train_bilstm.py
│   ├── train_transformer.py
│   ├── evaluate_all.py
│   ├── build_slides.py
│   ├── capture_ui_screenshots.py
│   └── report_builder/           # Sinh và kiểm tra báo cáo
├── data/{raw,processed}/
├── outputs/{models,predictions,metrics,figures,screenshots}/
├── tests/
├── presentation/                 # PPTX, speaker guide, font, preview
├── reports/                      # DOCX/PDF và hình báo cáo
├── README.md
├── REPORT.md
├── ACCEPTANCE_REPORT.md
├── requirements.txt
└── pyproject.toml
```

`src` chứa cách làm; `outputs` chứa kết quả đã làm. `scripts` là cửa vào để chạy các quy trình. `.venv` chứa thư viện Python riêng cho project, không phải code mô hình.

`predictor.py` không tự train. Nó kiểm tra file, chọn loader, chạy tiền xử lý, gọi mô hình và chuẩn hóa kết quả. **Lazy loading** nghĩa là chỉ nạp trọng số khi cần, rồi giữ lại trong bộ nhớ cho lần sau.

Sidebar “Sẵn sàng” chủ yếu xác nhận file checkpoint đủ theo điều kiện kiểm tra. Chỉ khi suy luận trả `status="ok"` mới xác nhận mô hình vừa chạy được với đầu vào đó.

## 14. Theo dấu một câu qua hệ thống

1. Người dùng nhập review ở `render_tab_live_comparison()` trong `app/streamlit_app.py`.
2. `UnifiedABSAPredictor.predict_all()` nhận văn bản và danh sách model.
3. `trace_preprocessing()` tạo các phiên bản văn bản và các dấu hiệu như teencode/phủ định.
4. `get_model()` nạp hoặc lấy lại mô hình trong cache.
5. Adapter chọn trường văn bản phù hợp với từng model.
6. Mô hình tạo vector 10 nhãn, xác suất và thông tin giải thích nếu hỗ trợ.
7. Predictor trả một cấu trúc có `models`, `preprocessing`, `consensus`, độ trễ.
8. Tab 1 hiển thị kết quả; Tab 2 dùng lại dữ liệu để vẽ attention/TF-IDF.

`consensus` là thống kê đồng thuận/bất đồng giữa các model chạy được, không phải chứng nhận nhãn đúng. Hai mô hình có thể cùng sai.

Nếu một checkpoint thiếu hoặc suy luận lỗi, predictor trả trạng thái `unavailable`/`error` thay vì làm toàn bộ giao diện đổ vỡ. Những nhãn rỗng trong kết quả lỗi không được coi là dự đoán None hợp lệ.

Luồng đầy đủ:

```text
Review → tiền xử lý → từng model độc lập → kết quả chuẩn hóa → giao diện
                                   ↘ attention / đặc trưng giải thích
```

## 15. Cài đặt và chạy demo

### 15.1. Những gì đã có

Repo có dữ liệu đã xử lý, các checkpoint SVM/LogReg/BiLSTM và artifact thực nghiệm. File PhoBERT Multi-task đã được bạn bổ sung. **Chạy demo không cần train lại từ đầu.**

### 15.2. Python và môi trường ảo

Các lệnh dưới đây dùng PowerShell tại máy Windows, với Python 3.11 đã cài. `pyproject.toml` khai báo Python ≥3.10; không có nghĩa mọi tổ hợp phiên bản mới nhất đều đã được kiểm chứng.

```powershell
cd D:\Learning\NLP\Final\vietnamese-absa
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Nếu đã có `.venv` tốt thì không cần tạo lại. Gọi trực tiếp Python trong `.venv` giúp không phải activate và tránh lỗi PowerShell chặn `Activate.ps1`.

Requirements chứa PyTorch, Transformers, PyVi, sklearn, pandas, Streamlit, Plotly và thư viện đánh giá. Cài xong vẫn chưa đủ để khẳng định checkpoint tương thích: model sklearn được pickle có thể phụ thuộc phiên bản khi lưu.

### 15.3. Bật ứng dụng

```powershell
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.port 8501
```

Mở `http://localhost:8501`. Giữ terminal đang chạy; `Ctrl+C` dừng server. Những lần sau chỉ cần vào thư mục project và chạy lại lệnh Streamlit.

### 15.4. Kiểm tra checkpoint

```powershell
Get-Item outputs/models/classical_svm/model.joblib
Get-Item outputs/models/bilstm_attention/model.pt
Get-Item outputs/models/phobert_multitask/model_weights.pt
```

PhoBERT cần cả cấu hình/tokenizer đi kèm, không chỉ file `.pt`. Khi chép file mới, bấm **Tải lại danh sách checkpoint** để làm mới cache.

### 15.5. Kiểm tra nạp cả ba tầng

Chạy tại thư mục gốc:

```powershell
.\.venv\Scripts\python.exe -c "from src.inference.predictor import UnifiedABSAPredictor; p=UnifiedABSAPredictor(device='cpu'); keys=['classical_svm','bilstm_attention','phobert_multitask']; print([(k,p.get_model(k)[1]) for k in keys])"
```

Nếu mỗi cặp là `(tên_model, None)` thì loader không báo lỗi. Tiếp theo phải thử dự đoán:

```powershell
.\.venv\Scripts\python.exe -c "from src.inference.predictor import UnifiedABSAPredictor; p=UnifiedABSAPredictor(device='cpu'); r=p.predict_all('Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ', model_keys=['classical_svm','bilstm_attention','phobert_multitask']); print({k:(v['status'],v['error']) for k,v in r['models'].items()})"
```

Mong đợi cả ba trả `('ok', None)`. Đây là lệnh để bạn chạy xác nhận, không phải kết quả đã được trợ lý quan sát.

## 16. Sử dụng 4 tab

### Tab 1 — Dự đoán và so sánh

Chọn preset hoặc nhập câu. Xem trace tiền xử lý trước, rồi xem nhãn của từng model, độ trễ và ma trận bất đồng.

Ứng dụng có thể tự chạy khi câu/danh sách model thay đổi; nút Phân tích giúp chạy lại theo thao tác rõ ràng. Model nạp lần đầu thường chậm hơn các lượt tiếp theo.

### Tab 2 — Attention và TF-IDF

Chọn BATTERY/CAMERA hoặc tất cả khía cạnh được phát hiện. Tầng neural tô màu token theo trọng số; tầng cổ điển hiển thị đặc trưng đóng góp.

Hỏi ba câu khi đọc heatmap:

1. Đang xem mô hình nào và khía cạnh nào?
2. Token nào có trọng số lớn trong **hàng đang xem**?
3. Nhãn dự đoán có phù hợp với cả câu, kể cả phủ định/tương phản không?

Màu đậm không đồng nghĩa tiêu cực. Nó biểu thị trọng số lớn hơn theo cách vẽ. Attention tổng 1 chỉ là tính chất chuẩn hóa, không bảo đảm đã chú ý đúng. Không nên so trực tiếp mức đậm giữa mọi biểu đồ vì độ dài câu và thang màu có thể khác.

### Tab 3 — Benchmark và ablation

Đọc dữ liệu JSON trong `outputs/metrics/`, không train lại mỗi lần mở. Vì thế vẫn có thể nhìn thấy điểm PhoBERT ngay cả lúc checkpoint PhoBERT chưa tải được.

### Tab 4 — Khám phá lỗi

Xem ví dụ Test đã có gold và dự đoán lưu sẵn, lọc theo hiện tượng ngôn ngữ. Đây là nơi tốt để chứng minh bạn hiểu giới hạn, thay vì chỉ đưa câu thuận lợi.

## 17. Tự huấn luyện và tái lập

### 17.1. Trước khi chạy

Các script có thể ghi đè model, predictions và metrics cùng tên. Sao lưu artifact hiện có hoặc dùng thư mục output/run-name riêng theo tùy chọn CLI. Lệnh dưới đây là hướng dẫn; tài liệu này không tự chạy huấn luyện cho bạn.

Lưu lại phiên bản thư viện bằng:

```powershell
.\.venv\Scripts\python.exe -m pip freeze > environment-local.txt
```

Đồng thời ghi cấu hình, thiết bị, seed và thời gian chạy. File freeze chỉ mô tả môi trường cài đặt, không tự chứng minh quá trình train.

### 17.2. Chuẩn bị dữ liệu

```powershell
.\.venv\Scripts\python.exe scripts/prepare_data.py
```

Script đọc/tải dữ liệu, parse nhãn, tiền xử lý, tạo JSONL/CSV và EDA. Repo đã có các file này, nên người chỉ demo không cần chạy lại. Thay pipeline và chạy lại có thể khiến dữ liệu không còn giống đầu vào checkpoint cũ.

### 17.3. Huấn luyện tầng 1

```powershell
.\.venv\Scripts\python.exe scripts/train_classical.py
```

Các công việc chính: fit vectorizer trên Train, fit classifier, tune cấu hình/ngưỡng theo Dev, đánh giá và lưu artifact. Dùng `--help` để xem các tùy chọn thực tế trước khi chọn chế độ ablation/output.

### 17.4. Huấn luyện tầng 2

```powershell
.\.venv\Scripts\python.exe scripts/train_bilstm.py --variant both
```

`both` chạy Attention và MaxPool; `attention` chỉ chạy bản chính. Nếu muốn dùng Gensim FastText như log thực nghiệm lưu sẵn, cần cài Gensim tương thích và kiểm tra trường `embedding_init` trong output. Đừng mặc định rằng `auto` ở mọi môi trường đều chọn cùng cách khởi tạo.

### 17.5. Fine-tune PhoBERT

Ví dụ CLI theo tài liệu repo:

```powershell
.\.venv\Scripts\python.exe scripts/train_transformer.py --model phobert_multitask --run-name phobert_multitask_my_run --epochs 6 --batch-size 16 --grad-accum 2 --max-length 128
```

Run-name riêng giúp tách model khỏi tên checkpoint chính; vẫn cần kiểm tra các đường dẫn output của script trước khi chạy. UI mặc định tìm tên `phobert_multitask`, không tự tìm mọi run-name mới.

Fine-tune có thể cần tải backbone nếu chưa cache. CPU có thể rất chậm; cấu hình trên không phải lời hứa phù hợp mọi GPU. Script có cấu hình theo phần cứng; hãy đọc cấu hình hiệu lực được log và giảm batch khi cần.

Không dùng checkpoint vừa train lại cùng `absa_config.json` cũ tùy tiện. Giữ các file trong cùng lần chạy cùng nhau.

### 17.6. Tổng hợp đánh giá

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_all.py --split test
```

**Script này chủ yếu đọc prediction JSON đã có**, tính lại metrics, kiểm định và hình. Nó không tự chạy lại mọi checkpoint để sinh dự đoán mới. Nếu predictions cũ, bảng điểm tổng hợp vẫn phản ánh predictions cũ dù bạn vừa thay trọng số.

Để tái lập đầy đủ cần đồng bộ: dữ liệu → môi trường → cấu hình → train → sinh predictions → tính metrics → cập nhật báo cáo.

## 18. Kiểm thử và xử lý lỗi

### 18.1. Các nhóm test

| File | Kiểm tra |
|---|---|
| `tests/test_preprocess.py` | Schema, Unicode, teencode, tách từ, dữ liệu và adapter |
| `tests/test_metrics.py` | Công thức F1 tính tay, trường hợp biên, McNemar, lưu/đọc |
| `tests/test_models.py` | Kiến trúc, padding/attention, checkpoint và predictions |
| `tests/test_e2e_inference.py` | Luồng suy luận ba tầng và tính nhất quán artifact |
| `tests/test_presentation.py` | Slide, font, ảnh và tài liệu bảo vệ |

Chạy nhóm nhẹ trước:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_preprocess.py tests/test_metrics.py -q
```

Sau khi đủ model và thư viện:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

Test presentation có thể cần thư viện bổ sung như `python-pptx`/Pillow; công cụ build hoặc chụp ảnh có thể cần môi trường riêng. Không phải mọi thư viện báo cáo đều được khai báo trong requirements chạy app.

Một số test xác nhận kết quả mong đợi trên câu mẫu cụ thể. Pass các test đó không bảo đảm đúng trên mọi câu ngoài đời. Báo cáo nghiệm thu trong repo mô tả môi trường/lần chạy trước, không thay cho chạy test tại máy bạn.

### 18.2. Bảng xử lý lỗi thường gặp

| Triệu chứng | Cần kiểm tra / xử lý |
|---|---|
| `No Python at ...Python311...` | `.venv` trỏ tới Python đã bị gỡ/chuyển. Cài Python rồi tạo môi trường mới, ví dụ `.venv311`, cài lại requirements và đổi đường dẫn lệnh |
| `No module named streamlit` | Đang dùng nhầm Python hoặc chưa cài requirements vào môi trường đó |
| PowerShell chặn activate | Gọi trực tiếp `.venv\Scripts\python.exe`, không cần activate |
| PhoBERT “Đang chờ” | Kiểm tra tên file, thư mục, config và nút reload |
| `Missing key`, `Unexpected key`, `size mismatch` | Checkpoint khác kiến trúc/config; cần bộ file đúng cùng lần train |
| Không tìm thấy tokenizer | Kiểm tra `tokenizer/` cùng checkpoint |
| Cảnh báo sklearn version | Đối chiếu phiên bản đã dùng khi lưu checkpoint, không coi cảnh báo tương thích là bằng chứng chạy đúng |
| CUDA out of memory | Giảm batch, giảm chiều dài, dùng CPU hoặc cấu hình tiết kiệm VRAM phù hợp |
| Cổng 8501 đang bận | Dùng server đã mở hoặc đổi `--server.port 8502` |
| Chữ Việt lỗi trong terminal | Đặt `PYTHONIOENCODING=utf-8`, dùng file UTF-8 |
| Tab 3 có điểm nhưng Tab 1 không chạy | Tab 3 đọc metrics lưu sẵn; Tab 1 cần model thật |
| Không giống benchmark cũ | Kiểm tra phiên bản thư viện, preprocessing, embedding init, ngưỡng, seed và phần cứng |

Khi gửi lỗi cho người hỗ trợ, gửi lệnh đã chạy và traceback đầy đủ, không chỉ ảnh một dòng “Error”.

## 19. Giới hạn và điểm cần hiểu đúng

1. **Miền dữ liệu:** mô hình học review điện thoại. Câu về đồ ăn không được bảo đảm đúng.
2. **Ngôn ngữ khó:** châm biếm, phủ định kép, tiếng lóng mới và câu thiếu ngữ cảnh có thể làm sai.
3. **Danh mục cố định:** chỉ có 10 khía cạnh; một thông tin mới không tự sinh thêm cột.
4. **Nhãn theo khía cạnh:** schema không biểu diễn đầy đủ nhiều cảm xúc xung đột trong cùng một aspect bằng nhiều nhãn đồng thời.
5. **Lớp hiếm:** điểm STORAGE có thể biến động mạnh vì ít mẫu.
6. **Attention:** là thông tin hỗ trợ quan sát, không phải giải thích nhân quả hoàn chỉnh.
7. **Confidence:** không phải bảo hành độ đúng.
8. **Adapter VLSP:** chuyển định dạng dữ liệu không tự biến checkpoint 10 aspect thành model nhà hàng 12 aspect; cần cấu hình và train thích hợp.
9. **Thành tích:** không nhận số liệu tác giả cung cấp thành số liệu bạn vừa đo.
10. **Tự train:** chỉ khẳng định khi có quá trình chạy, cấu hình, log và kết quả của chính nhóm.
11. **Không API thương mại:** không đồng nghĩa tuyệt đối không có mạng; tải dataset/backbone hoặc các thiết lập của thư viện vẫn có thể dùng mạng. Cần kiểm tra riêng nếu yêu cầu triển khai offline nghiêm ngặt.
12. **Version:** requirements có nhiều giới hạn dưới, không khóa toàn bộ phiên bản nên việc tái lập cần thêm kiểm soát môi trường.

## 20. Demo và câu hỏi bảo vệ

### 20.1. Năm câu để thử trực tiếp

| Loại | Câu |
|---|---|
| Tương phản | `Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ` |
| Phủ định | `Máy không hề nóng khi chơi game nhưng sạc không nhanh và giá không rẻ` |
| Teencode | `Đt xài cx đc, pin okela nhg cam hơi mờ, nv tư vấn ko nhiệt tình 😭` |
| Đa khía cạnh | `Thiết kế đẹp, màn hình sáng, bộ nhớ rộng nhưng chơi game giật và giá cao` |
| Nhiễu/ngoài đánh giá thực tế | `abcxyz 123 hôm nay trời mưa, mình chưa mua máy nên chưa biết có tốt không` |

Các câu trên là dữ liệu thử, không có kết quả live được bảo đảm. Tự chạy và ghi lại các trường hợp thú vị trước khi thuyết trình. Với câu nhiễu, kiểm tra khả năng kích hoạt nhầm aspect; đừng chỉ coi “có nhãn” là thành công.

### 20.2. Demo 5 phút

1. **30 giây:** giới thiệu sự khác nhau giữa cảm xúc cả câu và theo khía cạnh.
2. **90 giây:** Tab 1, chạy câu tương phản, chỉ trace tiền xử lý và kết quả ba model.
3. **60 giây:** Tab 2, chọn CAMERA rồi BATTERY; phân biệt attention với TF-IDF.
4. **60 giây:** Tab 3, nêu Joint F1, Exact Match và đánh đổi độ trễ.
5. **45 giây:** Tab 4, giải thích một ví dụ sai và giới hạn.
6. **15 giây:** kết luận đóng góp và hướng cải thiện.

Lời mở đầu gợi ý:

> “Cùng một review có thể khen pin nhưng chê camera. Hệ thống của em phân tích riêng 10 khía cạnh và so sánh ba họ mô hình để đánh giá chất lượng, tốc độ và khả năng giải thích.”

### 20.3. Câu hỏi và câu trả lời ngắn

**Có gọi ChatGPT API không?** Ba mô hình chính suy luận cục bộ; PhoBERT dùng backbone tiền huấn luyện và fine-tune cho ABSA.

**Vì sao cần SVM khi đã có PhoBERT?** SVM là baseline nhanh, ít tốn tài nguyên hơn và dễ xem đặc trưng. Nó giúp biết chi phí phức tạp thêm có mang lại lợi ích không.

**Vì sao dùng BiLSTM?** Nó học chuỗi hai chiều và attention theo khía cạnh, tạo điểm so sánh giữa đặc trưng cổ điển và Transformer lớn.

**F1 84,64% là đúng 84,64% câu?** Không. Đó là Joint Micro-F1 trên bộ ba khía cạnh–cảm xúc. Độ đúng hoàn toàn cả review được đo bằng Exact Match.

**Heatmap chứng minh mô hình hiểu câu?** Nó cho thấy cách trọng số chú ý phân bố. Cần đối chiếu nhãn, ví dụ sai và kiểm nghiệm khác trước khi kết luận mạnh hơn.

**Đóng góp của nhóm là gì?** Chỉ nêu phần nhóm thực sự làm: cài đặt, huấn luyện, tái lập, sửa code, thực nghiệm hay phân tích. Phân biệt với thành phần kế thừa và checkpoint tải về.

**Muốn cải thiện?** Có thể thử bổ sung dữ liệu lớp hiếm, đánh giá câu ngoài miền, chuẩn hóa confidence, kiểm nghiệm nhiều seed và mở rộng ablation có kiểm soát. Đây là đề xuất, chưa phải chức năng đã hoàn thành.

## 21. Lộ trình tự học và bảng thuật ngữ

### 21.1. Bảy buổi học cùng project

| Buổi | Việc làm | Đầu ra tự kiểm tra |
|---|---|---|
| 1 | Đọc phần 2–5, mở 5 dòng JSONL | Giải thích được vector 10 nhãn và None/Neutral |
| 2 | Chạy 5 câu ở Tab 1, xem trace | Nêu lý do phải giữ phủ định và tách từ |
| 3 | Đọc features/model cổ điển | Giải thích TF-IDF, hai giai đoạn, ngưỡng |
| 4 | Đọc sơ đồ BiLSTM và Tab 2 | Phân biệt embedding, LSTM, self/aspect attention |
| 5 | Đọc PhoBERT/config | Phân biệt pretraining và fine-tuning |
| 6 | Tính tay ví dụ F1, đọc Tab 3–4 | Giải thích Micro/Macro/Exact Match và một lỗi thật |
| 7 | Chạy demo đủ 5 phút, tự hỏi đáp | Trình bày được giới hạn và phần việc của nhóm |

### 21.2. Thứ tự mở file code

```text
src/config.py
→ data/processed/train.jsonl (chỉ vài dòng đầu)
→ src/data/preprocess.py
→ src/models/classical/features.py và model.py
→ src/models/bilstm/vocab.py, model.py, train.py
→ src/models/transformer/model.py, train.py
→ src/inference/predictor.py
→ app/streamlit_app.py
→ src/evaluation/metrics.py và error_analysis.py
→ scripts/ và tests/
```

Khi đọc mỗi hàm, ghi ba điều: **nhận gì, làm gì, trả gì**. Khi gặp tensor, ghi shape. Khi gặp số liệu, hỏi nó được tính trên Train, Dev hay Test.

### 21.3. Từ điển nhanh

| Thuật ngữ | Nghĩa trong project |
|---|---|
| Aspect | Khía cạnh như pin, camera |
| Polarity | Cảm xúc tích cực/tiêu cực/trung lập |
| Corpus | Tập văn bản |
| Token | Đơn vị đầu vào, có thể là từ/subword |
| Vocabulary | Từ vựng và ánh xạ ID |
| OOV / UNK | Từ ngoài từ vựng / token thay thế |
| Padding / Mask | Chèn độ dài / đánh dấu vị trí hợp lệ |
| TF-IDF | Đặc trưng tần suất có trọng số theo độ hiếm |
| Embedding | Vector biểu diễn token |
| Backbone | Mô hình nền, ở tầng 3 là PhoBERT |
| Head | Các lớp ra dành cho tác vụ ABSA |
| Attention | Trọng số tổng hợp thông tin token |
| Checkpoint | File mô hình đã lưu |
| Fine-tune | Điều chỉnh mô hình pretrained cho tác vụ |
| Epoch / Batch | Một lượt qua Train / một nhóm mẫu |
| Loss / Gradient | Mức phạt sai / tín hiệu cập nhật trọng số |
| Overfitting | Học quá sát Train, tổng quát hóa kém |
| Threshold | Ngưỡng quyết định có nhắc khía cạnh |
| Ablation | Thử bỏ/đổi thành phần để đối chứng |
| Gold | Nhãn tham chiếu của bộ dữ liệu |
| Artifact | File kết quả: model, prediction, metrics, hình |
| Latency | Thời gian xử lý trong một phạm vi đo |
| Lazy loading | Chỉ nạp mô hình khi cần |
| Cache | Giữ kết quả/tài nguyên để dùng lại |

### 21.4. Tự kiểm tra trước khi nói “đã hiểu”

- [ ] Giải thích được tại sao một câu có nhiều cảm xúc.
- [ ] Viết đúng thứ tự 10 khía cạnh và ý nghĩa 0/1/2/3.
- [ ] Phân biệt được code train, checkpoint và prediction JSON.
- [ ] Giải thích được Train/Dev/Test và rò rỉ dữ liệu.
- [ ] Nêu được bảy bước tiền xử lý và rủi ro làm mất phủ định.
- [ ] Giải thích được SVM hai giai đoạn bằng một ví dụ số.
- [ ] Mô tả được Word embedding → Char-CNN → BiLSTM → Attention.
- [ ] Nói đúng PhoBERT là fine-tune từ backbone pretrained.
- [ ] Tính được TP/FP/FN và phân biệt F1 với accuracy/Exact Match.
- [ ] Biết Tab 3–4 dùng artifact lưu sẵn.
- [ ] Chạy được cả ba model với `status=ok`, hoặc báo rõ model nào chưa chạy.
- [ ] Nêu được ít nhất ba giới hạn và phần đóng góp thực sự của mình.

## Nguồn đối chiếu trong repo

Tài liệu này tổng hợp từ code và các file sau. Khi nội dung mô tả khác cấu hình checkpoint, cần kiểm tra cấu hình và lần chạy cụ thể.

- [README.md](README.md): tổng quan và các lệnh pipeline.
- [REPORT.md](REPORT.md): mô tả học thuật và thảo luận thực nghiệm.
- [src/config.py](src/config.py): quy ước nhãn và đường dẫn.
- [src/inference/predictor.py](src/inference/predictor.py): nạp và chạy mô hình.
- [src/evaluation/metrics.py](src/evaluation/metrics.py): định nghĩa độ đo thực sự.
- [src/evaluation/error_analysis.py](src/evaluation/error_analysis.py): quy tắc lát cắt.
- [outputs/models/classical_svm/metadata.json](outputs/models/classical_svm/metadata.json): cấu hình SVM lưu kèm checkpoint.
- [outputs/models/bilstm_attention/config.json](outputs/models/bilstm_attention/config.json): kiến trúc BiLSTM.
- [outputs/models/phobert_multitask/absa_config.json](outputs/models/phobert_multitask/absa_config.json): kiến trúc PhoBERT.
- [outputs/metrics/comparison_summary.json](outputs/metrics/comparison_summary.json): bảng kết quả bảy mô hình.
- [presentation/PRESENTATION_GUIDE.md](presentation/PRESENTATION_GUIDE.md): nội dung hướng dẫn bảo vệ của repo.

**Ghi chú kiểm chứng:** Việc tạo tài liệu không bao gồm huấn luyện lại, đo lại benchmark hoặc xác nhận ba checkpoint suy luận thành công. Các lệnh ở trên là hướng dẫn thực hiện và kiểm tra; các ví dụ được đánh dấu minh họa không phải kết quả chạy thật.
