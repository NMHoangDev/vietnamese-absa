# KỊCH BẢN LỜI THOẠI THUYẾT TRÌNH 2 NGƯỜI (50/50)
**Đề tài:** Phân tích Cảm xúc theo Khía cạnh Tiếng Việt (Vietnamese ABSA — 3 Tầng Thuần NLP)  
**Ứng dụng Demo:** `http://localhost:8501` (Streamlit 4 Tab) · **Thời lượng chuẩn:** ~6 phút 30 giây

---

## CHUẨN BỊ TRƯỚC KHI LÊN BẢNG (30 GIÂY)
1. **Chrome:** Mở sẵn `http://localhost:8501` (đang đứng ở **Tab 1**).
2. **VS Code:** Mở sẵn 4 tab tệp `src/data/preprocess.py`, `src/models/bilstm/model.py`, `src/models/transformer/model.py`, `src/inference/predictor.py`.
3. **Copy sẵn câu test mẫu vào Clipboard:**
   `Pin trâu lắm nhg cam chụp đêm hơi mờ, màn hình đẹp, nv tư vấn ko nhiệt tình 😭`

---

## PHẦN 1 — NGƯỜI 1 (0:00 – 3:15)
*Phụ trách: Đặt vấn đề · Dữ liệu UIT-ViSFD · Tiền xử lý 7 bước · Tầng 1–2 · Demo Tab 1*

### 0:00 – 0:45 | Chào hỏi & Đặt vấn đề
> **[CHIẾU]:** Trang bìa báo cáo / Sơ đồ tổng thể (`Hình 1-1`).  
> **[NGƯỜI 1]:**  
> "Em kính chào quý thầy cô. Hôm nay nhóm em gồm [Tên Người 1] và [Tên Người 2] xin phép trình bày đồ án học phần Xử lý ngôn ngữ tự nhiên với đề tài: **Phân tích Cảm xúc theo Khía cạnh Tiếng Việt (Vietnamese ABSA)**."  
>  
> "Trên thực tế, khi đọc một bình luận mua hàng như *'Pin trâu nhưng camera chụp đêm quá tệ'*, nếu chỉ dùng bài toán phân loại cảm xúc thông thường gán một nhãn chung cho cả câu thì doanh nghiệp sẽ bị mất thông tin — không biết khách đang khen pin hay chê camera. Vì vậy, bài toán ABSA giúp bóc tách chi tiết từng khía cạnh và xác định chính xác thái độ của người dùng trên từng khía cạnh đó."

### 0:45 – 1:25 | Bộ dữ liệu thực UIT-ViSFD
> **[CHIẾU]:** Bảng phân bố dữ liệu / `Hình 2-1` (`Train.csv`).  
> **[NGƯỜI 1]:**  
> "Nhóm em sử dụng bộ dữ liệu chuẩn công khai **UIT-ViSFD** gồm **11.122 đánh giá thực tế** về điện thoại thông minh tiếng Việt, chia chuẩn thành 3 tập: **7.786** mẫu huấn luyện, **1.112** mẫu tinh chỉnh Dev và **2.224** mẫu kiểm thử Test — đã kiểm định **0 trùng lặp** chuỗi gốc giữa các tập."  
>  
> "Mỗi câu đánh giá được mô hình gán nhãn đồng thời cho **10 khía cạnh** (như Pin, Camera, Màn hình, Thiết kế, Hiệu năng, Giá cả, Bộ nhớ, Tính năng, Tổng thể, Dịch vụ & Phụ kiện) theo **4 trạng thái**: Không đề cập, Tiêu cực, Trung lập và Tích cực."

### 1:25 – 2:25 | Tiền xử lý 7 bước & Kiến trúc Tầng 1–2
> **[CHIẾU / MỞ CODE]:** `src/data/preprocess.py` và `src/models/bilstm/model.py`.  
> **[NGƯỜI 1]:**  
> "Bình luận tiếng Việt chứa rất nhiều teencode, viết tắt và ký tự kéo dài. Nhóm tự xây dựng đường ống tiền xử lý **7 bước** trong `preprocess.py` và `teencode.py`: chuẩn hóa Unicode NFC, chuẩn hóa dấu thanh, ánh xạ emoji thành thẻ cảm xúc, rút gọn ký tự lặp, chuẩn hóa **340 mục từ điển teencode** nhưng vẫn bảo vệ các đơn vị kỹ thuật như `500k`, `4k`, `mAh`, giữ nguyên chữ hoa cho tên hãng, rồi tách từ ghép tiếng Việt bằng `pyvi`."  
>  
> "Về thuật toán, thay vì dùng một mô hình đơn lẻ hay gọi API LLM tốn phí, nhóm tự thiết kế và huấn luyện **3 tầng mô hình thuần NLP** để so sánh công bằng:"  
> - "**Tầng 1** (`classical/`): kết hợp **48.542 chiều TF-IDF** với **36 đặc trưng ngôn ngữ học** đếm từ phủ định, liên từ tương phản và phân loại 2 giai đoạn bằng **SVM**, đạt `75,22%` Joint Micro-F1 với tốc độ cực nhanh chỉ `3,13 ms` mỗi câu."  
> - "**Tầng 2** (`bilstm/model.py`): nhóm tự code và tự train từ đầu mạng **BiLSTM 2 tầng** kết hợp **FastText 200 chiều**, **Char-CNN** và **10-Query Bahdanau Attention**, nâng độ chính xác lên `81,91%` Joint Micro-F1."

### 2:25 – 3:15 | Demo Tab 1 Streamlit & Chuyển mic
> **[CHIẾU / BẤM DEMO]:** Chrome `http://localhost:8501` → **Tab 1 (`🚀 1. Dự đoán & So sánh 3 Tầng`)** → Dán câu test → Bấm **Phân tích** → Mở hộp vết tiền xử lý 7 bước.  
> **[NGƯỜI 1]:**  
> "Em xin demo trực tiếp trên ứng dụng Streamlit chạy hoàn toàn cục bộ trên máy. Khi em nhập một câu có cả teencode, emoji và khen chê trái ngược: *'Pin trâu lắm nhg cam chụp đêm hơi mờ, màn hình đẹp, nv tư vấn ko nhiệt tình 😭'*..."  
>  
> "Thầy cô quan sát phần tiền xử lý đã tự động đổi `nhg → nhưng`, `nv → nhân_viên`, `ko → không`, `😭 → emoji_neg`. Và ở bảng so sánh 3 tầng bên dưới, mô hình đã bóc tách chuẩn cả 4 khía cạnh đối lập: **BATTERY Tích cực**, **SCREEN Tích cực**, **CAMERA Tiêu cực** và **SER&ACC Tiêu cực**."  
>  
> *(Quay sang Người 2)* "Vậy vì sao Tầng 3 PhoBERT Multi-Task đạt kết quả cao nhất và làm sao chứng minh mô hình thực sự hiểu đúng từng từ trong câu? Em xin mời bạn [Tên Người 2] trình bày tiếp phần Tầng 3 và giải thích XAI ạ."

---

## PHẦN 2 — NGƯỜI 2 (3:15 – 6:30)
*Phụ trách: Tầng 3 PhoBERT-MT · Demo Tab 2, 3, 4 · Kết quả & Ứng dụng · Chốt Q&A*

### 3:15 – 4:25 | Kiến trúc Tầng 3 PhoBERT-v2 Multi-Task & Quá trình tự Train
> **[CHIẾU / MỞ CODE]:** `src/models/transformer/model.py` (`PhoBERTMultiTaskABSA`) và `src/models/transformer/train.py`.  
> **[NGƯỜI 2]:**  
> "Em chào quý thầy cô, em xin tiếp tục phần **Tầng 3 — PhoBERT Multi-Task**."  
>  
> "Khi thử nghiệm lấy thẳng vector `[CLS]` của PhoBERT để phân loại 40 lớp (bản Vanilla), mô hình chỉ đạt `80,08%` và bị **sụp đổ về 0,00% F1** ở khía cạnh ít mẫu như `STORAGE` (chỉ có 91 mẫu dương trên tập Train)."  
>  
> "Để giải quyết triệt để vấn đề này, trên nền bộ trích xuất ngữ cảnh tiếng Việt `vinai/phobert-base-v2`, nhóm em tự thiết kế lại toàn bộ phần đầu kiến trúc trong `transformer/model.py` gồm 3 điểm cốt lõi:"  
> 1. "**Last-4-Layer Weighted Pooling:** tổng hợp có trọng số 4 tầng Transformer cuối thay vì chỉ dùng tầng cuối cùng."  
> 2. "**10-Query Aspect Attention:** tạo 10 vector truy vấn học được cho 10 khía cạnh riêng biệt, giúp mỗi khía cạnh tự tập trung đúng vào cụm từ của mình mà không bị lẫn giữa ý khen và ý chê."  
> 3. "**3 Head Đa nhiệm + Focal Loss + Multi-Sample Dropout:** học đồng thời phát hiện khía cạnh, cực tính và nhãn kết hợp 4 lớp để chống mất cân bằng dữ liệu."  
>  
> "Quá trình huấn luyện được nhóm tự chạy thực tế trên GPU **MX570 2 GB VRAM** bằng **BF16 AMP** và **Dynamic Length Bucketing**, giúp đỉnh VRAM chỉ chiếm `1.327 MB` và hoàn thành 6 epoch trong `68,52 phút`."

### 4:25 – 5:45 | Demo Tab 2 (XAI Attention), Tab 3 (Benchmark) & Tab 4 (Phân tích lỗi)
> **[CHIẾU / BẤM DEMO]:** Quay lại Chrome `http://localhost:8501` → Bấm lần lượt **Tab 2** (chọn `BATTERY` rồi đổi sang `CAMERA`) → **Tab 3** → **Tab 4**.  
> **[NGƯỜI 2]:**  
> *(Tại Tab 2)* "Để trả lời câu hỏi *'vì sao mô hình đưa ra dự đoán như vậy'*, thầy cô có thể xem trực quan hóa trọng số Attention trên **Tab 2**. Khi em chọn **BATTERY**, trọng số chú ý (có tổng bằng `1,0`) tập trung đậm nhất vào từ `Pin` và `trâu`. Khi em chuyển sang **CAMERA**, trọng số lập tức dịch chuyển sang `cam`, `chụp`, `đêm`, `mờ`. Điều này chứng minh mô hình giải thích được quyết định một cách minh bạch."  
>  
> *(Tại Tab 3)* "Sang **Tab 3**, trên tập kiểm thử `2.224` đánh giá, **PhoBERT-MT** đạt **84,64% Joint Micro-F1** và **81,85% Joint Macro-F1**, vượt trội so với BiLSTM (`81,91%`), PhoBERT Vanilla (`80,08%`) và SVM (`75,22%`). Kiểm định thống kê **McNemar** xác nhận sự vượt trội có ý nghĩa với `p < 0,001`. Đặc biệt khía cạnh hiếm `STORAGE` tăng từ `0,00%` lên `63,33%`."  
>  
> *(Tại Tab 4)* "Ở **Tab 4**, nhóm cũng thẳng thắn phân tích lỗi theo 12 lát cắt ngôn ngữ học. Tỷ lệ sai chủ yếu rơi vào ranh giới giữa lớp `Neutral` và `Positive` (`24,9%` tổng số ô sai) do các cách nói giảm của tiếng Việt như *'cũng tạm'*, *'cũng ok'*."

### 5:45 – 6:30 | Ứng dụng thực tế & Kết thúc
> **[CHIẾU / MỞ CODE]:** `src/inference/predictor.py` (`UnifiedABSAPredictor`).  
> **[NGƯỜI 2]:**  
> "Về **ứng dụng thực tế**, toàn bộ bộ suy luận được đóng gói gọn trong lớp `UnifiedABSAPredictor` chạy **100% On-Premise với 0 đồng chi phí API LLM**. Mô hình có thể tích hợp ngay vào hệ thống thương mại điện tử hoặc chăm sóc khách hàng để: thứ nhất, **phát hiện khiếu nại ẩn trong đánh giá 4–5 sao**; thứ hai, **thống kê điểm mạnh/yếu của sản phẩm** theo từng bộ phận; và thứ ba, **tự động phân tuyến phản hồi** về đúng bộ phận kỹ thuật, giá cả hay CSKH."  
>  
> "Phần trình bày và demo của nhóm em xin phép kết thúc tại đây. Nhóm em rất mong nhận được nhận xét và câu hỏi phản biện từ quý thầy cô ạ. Em xin cảm ơn!"
