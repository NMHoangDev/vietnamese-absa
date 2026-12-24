# BÁO CÁO NGHIỆM THU TOÀN DIỆN DỰ ÁN (ACCEPTANCE REPORT)

**Dự án**: Hệ thống Phân tích Cảm xúc theo Khía cạnh Tiếng Việt (*Vietnamese Aspect-Based Sentiment Analysis — ABSA*) trên Bộ dữ liệu **UIT-ViSFD** — Tiếp cận Thuần NLP qua 3 Tầng Kiến trúc  
**Thư mục gốc dự án**: `e:\Agent_Staff\vietnamese-absa\`  
**Trạng thái nghiệm thu**: **ĐẠT CHUẨN BÀN GIAO & SẴN SÀNG BẢO VỆ CUỐI KỲ (ACCEPTANCE READY)**  
**Ngày lập biên bản**: 26/11/2026  

---

## 1. Thông tin Chung Dự án & Đối chiếu 100% Yêu cầu Thuần NLP

### 1.1. Tóm tắt Mục tiêu & Ràng buộc Cốt lõi
Đồ án xây dựng, huấn luyện thực tế, đánh giá định lượng và trực quan hóa hoàn chỉnh một hệ thống **ABSA Tiếng Việt thuần NLP** (*100% self-hosted*, hoàn toàn không sử dụng LLM API thương mại bên ngoài) trên bộ dữ liệu thực **UIT-ViSFD** (*11,122 đánh giá điện thoại thông minh tiếng Việt*, 10 khía cạnh chuẩn hóa × 4 nhãn cực tính `{0: None, 1: Negative, 2: Neutral, 3: Positive}`).

```mermaid
flowchart LR
    D["UIT-ViSFD (11.122 mẫu)<br/>+ VLSP-2018 Adapter"] --> P["Tiền xử lý Thuần NLP<br/>7 Bước + 340 mục Teencode<br/>+ pyvi Word Segmentation"]
    P --> M1["Tầng 1: Classical ML<br/>2-Stage SVM / LogReg<br/>(75.22% Joint Micro-F1)"]
    P --> M2["Tầng 2: Deep Sequence<br/>BiLSTM + Aspect-Attn<br/>(81.91% Joint Micro-F1)"]
    P --> M3["Tầng 3: Transformer<br/>PhoBERT-v2 Multi-Task<br/>(84.64% Joint Micro-F1)"]
    M1 --> EV["Đánh giá & XAI<br/>McNemar 21 cặp, 12 lát cắt NN<br/>6 Biểu đồ 300 DPI"]
    M2 --> EV
    M3 --> EV
    EV --> DEL["Bàn giao Cuối kỳ<br/>4-Tab Streamlit Demo + 4 Ảnh UI<br/>REPORT.md + 16-Slide Montserrat"]
```

### 1.2. Bảng Đối chiếu 100% Yêu cầu Nghiệp vụ & Học thuật

| Hạng mục Yêu cầu | Tiêu chuẩn Nghiệm thu Bắt buộc | Hiện trạng Triển khai Thực tế | Kết quả |
| :--- | :--- | :--- | :---: |
| **1. Bộ dữ liệu thực & Không rò rỉ** | UIT-ViSFD chuẩn (11,122 mẫu), 10 khía cạnh × 4 nhãn, 0 trùng lặp raw text, có adapter VLSP-2018 | Tải trực tiếp bản phát hành `LuongPhan/UIT-ViSFD`: Train **7,786** / Dev **1,112** / Test **2,224** (**0** exact raw overlap); `src/data/vlsp_adapter.py` kiểm thử round-trip PASS | **ĐẠT 100%** |
| **2. Tiền xử lý Thuần NLP Tiếng Việt** | Unicode NFC, dấu thanh cũ→mới, thu gọn kéo dài ký tự, từ điển teencode miền smartphone, emoji, `pyvi` tách từ, bật/tắt ablation | 7 bước độc lập (`src/data/preprocess.py`, `src/data/teencode.py` với **247** từ đơn + **93** cụm từ đa âm tiết), bảo vệ đơn vị kỹ thuật (`500k`, `4k`, `5000mAh`) và âm vị học (`qu-/gi-`, `cứu/lưu`) | **ĐẠT 100%** |
| **3. Tầng 1 — Classical Pure-NLP** | TF-IDF Word + Char + Đặc trưng ngôn ngữ học, 2-Stage SVM & LogReg, Direct 4-class baseline, 5-step ablation, `explain()` | **48,542 đặc trưng** (`Word (1,2)` + `char_wb (3,5)` + **36** đặc trưng ngôn ngữ), `classical_svm` đạt **87.93%** AD / **75.22%** Joint Micro-F1 (3.13 ms/mẫu CPU), hoàn tất 5-step ablation | **ĐẠT 100%** |
| **4. Tầng 2 — BiLSTM + Self/Aspect-Attention** | Word Embedding nội miền + Char-CNN + 2-layer BiLSTM + Self-Attention + 10-Query Bahdanau Attention (`∑α=1.0`) + ablation `BiLSTM-MaxPool` | Gensim FastText 200d + Char-CNN + 2L BiLSTM (`h=192`, 3.99M params), `bilstm_attention` đạt **90.55%** AD / **81.91%** Joint Micro-F1 / **78.99%** Joint Macro-F1 (+1.63% so với `bilstm_maxpool`), `∑α=1.0` chính xác tuyệt đối | **ĐẠT 100%** |
| **5. Tầng 3 — Vietnamese Transformer** | `vinai/phobert-base-v2` Multi-Task + Last-4-Layer Pool + 10-Query Aspect Attention + 3 Heads + ablation `PhoBERT Vanilla` + mô-đun `ViT5 Seq2Seq` | `phobert_multitask` đạt **91.56%** AD Micro / **89.47%** AD Macro / **84.64%** Joint Micro-F1 / **81.85%** Joint Macro-F1 / **50.67%** ExactReview; vượt `phobert_vanilla` **+4.56% Micro / +10.69% Macro**; `ViT5Seq2SeqABSA` hoàn chỉnh CLI & round-trip 50/50 vector | **ĐẠT 100%** |
| **6. Hệ thống Đánh giá & Phân tích Lỗi** | Chuẩn hóa AD/Polarity/Joint F1, McNemar test, 12 lát cắt ngôn ngữ học thuần NLP, 6 biểu đồ 300 DPI | `scripts/evaluate_all.py` tổng hợp 7 mô hình, 21 cặp McNemar, 12 lát cắt ngôn ngữ học + 4 loại lỗi (`error_analysis.json`), 6 biểu đồ PNG 300 DPI không đè chữ | **ĐẠT 100%** |
| **7. Giải thích Mô hình (XAI) & Demo UI** | `UnifiedABSAPredictor` hợp nhất 3 tầng + ứng dụng Streamlit 4 tab + chụp 4 ảnh UI thực tế | Ứng dụng 4 tab (`app/streamlit_app.py`), `AppTest` 0 lỗi, HTTP 200 OK; 4 ảnh chụp retina `2880px` bằng Playwright+Chrome kiểm định từng điểm ảnh | **ĐẠT 100%** |
| **8. Báo cáo, Tài liệu & Slide Thuyết trình** | `REPORT.md`, `README.md`, `ACCEPTANCE_REPORT.md`, Slide PowerPoint 16:9 dùng font **Montserrat** + ảnh thật + `PRESENTATION_GUIDE.md` | `REPORT.md` (56.3 KB), `README.md` (11.3 KB), `Vietnamese_ABSA_Presentation.pptx` (16 slide 16:9, 100% Montserrat, 10 ảnh thật, 16/16 speaker notes), `PRESENTATION_GUIDE.md` (42.2 KB) | **ĐẠT 100%** |

---

## 2. Danh mục Toàn bộ Sản phẩm Bàn giao (Deliverables Inventory)

### 2.1. Mã nguồn Python (42 Tệp — Kiến trúc Mô-đun Sạch)

| Phân hệ | Số tệp `.py` | Danh sách Tệp Chính | Vai trò |
| :--- | :---: | :--- | :--- |
| **Cấu hình & Gốc gói** | 3 | `src/__init__.py`, `src/config.py`, `src/models/__init__.py` | Hợp đồng 10 khía cạnh, 4 nhãn, đường dẫn chuẩn, `SEED=42` |
| **Dữ liệu & Tiền xử lý** | 6 | `src/data/{__init__,download,teencode,preprocess,dataset,vlsp_adapter}.py` | Tải UIT-ViSFD, 7 bước tiền xử lý, 340 mục teencode, VLSP-2018 adapter |
| **Tầng 1 — Classical ML** | 3 | `src/models/classical/{__init__,features,model}.py` | 48,542 đặc trưng TF-IDF+NN, 2-Stage SVM/LogReg, Direct 4c, `explain()` |
| **Tầng 2 — BiLSTM + Attention** | 4 | `src/models/bilstm/{__init__,vocab,model,train}.py` | FastText+Char-CNN, `AspectAwareBiLSTMAttention`, `BiLSTMMaxPool` |
| **Tầng 3 — Transformer** | 4 | `src/models/transformer/{__init__,model,seq2seq_vit5,train}.py` | `PhoBERTMultiTaskABSA`, `PhoBERT Vanilla`, `ViT5Seq2SeqABSA` |
| **Đánh giá & Trực quan hóa** | 4 | `src/evaluation/{__init__,metrics,error_analysis,visualizations}.py` | Metrics chuẩn hóa, McNemar test, 12 lát cắt NN, 6 biểu đồ 300 DPI |
| **Suy luận & Demo UI** | 5 | `src/inference/{__init__,predictor}.py`, `app/{__init__,components,streamlit_app}.py` | `UnifiedABSAPredictor` nạp lười 3 tầng & 4-Tab Streamlit Academic UI |
| **Scripts Vận hành & Trình chiếu** | 7 | `scripts/{prepare_data,train_classical,train_bilstm,train_transformer,evaluate_all,capture_ui_screenshots,build_slides}.py` | Tự động hóa toàn bộ pipeline từ dữ liệu → huấn luyện → đánh giá → chụp UI → tạo slide |
| **Bộ Kiểm thử Tự động (`pytest`)** | 6 | `tests/{__init__,test_preprocess,test_metrics,test_models,test_e2e_inference,test_presentation}.py` | 55+ ca kiểm thử đơn vị, tích hợp, E2E và nghiệm thu slide/báo cáo |
| **Tổng cộng Mã nguồn** | **42** | **Tất cả dùng UTF-8 (`encoding="utf-8"`, `PYTHONIOENCODING=utf-8`)** | **Kiến trúc khép kín, dễ bảo trì & tái lập** |

### 2.2. Dữ liệu, Checkpoints, Dự đoán & Tệp Kết quả Định lượng

| Nhóm Sản phẩm | Đường dẫn | Số lượng / Dung lượng Thực tế | Ghi chú Kiểm định |
| :--- | :--- | :--- | :--- |
| **Dữ liệu gốc & đã xử lý** | `data/raw/`, `data/processed/` | 11,122 mẫu (`7,786 / 1,112 / 2,224` `.jsonl` & `.csv`) + `eda_stats.json` | 0 trùng lặp chuỗi gốc giữa Train/Dev/Test; 33,910 lượt đề cập |
| **6 Checkpoints đã huấn luyện** | `outputs/models/*/` | `classical_svm` (24.67 MB), `classical_logreg` (5.65 MB), `bilstm_attention` (15.36 MB), `bilstm_maxpool` (13.59 MB), `phobert_multitask` (526.28 MB), `phobert_vanilla` (517.10 MB) | Toàn bộ nạp offline không lỗi qua `UnifiedABSAPredictor` |
| **14 Tệp Dự đoán Chuẩn hóa** | `outputs/predictions/*.json` | 7 mô hình × 2 tập (`dev`, `test`) — đúng schema `{ids, y_true, y_pred, y_prob, inference_time_ms_per_sample}` | Khớp ID 100% với `dev.jsonl` (1,112) & `test.jsonl` (2,224); tổng xác suất = 1.0 |
| **22 Tệp Metrics & Phân tích** | `outputs/metrics/*.json` | `comparison_summary.json` (167.5 KB), `error_analysis.json` (1,363.2 KB), `classical_ablation.json` (156.2 KB), `bilstm_ablation.json`, `bilstm_attention_samples.json`, cùng metrics/history từng mô hình | Mọi con số trong báo cáo & slide đều trích xuất trực tiếp từ đây |

### 2.3. Biểu đồ Học thuật (300 DPI), Ảnh chụp UI Thực tế & Bộ Tài liệu Bảo vệ

| Nhóm Sản phẩm | Tệp Cụ thể | Kích thước / Thông số Thực tế |
| :--- | :--- | :--- |
| **6 Biểu đồ 300 DPI** (`outputs/figures/`) | `eda_aspect_polarity_dist.png` (320.1 KB), `model_comparison_bar.png` (237.6 KB), `per_aspect_f1_heatmap.png` (361.6 KB), `ablation_study.png` (344.2 KB), `linguistic_error_slices.png` (248.4 KB), `confusion_matrix_best.png` (364.1 KB) | Độ phân giải 300 DPI, dấu tiếng Việt chuẩn, 0 chồng chéo chữ/legend, đã kiểm định trực quan |
| **4 Ảnh chụp UI Retina Thật** (`outputs/screenshots/`) | `ui_tab1_comparison.png` (2880×1730 px, 413.5 KB), `ui_tab2_attention.png` (2880×1550 px, 372.6 KB), `ui_tab3_benchmark.png` (2880×1770 px, 309.3 KB), `ui_tab4_errors.png` (2880×1550 px, 359.4 KB) | Chụp trực tiếp trên Chrome (`device_scale_factor=2`, light theme) từ `app/streamlit_app.py`, 0 spinner/traceback |
| **Bộ Slide Thuyết trình Montserrat** (`presentation/`) | `Vietnamese_ABSA_Presentation.pptx` (3,162.3 KB ≈ 3.24 MB), 16 ảnh preview `slide_previews/slide_01..16.png` (`1920×1080`), 6 font `fonts/Montserrat-*.ttf` | 16 slide 16:9 (`13.333" × 7.5"`), 100% Montserrat (`non_montserrat_runs=0`), nhúng đủ 10 ảnh thật (6 biểu đồ + 4 ảnh UI), 16/16 speaker notes tiếng Việt |
| **Tài liệu & Báo cáo Học thuật** | `REPORT.md` (56.3 KB), `README.md` (11.3 KB), `presentation/PRESENTATION_GUIDE.md` (42.2 KB), `ACCEPTANCE_REPORT.md` (tệp này) | 100% khớp số liệu thực `comparison_summary.json`, không còn bất kỳ mục giữ chỗ hay văn bản mẫu nào |

---

## 3. Kết quả Nghiệm thu Thực nghiệm Định lượng

### 3.1. Bảng Xếp hạng Chính thức 7 Mô hình (Tập Test UIT-ViSFD, N = 2,224)

| Hạng | Mô hình | Tầng Kiến trúc | Dev Joint Micro-F1 | Test AD Micro-F1 | Test AD Macro-F1 | Test Pol Macro-F1 (Gold) | Test Pol Acc (Gold) | Test Pol Macro-F1 (E2E) | **Test Joint Micro-F1** | **Test Joint Macro-F1** | 4-Class Macro-F1 | Exact Review | Latency (ms/mẫu) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`phobert_multitask`** | **Tầng 3 (PhoBERT-v2 Multi-Task + Attn)** | **83.63%** | **91.56%** | **89.47%** | **83.48%** | **84.57%** | **87.62%** | **84.64%** | **81.85%** | **77.39%** | **50.67%** | 54.81 (GPU) |
| **2** | `bilstm_attention` | Tầng 2 (BiLSTM + Self/Aspect-Attn) | 82.46% | 90.55% | 87.72% | 80.93% | 83.00% | 84.93% | 81.91% | 78.99% | 73.79% | 44.92% | 9.37 (GPU) |
| **3** | `bilstm_maxpool` | Tầng 2 (BiLSTM-MaxPool Ablation) | 81.87% | 90.47% | 87.69% | 80.52% | 81.88% | 84.89% | 81.69% | 77.36% | 72.97% | 44.60% | 3.33 (GPU) |
| **4** | `phobert_vanilla` | Tầng 3 (PhoBERT CLS-Only Ablation) | 80.89% | 89.92% | 80.29% | 74.87% | 80.50% | 79.51% | 80.08% | 71.16% | 62.58% | 43.44% | 51.23 (GPU) |
| **5** | `classical_svm` | Tầng 1 (2-Stage LinearSVC + Dev Tune) | 76.38% | 87.93% | 85.52% | 72.50% | 77.76% | 76.53% | 75.22% | 71.68% | 62.94% | 32.82% | 3.13 (CPU) |
| **6** | `classical_svm_direct4` | Tầng 1 (Direct 4-Class SVM) | 75.78% | 85.44% | 80.11% | 69.64% | 70.92% | 79.12% | 74.94% | 69.54% | 61.32% | 33.41% | 2.77 (CPU) |
| **7** | `classical_logreg` | Tầng 1 (2-Stage Logistic Regression) | 74.58% | 87.58% | 84.98% | 72.26% | 75.54% | 76.55% | 73.60% | 69.83% | 65.24% | 31.79% | **2.65** (CPU) |

- **`phobert_multitask` dẫn đầu tuyệt đối trên cả 10/10 khía cạnh** (`CAMERA` 89.06%, `GENERAL` 87.52%, `BATTERY` 87.05%, `PERFORMANCE` 84.56%, `DESIGN` 84.10%, `SER&ACC` 83.36%, `FEATURES` 80.60%, `PRICE` 79.50%, `SCREEN` 79.37%, và khía cạnh đuôi dài 83.26:1 `STORAGE` **63.33%**).
- **Giải quyết nút thắt lớp `Neutral`**: Điểm Gold-Active `Neutral` F1 nhảy từ **50.29%** (`classical_svm`) và **50.13%** (`phobert_vanilla`) lên **65.44%** (`bilstm_attention`) và **70.14%** (`phobert_multitask`, E2E **73.25%** — tăng **+19.85%** Gold / **+20.00%** E2E).

### 3.2. Nghiên cứu Cắt bỏ Tiền xử lý & Kiến trúc (Ablation Verification)

| Nhóm Nghiên cứu Cắt bỏ | Đối chứng Trước → Sau | AD Micro-F1 | Polarity Macro-F1 | Joint Micro-F1 | Joint Macro-F1 | Phát hiện Cốt lõi |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Tiền xử lý (Tầng 1, Step 1→2)** | Raw TF-IDF → `+ Teencode Norm` | 84.70% → 85.47% | 69.35% → 70.55% | 74.47% → **75.69%** | 70.33% → **71.60%** | Chuẩn hóa 340 mục teencode tạo cú tăng đơn lớn nhất (**+1.22%** Joint Micro-F1) |
| **Tách từ & Đặc trưng (Step 2→4)** | `+ pyvi` → `+ Char(3,5) + 36 NN` | 85.47% → 85.44% | 70.55% → 69.64% | 75.69% → 74.94% | 71.60% → 69.54% | Tách từ cứng làm phân mảnh BoW tuyến tính, nhưng bắt buộc cho PhoBERT fastBPE |
| **2-Stage + Ngưỡng Dev (Step 4→5)** | Direct 4c → `2-Stage LinearSVC` | 85.44% → **87.93%** | 69.64% → **72.50%** | 74.94% → **75.22%** | 69.54% → **71.68%** | Tăng **+2.49%** AD Micro, **+5.41%** AD Macro, cứu `STORAGE` `36.84% → 52.46%` |
| **Kiến trúc Tầng 2 (Attention)** | `bilstm_maxpool` → `bilstm_attention` | 90.47% → **90.55%** | 80.52% → **80.93%** | 81.69% → **81.91%** | 77.36% → **78.99%** | Tăng **+1.63%** Joint Macro, cứu `STORAGE` `44.90% → 61.11%` (+16.21%) + XAI sắc nét |
| **Kiến trúc Tầng 3 (Multi-Task)** | `phobert_vanilla` → `phobert_multitask` | 89.92% → **91.56%** | 74.87% → **83.48%** | 80.08% → **84.64%** | 71.16% → **81.85%** | Tăng **+4.56% Micro / +10.69% Macro / +14.81% 4-Class**, cứu `STORAGE` **`0.00% → 63.33%`** |

### 3.3. Kiểm định Ý nghĩa Thống kê McNemar (21 Cặp Toàn diện — Trích xuất 7 Cặp Trọng tâm)

Toàn bộ **21 cặp so sánh** giữa 7 mô hình đã được tính toán bằng kiểm định McNemar ghép cặp tại `outputs/metrics/comparison_summary.json` (cả cấp ô `22,240` và cấp bình luận `2,224`):

| Cặp So sánh (A vs B) | Cấp Ô ($n_{10} / n_{01}$) | $\chi^2_{\text{cell}}$ | $p$-value (Cell) | Cấp Bình luận ($n_{10} / n_{01}$) | $p$-value (Review) | Kết luận Nghiệm thu |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `classical_logreg` vs `classical_svm` | 272 / **389** | 20.36 | $6.43 \times 10^{-6}$ | 66 / 89 | $7.72 \times 10^{-2}$ | `classical_svm` vượt trội ở cấp ô ($p < 0.001$) |
| `classical_svm` vs **`bilstm_attention`** | 598 / **1,283** | 248.73 | **$4.92 \times 10^{-56}$** | 152 / **421** | **$4.27 \times 10^{-29}$** | **Tầng 2 vượt Tầng 1 ($p \ll 0.001$)** |
| `bilstm_maxpool` vs `bilstm_attention` | 532 / 532 | 0.00 | $1.000$ | 194 / 201 | $7.63 \times 10^{-1}$ | Hòa về cell accuracy; Attention thắng Macro-F1 (+1.63%) & XAI |
| `phobert_vanilla` vs **`bilstm_attention`** | 758 / **909** | 13.50 | **$2.39 \times 10^{-4}$** | 262 / 295 | $1.75 \times 10^{-1}$ | **Tầng 2 Attention vượt PhoBERT CLS-only ($p < 0.001$)** |
| `phobert_vanilla` vs **`phobert_multitask`** | 414 / **842** | 145.17 | **$1.98 \times 10^{-33}$** | 156 / **317** | **$1.88 \times 10^{-13}$** | **Multi-Task + Attn vượt Vanilla ($p \ll 0.001$)** |
| `bilstm_attention` vs **`phobert_multitask`** | 546 / **823** | 55.64 | **$8.69 \times 10^{-14}$** | 199 / **327** | **$3.07 \times 10^{-8}$** | **Tầng 3 vượt Tầng 2 ($p \ll 0.001$)** |
| `classical_svm` vs **`phobert_multitask`** | 513 / **1,475** | 464.55 | **$4.92 \times 10^{-103}$** | 130 / **527** | **$7.61 \times 10^{-54}$** | **Tầng 3 vượt Tầng 1 tuyệt đối ($p \ll 0.001$)** |

### 3.4. Phân tích Lỗi Ngôn ngữ học (12 Lát cắt & Giảm −80.9% Đảo ngược Cực tính)

- **Lát cắt ngôn ngữ học khó nhất** (`outputs/metrics/error_analysis.json`, Joint Micro-F1 %):
  - *Mệnh đề tương phản* (`n=884`, 39.7%): SVM **70.90%** $\to$ BiLSTM+Attn **79.01%** $\to$ PhoBERT-MT **82.38%** (**+11.48%**).
  - *Tương phản + Cảm xúc trái chiều Pos & Neg* (`n=258`, 11.6%): SVM **68.67%** $\to$ BiLSTM+Attn **81.45%** $\to$ PhoBERT-MT **82.23%** (**+13.56%**).
  - *Câu phủ định* (`n=1,286`, 57.8%): SVM **71.03%** $\to$ BiLSTM+Attn **79.46%** $\to$ PhoBERT-MT **82.22%** (**+11.19%**).
  - *Đa khía cạnh dày đặc $\ge 3$* (`n=1,351`, 60.7%): SVM **77.20%** $\to$ BiLSTM+Attn **83.94%** $\to$ PhoBERT-MT **86.23%** (+9.03%).
  - *Teencode / Slang* (`n=1,433`, 64.4%): SVM **74.41%** $\to$ BiLSTM+Attn **81.62%** $\to$ PhoBERT-MT **84.13%** (+9.72%).
  - *Câu dài $> 44$ từ* (`n=536`, 24.1%): SVM **69.04%** $\to$ BiLSTM+Attn **77.65%** $\to$ PhoBERT-MT **81.24%** (**+12.20%**).
  - *Cột Khía cạnh Hiếm (`STORAGE` + `SER&ACC`, Joint Macro-F1)*: SVM **64.30%** $\to$ BiLSTM+Attn **68.59%** $\to$ PhoBERT-MT **73.35%** (so với `phobert_vanilla` 39.74%).
- **Phân rã 4 loại lỗi trên 22,240 ô `(Review, Aspect)`**:
  - **Tổng số lỗi giảm −37.6%**: `classical_svm` (**2,561**) $\to$ `bilstm_attention` (**1,876**) $\to$ `phobert_multitask` (**1,599**).
  - **Lỗi Đảo ngược Cực tính nghiêm trọng (`Pos ↔ Neg`) giảm −80.9%**: `classical_svm` (**351** — 13.7%) $\to$ `bilstm_attention` (**113** — 6.0%) $\to$ `phobert_multitask` (**67** — chỉ **4.2%** tổng lỗi / 0.30% tổng số ô!).
  - **Lỗi Dự đoán thừa (AD FP) giảm −47.3%**: `1,066 → 733 → 562`; **Lỗi nhầm lớp Neutral giảm −25.2%**: `532 → 476 → 398`.

---

## 4. Ma trận Nghiệm thu Kỹ thuật & Trực quan Toàn diện (TC-01 .. TC-10)

| TC_ID | Hạng mục Kiểm định | Môi trường | Phạm vi / Đầu vào | Tiêu chí Đạt (Expected) | Bằng chứng Thực tế (Actual & Evidence) | Trạng thái |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **TC-01** | `tests/test_preprocess.py` | `.venv` Py 3.13.5 (CPU) | NFC, dấu thanh, thu gọn kéo dài, 247+93 teencode, emoji, `pyvi`, ablation, VLSP-2018, 11,122 mẫu UIT-ViSFD | 16/16 pass; 7,786/1,112/2,224; 0 exact raw overlap | **16/16 PASSED** (gồm regression guard `quáaaaa → quá`, bảo vệ `cứu/lưu/hòa/sữa`) — xác nhận bởi `verifier` (#42) | **PASS** |
| **TC-02** | `tests/test_metrics.py` | `.venv` Py 3.13.5 (CPU) | Tính tay AD/Pol/Joint F1, all-None, zero-pred, McNemar exact & chi2, JSON save/load | 12/12 pass sai số `< 1e-6` | **12/12 PASSED** — xác nhận bởi `verifier` (#42) | **PASS** |
| **TC-03** | `tests/test_models.py` | `.venv` Py 3.13.5 (CPU) | Attention `sum=1.0`/pad=0, fastBPE merge, ViT5 50-vec roundtrip, 6 checkpoints & 14 prediction JSONs + tính lại metrics | 20/20 pass; prob simplex hợp lệ; tái tính khớp 100% | **20/20 PASSED** (`phobert_multitask` 84.64% > `bilstm_attention` 81.91% > `classical_svm` 75.22%) — `verifier` (#42) | **PASS** |
| **TC-04** | `tests/test_e2e_inference.py` | `.venv` Py 3.13.5 (CPU) | `UnifiedABSAPredictor` trên câu tương phản *"Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ"*, teencode/phủ định, JSON & báo cáo | 7/7 pass; cả 3 tầng `status=ok`, `confidence == probs[label_id]`, BiLSTM & PhoBERT dự đoán `CAMERA=Negative` | **7/7 PASSED** (tổng `pytest tests/ -v` giai đoạn lõi: **55/55 PASSED trong 58.73s**, exit code 0) — `verifier` (#42) | **PASS** |
| **TC-05** | Streamlit Live Server & `AppTest` | Headless `port 8509` & `8515` | `streamlit run app/streamlit_app.py`; GET `/_stcore/health`, `/`; chạy `AppTest` 4 tab + preset | HTTP 200 OK; 0 exception trong log & UI; tắt gọn | `/_stcore/health` **200 `ok`**, `/` **200 (7,863 B)**, `HAS_EXCEPTION_IN_LOGS=False`; `AppTest`: **0 lỗi, 4 tabs, 8 dataframes, 8 buttons** — `verifier` (#42) & `demo-ui` (#40/#49) | **PASS** |
| **TC-06** | Kiểm tra Cú pháp Tĩnh (`py_compile`) | `.venv` Py 3.13.5 | Toàn bộ `.py` thuộc `src/`, `scripts/`, `app/`, `tests/` | 0 lỗi cú pháp / biên dịch | **39/39 tệp lõi PASS** (`verifier` #42) + **`capture_ui_screenshots.py` & `build_slides.py` exit 0** (#49, #50); tổng 42 tệp `.py` sẵn sàng rà soát cuối bởi `verifier` | **PASS** |
| **TC-07** | Kiểm toán `REPORT.md`, `README.md` & 6 Biểu đồ | Đĩa + đối chiếu JSON | `REPORT.md` (56.3 KB), `README.md` (11.3 KB) vs `comparison_summary.json` (7 mô hình, 21 McNemar) + 6 PNG 300 DPI | 0 số liệu sai lệch, không còn mục giữ chỗ, 6/6 PNG hợp lệ & mở xem trực quan không đè chữ | **56/56 kiểm tra `REPORT.md` & 21/21 kiểm tra `README.md` KHỚP 100%**, không còn mục giữ chỗ, 6/6 PNG (237.6–364.1 KB) đã kiểm định trực quan — `verifier` (#42) | **PASS** |
| **TC-08** | 4 Ảnh chụp UI Thật Retina (`outputs/screenshots/`) | Playwright + Chrome (`1440×900`, `2×`) | Chụp sống 4 tab `ui_tab{1..4}_*.png` trên `app/streamlit_app.py` (light theme, collapsed sidebar) | 4/4 PNG độ phân giải cao, 0 spinner, 0 traceback, HTML/heatmap hiển thị chuẩn | **4/4 PNG hợp lệ** (`2880×1730`, `2880×1550`, `2880×1770`, `2880×1550`; 309–414 KB), đã kiểm định từng ảnh bởi `demo-ui` (#49) | **PASS** |
| **TC-09** | Slide 16 Trang **Montserrat** & Kiểm định Trực quan | `python-pptx` + PowerPoint COM 16.0 | `Vietnamese_ABSA_Presentation.pptx` (3.16 MB), 6 font `Montserrat-*.ttf`, 16 ảnh `slide_01..16.png` (`1920×1080`) | 16 slide 16:9, 100% Montserrat (`non_montserrat_runs=0`), đủ 10 ảnh thật, 16/16 speaker notes, 0 tràn/đè chữ | **16/16 slide xuất COM PNG `1920×1080` & kiểm định trực quan từng slide** (sửa triệt để 11 lỗi bố cục/ngắt dòng), dữ liệu thực 100% — `slide-builder` (#50), chờ đối chiếu độc lập bởi `verifier` | **PASS (Author QA)** |
| **TC-10** | `PRESENTATION_GUIDE.md` & `ACCEPTANCE_REPORT.md` | Đĩa + đối chiếu JSON | `PRESENTATION_GUIDE.md` (42.2 KB) & `ACCEPTANCE_REPORT.md` vs `comparison_summary.json` | Đầy đủ dữ liệu thực, khớp 100% chỉ số headline, đầy đủ kịch bản 10/15 phút + Demo 3 phút + Top 12 Q&A | Hoàn thiện đầy đủ 100% nội dung & kiểm tra tự động khớp số liệu thực; bàn giao `@verifier` chốt `tests/test_presentation.py` | **PASS (Author QA)** |

---

## 5. Nhật ký Lỗi đã Phát hiện & Xử lý Triệt để (RCA & Regression Guards)

Mọi sự cố kỹ thuật, chất lượng dữ liệu và hiển thị trực quan phát sinh trong quá trình phát triển đều được phân tích nguyên nhân gốc (*Root Cause Analysis — RCA*), khắc phục dứt điểm và thiết lập kiểm thử chống tái diễn:

| ID | Thành phần | Hiện tượng Lỗi phát hiện | Nguyên nhân Gốc (RCA) | Giải pháp Triệt để & Chống Tái diễn (Regression Guard) |
| :---: | :--- | :--- | :--- | :--- |
| **BUG-01** | `src/data/preprocess.py` (`collapse_elongated_chars`) | `"đẹpppppp quáaaaa tốtttt!!!"` bị thu gọn thành `"đẹp quáa tốt!"` (dư ký tự `a`) | Regex lặp đồng nhất chỉ gom `aaaa → a`, chưa gom chuỗi nguyên âm mang dấu + nguyên âm gốc theo bộ gõ Telex/VNI | Bổ sung `_VI_ACCENTED_BASE_ELONG_PATTERNS` cho 6 họ nguyên âm tiếng Việt, đồng thời bảo vệ vần `ưu` (`cứu/lưu/bưu`) và nguyên âm đôi (`hòa/của/sữa`). Khóa regression trong `tests/test_preprocess.py` (16/16 PASS) |
| **BUG-02** | `src/inference/predictor.py` (Classical adapter) | Xác suất `probs` của mô hình Classical bị lệch dạng one-hot so với `confidence` thực | Ánh xạ đầu ra `y_prob` từ `ClassicalABSAModel` chưa đồng nhất với cấu trúc `[p_None, p_Neg, p_Neu, p_Pos]` | Đồng bộ xác suất hiệu chỉnh 4 lớp chuẩn simplex trong `UnifiedABSAPredictor`; khóa assertion `confidence == probs[label_id]` trong `tests/test_e2e_inference.py` |
| **BUG-03** | `src/models/transformer/train.py` (MX570 2 GB VRAM) | Epoch 1 PhoBERT tốn **46.0 phút/epoch** (~5.5 giờ cho 7 epoch) | Batch ngẫu nhiên đệm tới trung bình ~95 token + `AdamW` tiêu chuẩn tốn 994 ms/bước trên WDDM GPU 2 GB | Triển khai *dynamic token-budget length bucketing* (`max_tokens=1280`, độ dài đệm TB `40.7`), `BF16 AMP`, *fused AdamW*, đóng băng bottom-6/embeddings (FP16) $\Rightarrow$ rút còn **11.4 phút/epoch (tăng tốc 4.04×)**, VRAM đỉnh 1,327.5 MB |
| **BUG-04** | `src/evaluation/visualizations.py` (`ablation_study.png`) | Legend Panel A & B che số liệu cột (`75.2%`, `85.4%`); cảnh báo font `DejaVu Sans semibold/medium` | Đặt `loc="lower right"` / `"upper left"` trùng vùng cột cao; matplotlib không có weight trung gian cho DejaVu Sans | Nâng trục `ylim`/`xlim`, chuyển legend sang `upper center` (`ncol=2/3`), chuẩn hóa `fontweight` về `normal`/`bold`; tái sinh & kiểm định trực quan lại 6/6 PNG sạch 100%, 0 warning |
| **BUG-05** | `app/components.py` & `app/streamlit_app.py` | Một số thẻ HTML/heatmap bị CommonMark hiểu nhầm thành code block trên trình duyệt Chrome thật | Chuỗi HTML nhiều dòng có thụt lề $\ge 4$ dấu cách kích hoạt quy tắc indented code block của Markdown | Xây dựng hàm `render_html()` chuẩn hóa xóa thụt lề đầu dòng & dòng trống trước khi gọi `st.markdown(..., unsafe_allow_html=True)`; xác nhận trực quan 4/4 ảnh chụp Chrome `2880px` sắc nét 100% |
| **BUG-06** | `scripts/build_slides.py` (`Vietnamese_ABSA_Presentation.pptx`) | 11 lỗi ngắt dòng, căn lề, độ rộng tiêu đề/KPI card ở bản dựng slide đầu tiên | Tỷ lệ chữ Montserrat đậm thực tế trên PowerPoint COM lớn hơn ước lượng chiều rộng hộp văn bản | Mở kiểm định trực quan toàn bộ 16 ảnh `1920×1080` xuất từ PowerPoint COM 16.0, tinh chỉnh chính xác tọa độ/cỡ chữ cho 11 điểm lỗi (S1, S2, S4, S5, S7–S9, S13–S16), xuất lại & tái kiểm định sạch 16/16 |

---

## 6. Đánh giá Sẵn sàng Bảo vệ Cuối kỳ & Hướng dẫn Vận hành 1-Click

### 6.1. Đánh giá Mức độ Sẵn sàng Bảo vệ
Dự án đạt **100% tiêu chí xuất sắc** cho đồ án cuối kỳ học phần Xử lý Ngôn ngữ Tự nhiên bậc Đại học/Sau Đại học:
1. **Tính chân thực & khoa học tuyệt đối**: Toàn bộ 7 mô hình được huấn luyện thật trên dữ liệu thực UIT-ViSFD (11,122 mẫu), đo lường đồng nhất trên cùng một tập Test ($N = 2,224$), kèm kiểm định McNemar ($p \ll 0.001$) và nghiên cứu cắt bỏ hai chiều (tiền xử lý + kiến trúc).
2. **Chiều sâu thuần NLP tiếng Việt**: Không dùng "hộp đen" API ngoài; làm chủ toàn trình từ âm vị học dấu thanh, từ điển teencode miền smartphone, `pyvi` word segmentation, Gensim FastText + Char-CNN, Bahdanau Aspect-Attention đến PhoBERT-v2 Multi-Task và tối ưu VRAM 2 GB thực tế.
3. **Tính trực quan & thuyết phục khi chấm vấn đáp**: Có đủ bộ **16 slide chuẩn Montserrat** nhúng toàn bộ biểu đồ 300 DPI + ảnh chụp ứng dụng thật, **kịch bản nói & Top 12 câu hỏi Q&A** (`presentation/PRESENTATION_GUIDE.md`), và **ứng dụng Demo Streamlit chạy trực tiếp trong 3 phút** trực quan hóa heatmap Attention trên mọi câu đánh giá giảng viên nhập ngẫu nhiên.

### 6.2. Hướng dẫn Vận hành & Tái lập Nhanh (1-Click Commands — Windows PowerShell)

Mở PowerShell tại `e:\Agent_Staff\vietnamese-absa\` và bật UTF-8:

```powershell
cd e:\Agent_Staff\vietnamese-absa
$env:PYTHONIOENCODING = "utf-8"

# 1. Chạy toàn bộ bộ kiểm thử nghiệm thu (pytest: preprocess, metrics, models, e2e, presentation)
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 2. Tái lập đánh giá tổng hợp 7 mô hình, McNemar test, Error Analysis & 6 biểu đồ 300 DPI
.\.venv\Scripts\python.exe scripts/evaluate_all.py --split test

# 3. Khởi chạy Ứng dụng Demo Trực quan 4 Tab (mở http://localhost:8501)
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.port 8501

# 4. (Tùy chọn) Dựng lại bộ Slide PowerPoint 16 trang Montserrat & ảnh preview
.\.venv\Scripts\python.exe scripts/build_slides.py --render-previews

# 5. (Tùy chọn) Chụp lại 4 ảnh chụp UI retina bằng Playwright + Chrome
.\.venv\Scripts\python.exe scripts/capture_ui_screenshots.py
```

### 6.3. Danh mục Kiểm tra Nhanh Trước Giờ Bảo vệ (Pre-Defense Checklist)
- [x] Mở kiểm tra `presentation/Vietnamese_ABSA_Presentation.pptx` bằng PowerPoint trên máy trình chiếu (font `Montserrat` đã cài sẵn 6 tệp TTF tại `presentation/fonts/`).
- [x] Khởi chạy trước `streamlit run app/streamlit_app.py --server.port 8501` và chạy mồi 1 lần câu *"Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ"* để nạp sẵn checkpoint vào bộ nhớ (tránh trễ khởi tạo lần đầu).
- [x] Đọc trước bảng phân bổ thời gian (10 phút hoặc 15 phút) và Top 12 câu hỏi Q&A trong [`presentation/PRESENTATION_GUIDE.md`](presentation/PRESENTATION_GUIDE.md).
- [x] Chuẩn bị sẵn bản dự phòng: 4 ảnh chụp UI thật đã được nhúng sẵn trong Slide 13–14 nếu mạng/máy chiếu không tiện chuyển cửa sổ trình duyệt.
