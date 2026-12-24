# Vietnamese Aspect-Based Sentiment Analysis (UIT-ViSFD) — Pure-NLP 3-Tier System

Hệ thống **Phân tích Cảm xúc theo Khía cạnh Tiếng Việt (Vietnamese ABSA)** thuần NLP (không sử dụng LLM API thương mại), xây dựng và so sánh toàn diện **3 tầng kiến trúc** trên bộ dữ liệu thực **UIT-ViSFD** (*11,122 đánh giá điện thoại thông minh tiếng Việt, 10 khía cạnh × 4 nhãn cực tính*), kèm phân tích cắt bỏ (*ablation study*), kiểm định ý nghĩa thống kê McNemar, phân tích lỗi ngôn ngữ học thuần NLP và ứng dụng demo tương tác **Streamlit** trực quan hóa trọng số Attention.

---

## 1. Kết quả Thực nghiệm Nổi bật (Tập Test UIT-ViSFD, N = 2,224)

Tất cả số liệu dưới đây được đo trực tiếp bằng `scripts/evaluate_all.py` và lưu tại [`outputs/metrics/comparison_summary.json`](outputs/metrics/comparison_summary.json):

| Mô hình | Tầng Kiến trúc | AD Micro-F1 | AD Macro-F1 | Polarity Macro-F1 (Gold) | Polarity Macro-F1 (E2E) | **Joint Micro-F1** | **Joint Macro-F1** | 4-Class Macro-F1 | Exact Review | Độ trễ (ms/mẫu) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`phobert_multitask`** | **Tầng 3 (PhoBERT Multi-Task + Attn)** | **91.56%** | **89.47%** | **83.48%** | **87.62%** | **84.64%** | **81.85%** | **77.39%** | **50.67%** | 54.81 (GPU) |
| `bilstm_attention` | Tầng 2 (BiLSTM + Self/Aspect-Attn) | 90.55% | 87.72% | 80.93% | 84.93% | 81.91% | 78.99% | 73.79% | 44.92% | 9.37 (GPU) |
| `bilstm_maxpool` | Tầng 2 (BiLSTM-MaxPool Ablation) | 90.47% | 87.69% | 80.52% | 84.89% | 81.69% | 77.36% | 72.97% | 44.60% | 3.33 (GPU) |
| `phobert_vanilla` | Tầng 3 (PhoBERT CLS-Only Ablation) | 89.92% | 80.29% | 74.87% | 79.51% | 80.08% | 71.16% | 62.58% | 43.44% | 51.23 (GPU) |
| `classical_svm` | Tầng 1 (2-Stage LinearSVC + Dev Tune) | 87.93% | 85.52% | 72.50% | 76.53% | 75.22% | 71.68% | 62.94% | 32.82% | 3.13 (CPU) |
| `classical_svm_direct4` | Tầng 1 (Direct 4-Class SVM Baseline) | 85.44% | 80.11% | 69.64% | 79.12% | 74.94% | 69.54% | 61.32% | 33.41% | 2.77 (CPU) |
| `classical_logreg` | Tầng 1 (2-Stage Logistic Regression) | 87.58% | 84.98% | 72.26% | 76.55% | 73.60% | 69.83% | 65.24% | 31.79% | **2.65** (CPU) |

> **Phát hiện cốt lõi**:
> - **Tăng trưởng có ý nghĩa thống kê qua 3 tầng** (McNemar's test): Tầng 1 (`75.22%`) $\to$ Tầng 2 (`81.91%`, $+6.69\%$, $p = 4.92 \times 10^{-56}$) $\to$ Tầng 3 (`84.64%`, $+2.73\%$, $p = 8.69 \times 10^{-14}$).
> - **Giá trị của Aspect-Specific Attention + Multi-Task**: `phobert_multitask` vượt `phobert_vanilla` (CLS-only) tới **+4.56% Joint Micro-F1**, **+10.69% Joint Macro-F1** ($p = 1.98 \times 10^{-33}$) và cứu sống hoàn toàn khía cạnh hiếm `STORAGE` (từ **0.00%** lên **63.33%** Joint F1).
> - **Giảm 80.9% lỗi đảo ngược cực tính (`Pos ↔ Neg`)**: từ **351 lỗi** (SVM) xuống **113 lỗi** (BiLSTM+Attn) và chỉ còn **67 lỗi** (PhoBERT Multi-Task).

---

## 2. Kiến trúc Hệ thống

```mermaid
flowchart LR
    RAW["Review Tiếng Việt thô<br/>(UIT-ViSFD / VLSP-2018)"] --> PREP["Tiền xử lý Thuần NLP<br/>NFC -> Dấu thanh -> Emoji -> Kéo dài ký tự<br/>-> Từ điển Teencode (340 mục) -> pyvi"]
    PREP --> T1["Tầng 1: Classical ML<br/>Word(1,2) + Char(3,5) + 36 Đặc trưng NN<br/>2-Stage LinearSVC / LogReg"]
    PREP --> T2["Tầng 2: Deep Sequence NLP<br/>FastText 200d + Char-CNN + 2L BiLSTM<br/>MHSA + 10-Query Bahdanau Attention"]
    PREP --> T3["Tầng 3: Vietnamese Transformer<br/>PhoBERT-base-v2 + Last-4 Weighted Pool<br/>10-Query Aspect Attn + Multi-Task Heads<br/>(+ ViT5 Seq2Seq module)"]
    T1 --> EVAL["Hệ thống Đánh giá & Phân tích Lỗi<br/>AD/Polarity/Joint F1, McNemar, 12 Lát cắt NN,<br/>6 Biểu đồ 300 DPI"]
    T2 --> EVAL
    T3 --> EVAL
    T1 --> UI["UnifiedABSAPredictor &<br/>Streamlit Interactive Demo (4 Tabs)"]
    T2 --> UI
    T3 --> UI
```

### Quy ước Dữ liệu & Nhãn Chuẩn (`src/config.py`)
- **10 Khía cạnh UIT-ViSFD (thứ tự cố định)**: `BATTERY`, `CAMERA`, `DESIGN`, `FEATURES`, `GENERAL`, `PERFORMANCE`, `PRICE`, `SCREEN`, `SER&ACC`, `STORAGE`.
- **4 Nhãn Cực tính trên mỗi khía cạnh**: `0 = None`, `1 = Negative`, `2 = Neutral`, `3 = Positive`.
- **Chuyển đổi liên miền**: Hỗ trợ sẵn adapter cho chuẩn **VLSP-2018 ABSA** (Restaurant & Hotel) tại `src/data/vlsp_adapter.py`.

---

## 3. Cấu trúc Thư mục Dự án

```text
vietnamese-absa/
├── app/
│   ├── components.py               # CSS học thuật, sentiment pills, inline HTML attention heatmap
│   └── streamlit_app.py            # Ứng dụng Demo 4 tab (So sánh 3 tầng, XAI Heatmap, Benchmark, Error Explorer)
├── data/
│   ├── raw/                        # Bộ dữ liệu gốc UIT-ViSFD (Train.csv, Dev.csv, Test.csv)
│   └── processed/                  # {train,dev,test}.{jsonl,csv} + eda_stats.json
├── outputs/
│   ├── figures/                    # 6 biểu đồ học thuật 300 DPI (PNG)
│   ├── metrics/                    # JSON metrics từng mô hình, ablation, comparison_summary.json, error_analysis.json
│   ├── models/                     # Checkpoints đã huấn luyện (classical_*, bilstm_*, phobert_*)
│   └── predictions/                # Dự đoán thống nhất <model>_{dev,test}.json
├── scripts/
│   ├── prepare_data.py             # Tải UIT-ViSFD, tiền xử lý thuần NLP, kiểm tra rò rỉ & sinh eda_stats.json
│   ├── train_classical.py          # Huấn luyện Tầng 1 (SVM, LogReg) + 5-step Pure-NLP Ablation
│   ├── train_bilstm.py             # Huấn luyện Tầng 2 (BiLSTM+Aspect-Attn & BiLSTM-MaxPool Ablation)
│   ├── train_transformer.py        # Huấn luyện Tầng 3 (PhoBERT Multi-Task, PhoBERT Vanilla, XLM-R, ViT5)
│   └── evaluate_all.py             # Tổng hợp toàn bộ mô hình, McNemar test, Error Analysis & vẽ 6 biểu đồ
├── src/
│   ├── config.py                   # Hằng số dự án, đường dẫn, SEED=42
│   ├── data/                       # download.py, teencode.py, preprocess.py, dataset.py, vlsp_adapter.py
│   ├── models/
│   │   ├── classical/              # features.py (48,542 đặc trưng), model.py (2-Stage / Direct 4-class)
│   │   ├── bilstm/                 # vocab.py (Word+Char+FastText), model.py, train.py
│   │   └── transformer/            # model.py (PhoBERTMultiTaskABSA), seq2seq_vit5.py (ViT5), train.py
│   ├── evaluation/                 # metrics.py, error_analysis.py, visualizations.py
│   └── inference/                  # predictor.py (UnifiedABSAPredictor lazy loader + XAI trace)
├── tests/                          # Bộ kiểm thử pytest (preprocess, metrics, models, e2e_inference)
├── pyproject.toml & requirements.txt
├── README.md                       # Tài liệu hướng dẫn cài đặt & vận hành (tệp này)
└── REPORT.md                       # Báo cáo Khoa học Cuối kỳ đầy đủ (Tiếng Việt)
```

---

## 4. Cài đặt Môi trường (Windows PowerShell & UTF-8)

Môi trường thực nghiệm đã được kiểm định trên **Python 3.13.5**, **PyTorch 2.14.1+cu126** (NVIDIA GeForce MX570 2.0 GB VRAM / hỗ trợ chạy mượt trên CPU).

```powershell
# 1. Di chuyển vào thư mục dự án và bật UTF-8 cho tiếng Việt trên Windows
cd e:\Agent_Staff\vietnamese-absa
$env:PYTHONIOENCODING = "utf-8"

# 2. Tạo và kích hoạt môi trường ảo (nếu chưa có .venv)
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Cài đặt thư viện (cài PyTorch CUDA nếu có GPU NVIDIA, hoặc bản CPU)
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 5. Hướng dẫn Chạy Toàn bộ Quy trình (Tái lập Thực nghiệm)

### Bước 1: Tải & Tiền xử lý Bộ dữ liệu UIT-ViSFD (11,122 mẫu)
```powershell
.\.venv\Scripts\python.exe scripts/prepare_data.py
```
Sinh `data/processed/{train,dev,test}.jsonl` (7,786 / 1,112 / 2,224 mẫu, 0 trùng lặp raw text giữa các tập) và `data/processed/eda_stats.json`.

### Bước 2: Huấn luyện 3 Tầng Mô hình
```powershell
# Tầng 1: Classical Pure-NLP (2-Stage SVM, 2-Stage LogReg + 5-step Preprocessing Ablation)
.\.venv\Scripts\python.exe scripts/train_classical.py

# Tầng 2: BiLSTM + Multi-Head Self-Attention + Aspect-Specific Attention (& BiLSTM-MaxPool Ablation)
.\.venv\Scripts\python.exe scripts/train_bilstm.py --variant both

# Tầng 3: PhoBERT-base-v2 Multi-Task + Aspect-Specific Attention
.\.venv\Scripts\python.exe scripts/train_transformer.py --model phobert_multitask --epochs 6 --batch-size 16 --grad-accum 2 --max-length 128

# Tầng 3 (Ablation): PhoBERT Vanilla CLS-only
.\.venv\Scripts\python.exe scripts/train_transformer.py --model phobert_vanilla --epochs 4 --batch-size 16 --grad-accum 2 --max-length 128

# Tầng 3 (Tùy chọn Generative Seq2Seq — khuyến nghị GPU >= 8GB VRAM):
.\.venv\Scripts\python.exe scripts/train_transformer.py --model vit5 --epochs 5 --batch-size 8 --grad-accum 4
```

### Bước 3: Đánh giá Tổng hợp, Kiểm định McNemar, Phân tích Lỗi & Sinh 6 Biểu đồ 300 DPI
```powershell
.\.venv\Scripts\python.exe scripts/evaluate_all.py --split test
```
Tạo ra:
- `outputs/metrics/comparison_summary.json` & `outputs/metrics/error_analysis.json`
- 6 biểu đồ độ phân giải 300 DPI tại `outputs/figures/`:
  1. `eda_aspect_polarity_dist.png`
  2. `model_comparison_bar.png`
  3. `per_aspect_f1_heatmap.png`
  4. `ablation_study.png`
  5. `linguistic_error_slices.png`
  6. `confusion_matrix_best.png`

### Bước 4: Chạy Kiểm thử Tự động (`pytest`)
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

### Bước 5: Khởi chạy Ứng dụng Demo Tương tác Streamlit
```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.port 8501
```
Mở trình duyệt tại `http://localhost:8501` để trải nghiệm 4 chức năng chính:
1. **Dự đoán & So sánh 3 Tầng**: Nhập câu đánh giá tiếng Việt hoặc chọn 6 kịch bản ngôn ngữ học dựng sẵn (tương phản, phủ định, teencode, ẩn ý, đa khía cạnh, trung tính); xem vết biến đổi tiền xử lý từng bước và so sánh kết quả song song Tầng 1 / Tầng 2 / Tầng 3.
2. **Trực quan hóa Attention & Giải thích Mô hình**: Bản đồ nhiệt tô màu trực tiếp trên từng từ cho từng khía cạnh (BiLSTM & PhoBERT Attention) và top trọng số đặc trưng TF-IDF (Classical SVM).
3. **Bảng Tổng kết & Ablation Study**: Biểu đồ Plotly tương tác từ dữ liệu thực trong `outputs/metrics/`.
4. **Phân tích Lỗi Ngôn ngữ học**: Lọc trực tiếp các ca lỗi trên tập Test UIT-ViSFD theo 12 lát cắt ngôn ngữ học và đối chiếu Gold vs 3 Tầng.

---

## 6. Báo cáo Học thuật Đầy đủ

Xem chi tiết công thức toán học, phân tích dữ liệu EDA, thảo luận cơ chế kiến trúc, bảng kết quả 10 khía cạnh, nghiên cứu cắt bỏ, kiểm định McNemar, phân tích 7 ca lỗi thực tế và biểu đồ giải thích Attention trong **[REPORT.md](REPORT.md)**.
