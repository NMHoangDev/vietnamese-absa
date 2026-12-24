# -*- coding: utf-8 -*-
"""
CHƯƠNG 3: THỰC NGHIỆM, ĐÁNH GIÁ ĐỊNH LƯỢNG, NGHIÊN CỨU CẮT BỎ VÀ PHÂN TÍCH LỖI
Toàn bộ số liệu khớp 100% outputs/metrics/*.json (UIT-ViSFD Test N = 2.224).
"""
from pathlib import Path
from vku_docx_engine import (
    m_omath, m_r, m_sub, m_sup, m_sub_sup, m_frac, m_paren, m_abs, m_sum,
)

FIG_DIR = Path(r"e:\Agent_Staff\vietnamese-absa\reports\figures_bw")


def build_chapter_3(eng):
    eng.add_chapter("CHƯƠNG 3. THỰC NGHIỆM, ĐÁNH GIÁ ĐỊNH LƯỢNG VÀ PHÂN TÍCH LỖI NGÔN NGỮ HỌC", page_break=True)

    eng.add_p(
        "Chương 3 trình bày cấu hình phần cứng, siêu tham số huấn luyện, định nghĩa các độ đo chuẩn hóa, đường cong hội tụ thực tế, bảng xếp hạng toàn diện 07 mô hình qua 3 tầng kiến trúc, kết quả nghiên cứu cắt bỏ (Ablation Study), kiểm định ý nghĩa thống kê McNemar, phân tích lỗi trên 12 lát cắt ngôn ngữ học và kiểm chứng định lượng khả năng diễn giải trọng số Attention."
    )

    eng.add_h2("3.1. Thiết lập thực nghiệm và hệ thống độ đo chuẩn hóa")
    eng.add_h3("3.1.1. Môi trường phần cứng và siêu tham số huấn luyện")
    eng.add_p(
        "Toàn bộ thực nghiệm được chạy với hạt giống ngẫu nhiên cố định SEED = 42 trên máy trạm CPU Intel Core i7-1255U (10 nhân / 12 luồng, 15,69 GB RAM), GPU NVIDIA GeForce MX570 (2,0 GB VRAM, hỗ trợ BF16), Windows 11, Python 3.13.5, PyTorch 2.14.1+cu126 và Transformers 4.57.6. Siêu tham số của các mô hình chính được tóm tắt trong Bảng 3-1."
    )
    eng.add_table(
        "Cấu hình siêu tham số huấn luyện chính của các mô hình 3 tầng",
        ["Mô hình", "Tầng", "Tham số huấn luyện", "Siêu tham số cốt lõi"],
        [
            ["classical_svm", "Tầng 1", "48.542 đặc trưng", "C_ad=0,5; C_pol=1,0 (balanced); ngưỡng Dev τₐ ∈ [0,14; 0,54]."],
            ["classical_logreg", "Tầng 1", "48.542 đặc trưng", "C_ad=4,0; C_pol=2,0; class_weight=balanced."],
            ["bilstm_attention", "Tầng 2", "3,99M tham số", "FastText 200d; hidden=192; 4 heads; batch=64; AdamW lr=2e-3; best ep.17."],
            ["bilstm_maxpool", "Tầng 2", "3,52M tham số", "Cùng backbone BiLSTM, thay Attn bằng Max+Mean Pool; best ep.20."],
            ["phobert_vanilla", "Tầng 3", "44,96M / 137,4M", "Top-6 layers; [CLS]-only head; BF16; 4 epoch (42,57 phút, best ep.3)."],
            ["phobert_multitask", "Tầng 3", "44,96M / 137,4M", "Top-6 layers; Last-4 + 10-Q Attn + 3 Heads; lr_bb=4e-5; lr_head=3e-4; 6 ep (68,52 phút)."],
        ],
        col_widths_cm=[3.2, 1.6, 3.0, 8.4],
        font_pt=9.0,
        alignments=["L", "C", "C", "L"],
        table_code="3-1",
    )

    eng.add_h3("3.1.2. Các độ đo đánh giá chuẩn và kiểm định McNemar")
    eng.add_p(
        "Hiệu năng mô hình được đo lường trên cùng tập kiểm thử chính thức UIT-ViSFD (2.224 bình luận × 10 khía cạnh = 22.240 ô dự đoán). Độ đo chính là Joint Micro-F1 và Joint Macro-F1 khớp chính xác cả khía cạnh lẫn cực tính; kiểm định ghép cặp McNemar [8] có hiệu chỉnh liên tục được dùng để chứng minh tính có ý nghĩa thống kê giữa các tầng theo hệ công thức (3.1)–(3.3):"
    )
    eng.add_formula([
        {
            "omml": m_omath([
                m_sub_sup(m_r("F1"), m_r("micro", upright=True), m_r("joint", upright=True)),
                m_r(" = ", upright=True),
                m_frac(
                    [m_r("2 · ", upright=True), m_abs([m_r("G ∩ P")])],
                    [m_abs(m_r("G")), m_r(" + ", upright=True), m_abs(m_r("P"))],
                ),
            ]),
            "num": "(3.1)",
        },
        {
            "omml": m_omath([
                m_sub_sup(m_r("F1"), m_r("macro", upright=True), m_r("joint", upright=True)),
                m_r(" = ", upright=True),
                m_frac([m_r("1", upright=True)], [m_r("10", upright=True)]),
                m_sum([m_sub_sup(m_r("F1"), m_r("a"), m_r("joint", upright=True))], sub=m_r("a=1"), sup=m_r("10")),
            ]),
            "num": "(3.2)",
        },
        {
            "omml": m_omath([
                m_sup(m_r("χ"), m_r("2", upright=True)),
                m_r(" = ", upright=True),
                m_frac(
                    [m_sup(m_paren([m_abs([m_sub(m_r("n"), m_r("10", upright=True)), m_r(" − ", upright=True), m_sub(m_r("n"), m_r("01", upright=True))]), m_r(" − 1", upright=True)]), m_r("2", upright=True))],
                    [m_sub(m_r("n"), m_r("10", upright=True)), m_r(" + ", upright=True), m_sub(m_r("n"), m_r("01", upright=True))],
                ),
            ]),
            "num": "(3.3)",
        },
    ], label="Độ đo Joint Micro/Macro-F1 và thống kê kiểm định McNemar hiệu chỉnh liên tục")

    eng.add_h2("3.2. Quá trình hội tụ và bảng xếp hạng tổng thể 07 mô hình")
    eng.add_p(
        "Hình 3-1 ghi lại đường cong mất mát huấn luyện và tiến trình cải thiện Joint Micro-F1 trên tập Dev của các mô hình học sâu. Ở phobert_multitask, điểm Dev tăng mạnh từ 75,63% (Epoch 1) lên 82,98% (Epoch 4) và hội tụ ổn định quanh 83,04% ở Epoch 6 (đạt 83,63% sau bước tinh chỉnh ngưỡng Dev và hòa trộn xác suất)."
    )
    eng.add_figure(
        str(FIG_DIR / "F3_01_Training_Curves_BW.png"),
        "Hình 3-1. Đường cong mất mát huấn luyện và Joint Micro-F1 trên tập Dev của Tầng 2 và Tầng 3",
    )
    eng.add_p(
        "Kết quả kiểm thử chính thức trên tập Test UIT-ViSFD (N = 2.224) được tổng hợp trong Bảng 3-2 và trực quan hóa trên biểu đồ đen trắng ở Hình 3-2."
    )
    eng.add_table(
        "Bảng xếp hạng hiệu năng 07 mô hình trên tập Test UIT-ViSFD (N = 2.224)",
        ["Mô hình", "Tầng", "AD Micro", "AD Macro", "Pol Macro\n(Gold)", "Joint\nMicro-F1", "Joint\nMacro-F1", "Exact\nReview", "Latency\n(ms)"],
        [
            ["classical_logreg", "T1", "87,58%", "84,98%", "72,26%", "73,60%", "69,83%", "31,79%", "2,65"],
            ["classical_svm_direct4", "T1", "85,44%", "80,11%", "69,64%", "74,94%", "69,54%", "33,41%", "2,77"],
            ["classical_svm", "T1", "87,93%", "85,52%", "72,50%", "75,22%", "71,68%", "32,82%", "3,13"],
            ["bilstm_maxpool", "T2", "90,47%", "87,69%", "80,52%", "81,69%", "77,36%", "44,60%", "3,33"],
            ["bilstm_attention", "T2", "90,55%", "87,72%", "80,93%", "81,91%", "78,99%", "44,92%", "9,37"],
            ["phobert_vanilla", "T3", "89,92%", "80,29%", "74,87%", "80,08%", "71,16%", "43,44%", "51,23"],
            ["phobert_multitask", "T3", "91,56%", "89,47%", "83,48%", "84,64%", "81,85%", "50,67%", "54,81"],
        ],
        col_widths_cm=[3.6, 1.0, 1.6, 1.6, 1.7, 1.7, 1.7, 1.6, 1.7],
        font_pt=8.7,
        alignments=["L", "C", "C", "C", "C", "C", "C", "C", "C"],
        highlight_rows=[6],
        table_code="3-2",
    )
    eng.add_figure(
        str(FIG_DIR / "F3_02_Model_Comparison_Bar_BW.png"),
        "Hình 3-2. So sánh trực quan 4 độ đo chính giữa 07 mô hình qua 3 tầng kiến trúc",
    )
    eng.add_p(
        "Một phát hiện khoa học đáng chú ý là mô hình Tầng 2 bilstm_attention (chỉ 3,99M tham số, 81,91% Joint Micro / 78,99% Joint Macro) vượt hoàn toàn phobert_vanilla dùng vector [CLS] đơn thuần (137M tham số, 80,08% / 71,16%), khẳng định rằng cơ chế trích xuất ngữ cảnh riêng cho từng khía cạnh quan trọng không kém sức mạnh của backbone tiền huấn luyện."
    )

    eng.add_h2("3.3. Hiệu năng chi tiết theo 10 khía cạnh và nút thắt lớp Neutral")
    eng.add_p(
        "Bảng 3-3 và bản đồ nhiệt thang xám Hình 3-3 cho thấy phobert_multitask dẫn đầu tuyệt đối trên cả 10/10 khía cạnh, đặc biệt tạo cú nhảy lớn ở các khía cạnh ngữ cảnh ngầm như DESIGN (+14,74%), SCREEN (+14,04%) và giải cứu hoàn toàn khía cạnh đuôi dài STORAGE (từ 0,00% ở phobert_vanilla lên 63,33%)."
    )
    eng.add_table(
        "Chỉ số Joint ABSA F1 (%) trên từng khía cạnh của tập Test UIT-ViSFD",
        ["Khía cạnh", "Support", "LogReg", "SVM 2-St", "BiLSTM\nMaxPool", "BiLSTM\n+ Attn", "PhoBERT\nVanilla", "PhoBERT\nMT (T3)"],
        [
            ["BATTERY", "1.014", "75,74%", "79,05%", "84,30%", "85,85%", "83,62%", "87,05%"],
            ["CAMERA", "588", "76,18%", "76,62%", "86,53%", "88,17%", "80,72%", "89,06%"],
            ["DESIGN", "398", "67,30%", "69,36%", "82,45%", "80,32%", "77,79%", "84,10%"],
            ["FEATURES", "711", "69,59%", "72,39%", "78,74%", "78,59%", "74,60%", "80,60%"],
            ["GENERAL", "1.381", "76,43%", "77,60%", "85,31%", "84,83%", "84,78%", "87,52%"],
            ["PERFORMANCE", "1.172", "74,78%", "75,96%", "81,64%", "81,85%", "80,17%", "84,56%"],
            ["PRICE", "569", "71,77%", "71,94%", "76,11%", "75,90%", "75,68%", "79,50%"],
            ["SCREEN", "269", "62,79%", "65,33%", "77,68%", "77,19%", "74,77%", "79,37%"],
            ["SER&ACC", "593", "75,12%", "76,14%", "75,93%", "76,08%", "79,48%", "83,36%"],
            ["STORAGE", "27", "48,57%", "52,46%", "44,90%", "61,11%", "0,00%", "63,33%"],
            ["Macro Avg", "6.722", "69,83%", "71,68%", "77,36%", "78,99%", "71,16%", "81,85%"],
        ],
        col_widths_cm=[3.2, 1.5, 1.7, 1.8, 1.9, 1.9, 2.0, 2.2],
        font_pt=8.7,
        alignments=["L", "C", "C", "C", "C", "C", "C", "C"],
        highlight_rows=[9, 10],
        table_code="3-3",
    )
    eng.add_figure(
        str(FIG_DIR / "F3_03_Per_Aspect_Heatmap_BW.png"),
        "Hình 3-3. Bản đồ nhiệt thang xám chỉ số Joint F1 (%) theo 10 khía cạnh trên 07 mô hình",
    )
    eng.add_table(
        "So sánh điểm F1 theo từng lớp cực tính (Giải quyết nút thắt lớp Neutral)",
        ["Mô hình", "Gold Negative", "Gold Neutral", "Gold Positive", "E2E Negative", "E2E Neutral", "E2E Positive"],
        [
            ["classical_svm", "79,53%", "50,29%", "87,67%", "85,79%", "53,25%", "90,56%"],
            ["phobert_vanilla", "84,12%", "50,13%", "90,36%", "90,81%", "54,30%", "93,43%"],
            ["bilstm_attention", "85,60%", "65,44%", "91,74%", "92,22%", "68,35%", "94,23%"],
            ["phobert_multitask", "87,55%", "70,14%", "92,75%", "93,79%", "73,25%", "95,81%"],
        ],
        col_widths_cm=[3.6, 2.1, 2.1, 2.1, 2.1, 2.1, 2.1],
        font_pt=9.2,
        alignments=["L", "C", "C", "C", "C", "C", "C"],
        highlight_rows=[3],
        table_code="3-4",
    )

    eng.add_h2("3.4. Nghiên cứu cắt bỏ (Ablation Study) và kiểm định McNemar")
    eng.add_p(
        "Kết quả khảo sát 5 bước cắt bỏ tiền xử lý ở Tầng 1 (Bảng 3-5) và đối chứng kiến trúc ở Tầng 2/Tầng 3 (Hình 3-4) xác nhận rõ giá trị thực nghiệm của từng thành phần kỹ thuật:"
    )
    eng.add_table(
        "Nghiên cứu cắt bỏ 5 bước tiền xử lý và đặc trưng trên Tầng 1 (Test UIT-ViSFD)",
        ["Bước", "Cấu hình thực nghiệm", "Số đ.trưng", "AD Micro", "Pol Macro", "Joint Micro", "Joint Macro"],
        [
            ["1", "Raw text + Word TF-IDF (1,2), Direct 4c", "31.504", "84,70%", "69,35%", "74,47%", "70,33%"],
            ["2", "+ Chuẩn hóa 340 mục Teencode", "29.291", "85,47%", "70,55%", "75,69%", "71,60%"],
            ["3", "+ Tách từ pyvi (ghép cứng từ đôi)", "28.541", "84,92%", "69,96%", "74,86%", "70,69%"],
            ["4", "+ Char (3,5) + 36 đặc trưng NN (Direct 4c)", "48.542", "85,44%", "69,64%", "74,94%", "69,54%"],
            ["5", "+ Phân tách 2-Stage + Ngưỡng Dev", "48.542", "87,93%", "72,50%", "75,22%", "71,68%"],
        ],
        col_widths_cm=[1.1, 6.1, 2.0, 1.7, 1.7, 1.8, 1.8],
        font_pt=8.9,
        alignments=["C", "L", "C", "C", "C", "C", "C"],
        highlight_rows=[1, 4],
        table_code="3-5",
    )
    eng.add_figure(
        str(FIG_DIR / "F3_04_Ablation_Study_BW.png"),
        "Hình 3-4. Nghiên cứu cắt bỏ tiền xử lý (Tầng 1) và cắt bỏ kiến trúc sâu (Tầng 2 & Tầng 3)",
    )
    eng.add_table(
        "Kiểm định ý nghĩa thống kê McNemar ghép cặp trên tập Test (7 cặp trọng tâm)",
        ["Cặp so sánh (A vs B)", "Cấp ô (n10 / n01)", "χ² (cell)", "p-value (cell)", "Kết luận (α = 0,01)"],
        [
            ["classical_logreg vs classical_svm", "272 / 389", "20,36", "6,43 × 10⁻⁶", "SVM vượt trội rõ ở cấp ô"],
            ["classical_svm vs bilstm_attention", "598 / 1.283", "248,73", "4,92 × 10⁻⁵⁶", "Tầng 2 vượt trội Tầng 1"],
            ["bilstm_maxpool vs bilstm_attention", "532 / 532", "0,00", "1,000", "Hòa ô; Attn thắng Macro + XAI"],
            ["phobert_vanilla vs bilstm_attention", "758 / 909", "13,50", "2,39 × 10⁻⁴", "BiLSTM+Attn vượt PhoBERT-CLS"],
            ["phobert_vanilla vs phobert_multitask", "414 / 842", "145,17", "1,98 × 10⁻³³", "Multi-Task vượt Vanilla"],
            ["bilstm_attention vs phobert_multitask", "546 / 823", "55,64", "8,69 × 10⁻¹⁴", "Tầng 3 vượt trội Tầng 2"],
            ["classical_svm vs phobert_multitask", "513 / 1.475", "464,55", "4,92 × 10⁻¹⁰³", "Tầng 3 vượt trội tuyệt đối"],
        ],
        col_widths_cm=[5.4, 2.5, 1.8, 2.6, 3.9],
        font_pt=8.9,
        alignments=["L", "C", "C", "C", "L"],
        highlight_rows=[4, 5, 6],
        table_code="3-6",
    )

    eng.add_h2("3.5. Phân tích lỗi ngôn ngữ học và giải thích XAI Attention")
    eng.add_p(
        "Để hiểu sâu bản chất cải thiện qua 3 tầng, nhóm đánh giá định lượng trên 12 lát cắt ngôn ngữ học (Bảng 3-7, Hình 3-5) và phân rã 4 nhóm lỗi trên toàn bộ 22.240 ô dự đoán (Bảng 3-8, Hình 3-6)."
    )
    eng.add_table(
        "Hiệu năng Joint Micro-F1 (%) theo các lát cắt ngôn ngữ học khó trên tập Test",
        ["Lát cắt ngôn ngữ học", "Số mẫu (n)", "T1: SVM", "T2: BiLSTM+Attn", "T3: PhoBERT-MT", "Δ (T3 − T1)"],
        [
            ["Toàn bộ tập Test (all)", "2.224", "75,22%", "81,91%", "84,64%", "+9,42%"],
            ["Mệnh đề tương phản", "884", "70,90%", "79,01%", "82,38%", "+11,48%"],
            ["Tương phản + trái chiều Pos & Neg", "258", "68,67%", "81,45%", "82,23%", "+13,56%"],
            ["Câu phủ định", "1.286", "71,03%", "79,46%", "82,22%", "+11,19%"],
            ["Đa khía cạnh dày đặc (≥ 3)", "1.351", "77,20%", "83,94%", "86,23%", "+9,03%"],
            ["Đơn khía cạnh (= 1)", "290", "61,54%", "69,26%", "76,35%", "+14,81%"],
            ["Teencode / tiếng lóng / kéo dài", "1.433", "74,41%", "81,62%", "84,13%", "+9,72%"],
            ["Câu dài (> 44 từ)", "536", "69,04%", "77,65%", "81,24%", "+12,20%"],
        ],
        col_widths_cm=[5.6, 2.0, 1.9, 2.4, 2.4, 1.9],
        font_pt=9.0,
        alignments=["L", "C", "C", "C", "C", "C"],
        highlight_rows=[2, 7],
        table_code="3-7",
    )
    eng.add_figure(
        str(FIG_DIR / "F3_05_Linguistic_Error_Slices_BW.png"),
        "Hình 3-5. Hiệu năng Joint Micro-F1 theo lát cắt ngôn ngữ học qua 3 tầng mô hình",
    )
    eng.add_table(
        "Phân rã 4 nhóm lỗi trên toàn bộ 22.240 ô (Review, Aspect) của tập Test",
        ["Mô hình", "Tổng ô sai", "Bỏ sót (AD FN)", "Dự đoán thừa (FP)", "Nhầm Neutral", "Đảo cực tính Pos↔Neg"],
        [
            ["classical_svm", "2.561", "612 (23,9%)", "1.066 (41,6%)", "532 (20,8%)", "351 (13,7%)"],
            ["phobert_vanilla", "2.027", "646 (31,9%)", "716 (35,3%)", "500 (24,7%)", "165 (8,1%)"],
            ["bilstm_attention", "1.876", "554 (29,5%)", "733 (39,1%)", "476 (25,4%)", "113 (6,0%)"],
            ["phobert_multitask", "1.599", "572 (35,8%)", "562 (35,1%)", "398 (24,9%)", "67 (4,2%)"],
        ],
        col_widths_cm=[3.4, 2.0, 2.7, 2.8, 2.5, 2.8],
        font_pt=8.9,
        alignments=["L", "C", "C", "C", "C", "C"],
        highlight_rows=[3],
        table_code="3-8",
    )
    eng.add_figure(
        str(FIG_DIR / "F3_06_Confusion_Matrix_Error_Tax_BW.png"),
        "Hình 3-6. Ma trận nhầm lẫn 4×4 của PhoBERT-MT và phân rã 4 loại lỗi qua các tầng",
    )
    eng.add_p(
        "Tổng số lỗi ô giảm 37,6% (từ 2.561 xuống 1.599), trong đó lỗi nghiêm trọng nhất là đảo ngược cực tính (Pos ↔ Neg) giảm tới 80,9% (từ 351 xuống chỉ còn 67/22.240 ô, tương đương 0,30%). Hình 3-7 minh họa trực tiếp phân phối trọng số Attention của mô hình trên câu tương phản \"Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ\": BATTERY dồn 94,81% trọng số vào \"trâu\" và \"Pin\"; SCREEN tập trung 79,31% vào \"màn\" và \"đẹp\"; trong khi CAMERA dồn 98,45% vào \"camera chụp đêm quá tệ\" và phớt lờ hoàn toàn hai mệnh đề khen trước đó."
    )
    eng.add_figure(
        str(FIG_DIR / "F3_07_XAI_Attention_Weights_BW.png"),
        "Hình 3-7. Phân phối trọng số XAI Attention tách biệt 3 khía cạnh trên câu tương phản",
    )
