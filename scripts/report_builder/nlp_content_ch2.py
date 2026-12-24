# -*- coding: utf-8 -*-
"""
CHƯƠNG 2: BỘ DỮ LIỆU HUẤN LUYỆN UIT-ViSFD, TIỀN XỬ LÝ THUẦN NLP VÀ THIẾT KẾ KIẾN TRÚC 3 TẦNG
Bao gồm hình ảnh thực của tệp dữ liệu Train.csv & train.jsonl, EDA B&W, Pipeline 7 bước & OMML gốc.
"""
from pathlib import Path
from vku_docx_engine import (
    m_omath, m_r, m_sub, m_sup, m_frac, m_paren, m_sum,
)

FIG_DIR = Path(r"e:\Agent_Staff\vietnamese-absa\reports\figures_bw")


def build_chapter_2(eng):
    eng.add_chapter("CHƯƠNG 2. BỘ DỮ LIỆU HUẤN LUYỆN, TIỀN XỬ LÝ THUẦN NLP VÀ THIẾT KẾ KIẾN TRÚC 3 TẦNG", page_break=True)

    eng.add_p(
        "Chương 2 trình bày chi tiết cấu trúc vật lý của bộ dữ liệu huấn luyện UIT-ViSFD kèm hình ảnh minh họa trực tiếp các bản ghi thực trong tệp dữ liệu gốc và tệp sau tiền xử lý, kết quả phân tích khám phá ngôn ngữ học (EDA), đường ống tiền xử lý 7 bước dành riêng cho tiếng Việt, và thiết kế toán học của cả 3 tầng kiến trúc mô hình."
    )

    # =========================================================================
    # 2.1 BỘ DỮ LIỆU HUẤN LUYỆN THỰC TẾ UIT-ViSFD
    # =========================================================================
    eng.add_h2("2.1. Bộ dữ liệu huấn luyện thực tế UIT-ViSFD")
    eng.add_h3("2.1.1. Cấu trúc tệp dữ liệu gốc và tệp sau tiền xử lý")
    eng.add_p(
        "Đề tài sử dụng bộ dữ liệu chuẩn công khai UIT-ViSFD (Vietnamese Smartphone Feedback Dataset) [1] gồm 11.122 đánh giá thực tế về điện thoại thông minh của người dùng Việt Nam. Dữ liệu gốc được lưu dưới dạng CSV mã hóa UTF-8 tại thư mục dữ liệu (Train.csv – 2,24 MB, Dev.csv – 0,31 MB, Test.csv – 0,64 MB) với năm trường thông tin chính: index, comment, n_star, date_time và chuỗi nhãn dạng {ASPECT#Polarity}."
    )
    eng.add_figure(
        str(FIG_DIR / "F2_01_Raw_Train_CSV_Snapshot_BW.png"),
        "Hình 2-1. Hình ảnh minh họa các dòng dữ liệu thực đầu tiên trong tệp huấn luyện gốc Train.csv",
    )
    eng.add_p(
        "Sau khi chạy kịch bản chuẩn bị dữ liệu (scripts/prepare_data.py), toàn bộ nhãn chuỗi được phân tích và chuẩn hóa sang định dạng JSONL (train.jsonl – 7,09 MB, dev.jsonl – 0,99 MB, test.jsonl – 2,02 MB). Mỗi bản ghi lưu đồng thời văn bản gốc (text), văn bản đã chuẩn hóa (text_norm), văn bản đã tách từ (text_segmented) và vector nhãn 10 chiều cố định (label_vector) nhận giá trị thuộc {0, 1, 2, 3} như minh họa ở Hình 2-2."
    )
    eng.add_figure(
        str(FIG_DIR / "F2_02_Processed_JSONL_Structure_BW.png"),
        "Hình 2-2. Cấu trúc bản ghi dữ liệu đã chuẩn hóa và mã hóa vector 10 khía cạnh trong tệp train.jsonl",
    )

    eng.add_h3("2.1.2. Phân chia tập dữ liệu và kiểm định không rò rỉ")
    eng.add_p(
        "Tỷ lệ phân chia Train/Dev/Test tuân thủ đúng bản phát hành gốc (70% / 10% / 20%) và được kiểm toán trùng lặp chéo nhằm đảm bảo tính khách quan tuyệt đối của kết quả thực nghiệm (Bảng 2-1). Có 170 bình luận chỉ mang nhãn {OTHERS} được biểu diễn bằng vector toàn 0 để đo lường khả năng từ chối dự đoán thừa khía cạnh của mô hình."
    )
    eng.add_table(
        "Phân bố số lượng đánh giá và điểm sao trên ba tập Train, Dev, Test của UIT-ViSFD",
        ["Tập dữ liệu", "Số đánh giá", "Tỷ lệ", "1 sao", "2 sao", "3 sao", "4 sao", "5 sao"],
        [
            ["Train", "7.786", "70,01%", "1.271", "567", "1.012", "1.266", "3.670"],
            ["Dev", "1.112", "10,00%", "172", "81", "156", "188", "515"],
            ["Test", "2.224", "20,00%", "388", "181", "258", "397", "1.000"],
            ["Tổng cộng", "11.122", "100,00%", "1.831", "829", "1.426", "1.851", "5.185"],
        ],
        col_widths_cm=[2.6, 2.3, 2.0, 1.8, 1.8, 1.8, 1.8, 2.1],
        font_pt=9.5,
        alignments=["L", "C", "C", "C", "C", "C", "C", "C"],
        highlight_rows=[3],
        table_code="2-1",
    )
    eng.add_bullet(
        "Kiểm định trùng lặp chuỗi gốc chính xác (exact raw overlap): Train–Dev = 0 mẫu, Train–Test = 0 mẫu, Dev–Test = 0 mẫu.",
        bold_prefix="Không rò rỉ dữ liệu: ",
    )
    eng.add_bullet(
        "Bộ chuyển đổi dữ liệu liên miền VLSP-2018 (src/data/vlsp_adapter.py) được tích hợp sẵn để đọc và ánh xạ chuẩn nhãn Nhà hàng / Khách sạn [4] về cùng cấu trúc JSONL thống nhất.",
        bold_prefix="Khả năng mở rộng đa miền: ",
    )

    eng.add_h2("2.2. Phân tích khám phá ngôn ngữ học (EDA)")
    eng.add_p(
        "Trên toàn bộ 11.122 đánh giá tồn tại 33.910 lượt đề cập cặp (Khía cạnh, Cực tính), trong đó Tích cực (Positive) chiếm 19.124 lượt (56,4%), Tiêu cực (Negative) chiếm 10.685 lượt (31,5%) và Trung lập (Neutral) chỉ chiếm 4.101 lượt (12,1%). Chi tiết mất cân bằng theo từng khía cạnh được thống kê ở Bảng 2-2 và trực quan hóa trên biểu đồ đen trắng có họa tiết gạch chéo ở Hình 2-3."
    )
    eng.add_table(
        "Phân bố 10 khía cạnh theo 3 lớp cực tính và tỷ lệ mất cân bằng trên UIT-ViSFD",
        ["Khía cạnh", "Lượt nhắc", "Tỷ lệ (%)", "Negative", "Neutral", "Positive", "None:Active"],
        [
            ["GENERAL (Tổng thể)", "6.936", "62,36%", "1.370", "407", "5.159", "0,60 : 1"],
            ["PERFORMANCE (Hiệu năng)", "5.894", "52,99%", "2.160", "552", "3.182", "0,89 : 1"],
            ["BATTERY (Pin & Sạc)", "5.122", "46,05%", "1.746", "492", "2.884", "1,17 : 1"],
            ["FEATURES (Tính năng)", "3.734", "33,57%", "2.351", "283", "1.100", "1,98 : 1"],
            ["CAMERA (Camera)", "3.030", "27,24%", "886", "395", "1.749", "2,67 : 1"],
            ["PRICE (Giá cả)", "2.882", "25,91%", "431", "1.608", "843", "2,86 : 1"],
            ["SER&ACC (Dịch vụ & PK)", "2.878", "25,88%", "732", "147", "1.999", "2,86 : 1"],
            ["DESIGN (Thiết kế)", "1.963", "17,65%", "438", "117", "1.408", "4,67 : 1"],
            ["SCREEN (Màn hình)", "1.339", "12,04%", "542", "85", "712", "7,31 : 1"],
            ["STORAGE (Bộ nhớ)", "132", "1,19%", "29", "15", "88", "83,26 : 1"],
        ],
        col_widths_cm=[4.5, 1.9, 1.8, 1.9, 1.9, 1.9, 2.3],
        font_pt=9.2,
        alignments=["L", "C", "C", "C", "C", "C", "C"],
        highlight_rows=[9],
        table_code="2-2",
    )
    eng.add_figure(
        str(FIG_DIR / "F2_03_EDA_Aspect_Polarity_BW.png"),
        "Hình 2-3. Phân bố 10 khía cạnh theo 3 lớp cực tính trên bộ dữ liệu UIT-ViSFD",
    )
    eng.add_p("Các chỉ báo ngôn ngữ học nổi bật thu được từ eda_stats.json gồm:")
    eng.add_bullet("Trung bình mỗi đánh giá nhắc 3,049 khía cạnh; 85,21% bình luận (9.477 mẫu) đề cập từ 2 khía cạnh trở lên.", bold_prefix="Mật độ đa khía cạnh cao: ")
    eng.add_bullet("Có tới 24,52% bình luận (2.727 mẫu) đồng thời chứa cả khía cạnh Tích cực lẫn Tiêu cực trong cùng một câu.", bold_prefix="Xung đột cảm xúc nội câu: ")
    eng.add_bullet("Teencode và tiếng lóng xuất hiện trong 70,66% bình luận (phổ biến nhất: ko, ok, k, đc, sài, dc, đt, tgdd, cam, nv, bin); câu phủ định chiếm 63,35%; câu tương phản chiếm 27,79% (39,7% khi mở rộng bộ liên từ).", bold_prefix="Hiện tượng ngôn ngữ mạng: ")
    eng.add_bullet("Độ dài câu sau tách từ trung bình 36,39 token (p95 = 79, p99 = 108, tối đa 201), do đó ngưỡng max_length = 128 bao phủ tới 99,65% toàn bộ bộ dữ liệu.", bold_prefix="Phân bố độ dài câu: ")

    # =========================================================================
    # 2.3 ĐƯỜNG ỐNG TIỀN XỬ LÝ THUẦN NLP TIẾNG VIỆT 7 BƯỚC
    # =========================================================================
    eng.add_h2("2.3. Đường ống tiền xử lý thuần NLP tiếng Việt 7 bước")
    eng.add_p(
        "Để xử lý triệt để nhiễu ngôn ngữ mạng mà không làm hỏng các từ tiếng Việt hợp lệ hoặc thông số kỹ thuật, hệ thống xây dựng đường ống tiền xử lý 7 bước độc lập có cờ bật/tắt phục vụ nghiên cứu cắt bỏ và hiển thị vết biến đổi trực tiếp trên giao diện Demo (Hình 2-4 và Bảng 2-3)."
    )
    eng.add_figure(
        str(FIG_DIR / "F2_04_Preprocessing_7Step_Pipeline_BW.png"),
        "Hình 2-4. Quy trình tiền xử lý thuần NLP tiếng Việt 7 bước kèm ví dụ vết biến đổi thực tế",
    )
    eng.add_table(
        "Tổng hợp các quy tắc chuẩn hóa và cơ chế bảo vệ âm vị học tiếng Việt",
        ["Bước", "Tác vụ chính", "Ví dụ chuyển đổi", "Quy tắc an toàn / bảo vệ"],
        [
            ["1", "Unicode NFC & dọn khoảng trắng", "Dạng tổ hợp → dựng sẵn", "Loại bỏ ký tự điều khiển vô hình, giữ dấu câu cảm xúc."],
            ["2", "Chuẩn hóa dấu thanh kiểu cũ→mới", "hoà → hòa; thuỷ → thủy", "Không biến đổi âm tiết đóng (toàn, hoàng) và âm đầu qu-/gi-."],
            ["3", "Ánh xạ Emoji/Emoticon", "biểu cảm buồn → emoji_neg", "Chuyển biểu tượng thành token từ vựng có nghĩa rõ ràng."],
            ["4", "Thu gọn ký tự kéo dài", "đẹpppp quáaaaa → đẹp quá", "Bảo vệ vần hợp lệ ưu (cứu, lưu, bưu) và nguyên âm đôi (hòa, sữa)."],
            ["5", "Chuẩn hóa 340 mục Teencode", "ko→không; đc→được; cam→camera", "247 từ đơn + 93 cụm đa âm; bảo vệ 500k, 4k, 5000mAh, 3G/4G."],
            ["6", "Chính sách chữ hoa/thường", "Mặc định giữ chữ hoa", "Giữ tên thương hiệu và chữ hoa chuẩn cho PhoBERT fastBPE."],
            ["7", "Tách từ tiếng Việt (pyvi)", "màn hình → màn_hình", "Đầu vào text_norm cho Tầng 1; text_segmented cho Tầng 2 & 3."],
        ],
        col_widths_cm=[1.1, 4.3, 4.5, 6.3],
        font_pt=9.2,
        alignments=["C", "L", "L", "L"],
        table_code="2-3",
    )

    # =========================================================================
    # 2.4 THIẾT KẾ CHI TIẾT 3 TẦNG KIẾN TRÚC MÔ HÌNH
    # =========================================================================
    eng.add_h2("2.4. Thiết kế chi tiết 3 tầng kiến trúc mô hình")
    eng.add_h3("2.4.1. Tầng 1 — Học máy cổ điển 2 giai đoạn (LinearSVC & Logistic Regression)")
    eng.add_p(
        "Không gian đặc trưng kết hợp (FeatureUnion) gồm tổng cộng 48.542 chiều: Word TF-IDF (1,2), Character-within-word TF-IDF (3,5) bắt lỗi chính tả và biến thể hình thái, cùng 36 đặc trưng ngôn ngữ học tiếng Việt (đếm từ phủ định, cặp phủ định–cảm xúc, liên từ tương phản, mật độ từ khóa 10 khía cạnh, dấu câu và độ dài câu)."
    )
    eng.add_rich_p([
        "Kiến trúc 2 giai đoạn tách riêng bộ phân loại nhị phân phát hiện khía cạnh ",
        ("P(z", {"italic": True}), ("a", {"italic": True, "sub": True}), (" = 1 | X)", {"italic": True}),
        " (với ngưỡng quyết định τ", ("a", {"italic": True, "sub": True}),
        " tối ưu riêng cho từng khía cạnh trên tập Dev) và bộ phân loại cực tính 3 lớp cân bằng trọng số ",
        ("P(p", {"italic": True}), ("a", {"italic": True, "sub": True}), (" = c | z", {"italic": True}), ("a", {"italic": True, "sub": True}), (" = 1, X)", {"italic": True}),
        ". Xác suất hợp nhất 4 lớp được xác định theo (2.1)–(2.2):",
    ])
    eng.add_formula([
        {
            "omml": m_omath([
                m_r("P(", upright=True), m_sub(m_r("y"), m_r("a")), m_r(" = 0 | X) = 1 − P(", upright=True),
                m_sub(m_r("z"), m_r("a")), m_r(" = 1 | X)", upright=True),
            ]),
            "num": "(2.1)",
        },
        {
            "omml": m_omath([
                m_r("P(", upright=True), m_sub(m_r("y"), m_r("a")), m_r(" = c | X) = P(", upright=True),
                m_sub(m_r("z"), m_r("a")), m_r(" = 1 | X) · P(", upright=True),
                m_sub(m_r("p"), m_r("a")), m_r(" = c | ", upright=True),
                m_sub(m_r("z"), m_r("a")), m_r(" = 1, X),   c ∈ {1, 2, 3}", upright=True),
            ]),
            "num": "(2.2)",
        },
    ], label="Hợp nhất xác suất 4 lớp của mô hình phân tách 2 giai đoạn Tầng 1")

    eng.add_h3("2.4.2. Tầng 2 — BiLSTM kết hợp Self-Attention và 10-Query Aspect Attention")
    eng.add_p(
        "Mạng Tầng 2 kết hợp biểu diễn từ miền chuyên biệt Gensim FastText 200 chiều (bao phủ 100% tập từ vựng 4.353 từ) với nhánh Char-CNN đa tỷ lệ (kernel 2, 3, 4; mỗi loại 32 bộ lọc tạo vector 96 chiều), đưa qua 2 tầng BiLSTM (hidden_dim = 192 mỗi chiều → 384 chiều), lớp tinh chỉnh Multi-Head Self-Attention 4 đầu và khối chú ý cộng tính Bahdanau [5] gồm 10 vector truy vấn học được (Hình 2-5)."
    )
    eng.add_figure(
        str(FIG_DIR / "F2_05_Tier2_BiLSTM_Attention_Arch_BW.png"),
        "Hình 2-5. Kiến trúc mạng chuỗi sâu Tầng 2 (BiLSTM + Self-Attention + 10-Query Aspect Attention)",
    )
    eng.add_p(
        "Trọng số chú ý chuẩn hóa có mặt nạ và vector ngữ cảnh riêng cho từng khía cạnh a được tính theo hệ phương trình (2.3)–(2.5), bảo đảm tổng trọng số trên các token hợp lệ luôn bằng đúng 1,0:"
    )
    eng.add_formula([
        {
            "omml": m_omath([
                m_sub(m_r("e"), m_r("a,t")),
                m_r(" = ", upright=True),
                m_sub(m_sup(m_r("v", bold=True), m_r("⊤", upright=True)), m_r("a")),
                m_r(" · tanh", upright=True),
                m_paren([
                    m_sub(m_r("W", bold=True), m_r("h")), m_sub(m_r("h", bold=True), m_r("t")),
                    m_r(" + ", upright=True),
                    m_sub(m_r("W", bold=True), m_r("q")), m_sub(m_r("q", bold=True), m_r("a")),
                    m_r(" + b", upright=True),
                ]),
            ]),
            "num": "(2.3)",
        },
        {
            "omml": m_omath([
                m_sub(m_r("α"), m_r("a,t")),
                m_r(" = ", upright=True),
                m_frac(
                    [m_r("exp(", upright=True), m_sub(m_r("e"), m_r("a,t")), m_r(") · 𝕀(t ∈ V)", upright=True)],
                    [m_sum([m_r("exp(", upright=True), m_sub(m_r("e"), m_r("a,t′")), m_r(") · 𝕀(t′ ∈ V)", upright=True)], sub=m_r("t′=1"), sup=m_r("T"))],
                ),
            ]),
            "num": "(2.4)",
        },
        {
            "omml": m_omath([
                m_sub(m_r("c", bold=True), m_r("a")),
                m_r(" = ", upright=True),
                m_sum([m_sub(m_r("α"), m_r("a,t")), m_r(" · ", upright=True), m_sub(m_r("h", bold=True), m_r("t"))], sub=m_r("t=1"), sup=m_r("T")),
            ]),
            "num": "(2.5)",
        },
    ], label="Cơ chế Aspect-Specific Bahdanau Attention trích xuất ngữ cảnh độc lập theo từng khía cạnh")

    eng.add_h3("2.4.3. Tầng 3 — PhoBERT-base-v2 Multi-Task và tối ưu VRAM 2 GB")
    eng.add_p(
        "Mô hình chủ lực Tầng 3 nâng cấp backbone vinai/phobert-base-v2 [2] (12 tầng Transformer, 137,44 triệu tham số) bằng bốn cải tiến: (1) gộp có trọng số học được 4 tầng Transformer cuối (Last-4-Layer Weighted Pooling); (2) lớp 10-Query Aspect Attention nối ghép với biểu diễn [CLS] và trung bình toàn câu; (3) kiến trúc đa nhiệm 3 đầu ra (AD, Polarity, Joint 4-Class kèm 5× Multi-Sample Dropout [7]); và (4) kỹ thuật tối ưu cho GPU phổ thông NVIDIA GeForce MX570 2 GB VRAM (đóng băng embedding và 6 tầng dưới ở FP16, mở băng 6 tầng trên với BF16 AMP, fused AdamW và dynamic token-budget length bucketing với max_tokens = 1.280), giúp rút ngắn thời gian mỗi epoch từ 46,0 phút xuống 11,4 phút (tăng tốc 4,04 lần, VRAM đỉnh 1.327,5 MB) như mô tả tại Hình 2-6."
    )
    eng.add_figure(
        str(FIG_DIR / "F2_06_Tier3_PhoBERT_MultiTask_Arch_BW.png"),
        "Hình 2-6. Kiến trúc mạng Transformer Tầng 3 (PhoBERT-base-v2 Multi-Task + 10-Query Aspect Attention)",
    )
    eng.add_p(
        "Hàm mất mát đa nhiệm sử dụng Class-Balanced Focal Loss [6] (γ = 1,0, label smoothing = 0,02) và hòa trộn xác suất đầu ra tại thời điểm suy luận với hệ số α_fuse = 0,70 được tối ưu trên tập Dev theo các công thức (2.6)–(2.8):"
    )
    eng.add_formula([
        {
            "omml": m_omath([
                m_r("FL(", upright=True), m_sub(m_r("p"), m_r("t")), m_r(") = −", upright=True),
                m_sub(m_r("α"), m_r("t")),
                m_sup(m_paren([m_r("1 − ", upright=True), m_sub(m_r("p"), m_r("t"))]), m_r("γ")),
                m_r(" · log(", upright=True), m_sub(m_r("p"), m_r("t")), m_r(")", upright=True),
            ]),
            "num": "(2.6)",
        },
        {
            "omml": m_omath([
                m_r("L", bold=True, upright=True),
                m_r(" = ", upright=True),
                m_sub(m_r("L"), m_r("joint", upright=True)),
                m_r(" + 0,5 · ", upright=True),
                m_sub(m_r("L"), m_r("AD", upright=True)),
                m_r(" + 0,5 · ", upright=True),
                m_sub(m_r("L"), m_r("pol", upright=True)),
            ]),
            "num": "(2.7)",
        },
        {
            "omml": m_omath([
                m_r("P(", upright=True), m_sub(m_r("y"), m_r("a")), m_r(" = c) = ", upright=True),
                m_sub(m_r("α"), m_r("fuse", upright=True)),
                m_sub(m_r("p"), m_r("a,c", upright=True)),
                m_sup(m_r("", upright=True), m_r("(joint)", upright=True)),
                m_r(" + (1 − ", upright=True),
                m_sub(m_r("α"), m_r("fuse", upright=True)),
                m_r(") · ", upright=True),
                m_sub(m_r("p"), m_r("a,c", upright=True)),
                m_sup(m_r("", upright=True), m_r("(dec)", upright=True)),
            ]),
            "num": "(2.8)",
        },
    ], label="Hàm mất mát Focal Loss đa nhiệm và công thức hòa trộn xác suất suy luận")
