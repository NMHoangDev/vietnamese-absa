# -*- coding: utf-8 -*-
"""
CHƯƠNG 1: TỔNG QUAN ĐỀ TÀI VÀ CƠ SỞ LÝ THUYẾT PHÂN TÍCH CẢM XÚC THEO KHÍA CẠNH
Format chuẩn VKU (EduBot Standard) — In Đen Trắng — OMML Cambria Math gốc.
"""
import os
from pathlib import Path
from vku_docx_engine import (
    m_omath, m_r, m_sub, m_sup, m_frac, m_paren, m_sum, m_hat,
)

FIG_DIR = Path(r"e:\Agent_Staff\vietnamese-absa\reports\figures_bw")


def build_chapter_1(eng):
    eng.add_chapter("CHƯƠNG 1. TỔNG QUAN ĐỀ TÀI VÀ CƠ SỞ LÝ THUYẾT PHÂN TÍCH CẢM XÚC THEO KHÍA CẠNH", page_break=True)

    eng.add_p(
        "Chương 1 trình bày bối cảnh thực tiễn, mục tiêu nghiên cứu theo nguyên tắc SMART, các thách thức đặc thù của tiếng Việt trên bình luận thương mại điện tử và cơ sở lý thuyết của bài toán Phân tích Cảm xúc theo Khía cạnh (Aspect-Based Sentiment Analysis – ABSA) thuần NLP. Đây là nền tảng khoa học xuyên suốt để nhóm thiết kế đường ống tiền xử lý, huấn luyện 3 tầng kiến trúc mô hình, đánh giá thực nghiệm và xây dựng hệ thống ứng dụng thực tế ở các chương tiếp theo."
    )

    eng.add_h2("1.1. Đặt vấn đề và tính cấp thiết của đề tài")
    eng.add_h3("1.1.1. Bối cảnh thực tiễn trên sàn thương mại điện tử Việt Nam")
    eng.add_p(
        "Sự bùng nổ của thương mại điện tử tại Việt Nam kéo theo hàng triệu đánh giá sản phẩm tiếng Việt được tạo ra mỗi tháng. Khác với bài toán phân loại cảm xúc cấp văn bản vốn chỉ gán một nhãn duy nhất (Tích cực hoặc Tiêu cực) cho toàn bộ bình luận, người tiêu dùng thường nhận xét đồng thời nhiều thuộc tính sản phẩm với sắc thái trái chiều trong cùng một câu, ví dụ: \"Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ\". Nếu chỉ dựa vào điểm sao trung bình bề nổi, doanh nghiệp sẽ bỏ sót hoàn toàn những phàn nàn kỹ thuật nghiêm trọng nằm ẩn trong các đánh giá 4 hoặc 5 sao."
    )
    eng.add_p(
        "Bên cạnh đó, việc phụ thuộc vào các API mô hình ngôn ngữ lớn (LLM) thương mại nước ngoài đặt ra hai rào cản lớn cho doanh nghiệp Việt: chi phí token tăng tuyến tính theo sản lượng bình luận và nguy cơ dữ liệu khách hàng rời khỏi hạ tầng nội bộ. Do đó, việc làm chủ một hệ thống thuần NLP (Pure-NLP) tự chủ, có thể huấn luyện và triển khai nội bộ (on-premise) với khả năng diễn giải minh bạch (XAI) là nhu cầu cấp thiết cả về mặt học thuật lẫn ứng dụng thực tiễn."
    )

    eng.add_h3("1.1.2. Năm thách thức ngôn ngữ học của ABSA tiếng Việt")
    eng.add_p(
        "Phân tích cảm xúc theo khía cạnh đối với bình luận điện thoại thông minh tiếng Việt gặp năm đặc thù cốt lõi:"
    )
    eng.add_bullet(
        "Tiếng Việt là ngôn ngữ đơn lập; các từ ghép như màn_hình, điện_thoại, nhân_viên, sạc_nhanh mang nghĩa hoàn chỉnh khác hẳn từng âm tiết rời.",
        bold_prefix="Ranh giới từ phức: ",
    )
    eng.add_bullet(
        "Bình luận thực tế chứa dày đặc viết tắt (ko, k, đc, đt, tgdd, cam, nv, sài), kéo dài ký tự (đẹpppppp, quáaaaa), biến thể dấu thanh cũ/mới (hoà/hòa, thuỷ/thủy) và biểu tượng cảm xúc.",
        bold_prefix="Mật độ teencode và nhiễu chính tả cao: ",
    )
    eng.add_bullet(
        "Các liên từ tương phản như nhưng, tuy nhiên, song, cơ mà tạo ra cảm xúc ngược chiều giữa các mệnh đề; biểu diễn gộp toàn câu dễ làm trộn lẫn cực tính.",
        bold_prefix="Mệnh đề tương phản và lan truyền cực tính: ",
    )
    eng.add_bullet(
        "Các từ phủ định (không, chưa, chẳng, k) có thể đảo nghĩa tính từ đi sau hoặc xuất hiện trong thành ngữ khen ngợi tu từ như \"thứ 2 thì k ở đâu thứ nhất\".",
        bold_prefix="Phạm vi phủ định và thành ngữ tiếng Việt: ",
    )
    eng.add_bullet(
        "Lớp không đề cập (None) áp đảo ở khía cạnh hiếm (tỷ lệ None:Active lên tới 83,26:1 ở STORAGE), đồng thời lớp trung tính (Neutral) chỉ chiếm 12,1% các lượt nhắc và có ranh giới mờ với hai lớp cực tính còn lại.",
        bold_prefix="Mất cân bằng nhãn kép: ",
    )

    eng.add_h2("1.2. Mục tiêu, phạm vi và kiến trúc tổng thể đề tài")
    eng.add_p(
        "Mục tiêu nghiên cứu và triển khai của đề tài được cụ thể hóa theo nguyên tắc SMART trong Bảng 1-1 và tổng quát hóa bằng sơ đồ kiến trúc 3 tầng ở Hình 1-1."
    )
    eng.add_table(
        "Hệ thống mục tiêu đề tài theo nguyên tắc SMART",
        ["Mã", "Khía cạnh", "Mục tiêu cụ thể và tiêu chí đo lường", "Kết quả hướng tới"],
        [
            ["M1", "Dữ liệu thực & sạch", "Sử dụng bộ dữ liệu thực UIT-ViSFD (11.122 đánh giá, 10 khía cạnh × 4 nhãn), kiểm định không rò rỉ dữ liệu giữa Train/Dev/Test.", "0 trùng lặp chuỗi gốc; kèm adapter liên miền VLSP-2018."],
            ["M2", "Tiền xử lý thuần NLP", "Xây dựng đường ống 7 bước độc lập (NFC, dấu thanh, emoji, kéo dài, 340 mục teencode, tách từ pyvi) có khả năng truy vết từng bước.", "Hỗ trợ ablation định lượng từng bước tiền xử lý."],
            ["M3", "Kiến trúc 3 tầng", "Huấn luyện và so sánh có kiểm soát 07 mô hình trải rộng trên Classical ML, BiLSTM+Attention và PhoBERT-base-v2 Multi-Task.", "Kiểm định ý nghĩa thống kê McNemar p < 0,001."],
            ["M4", "Khả năng diễn giải XAI", "Xuất phân phối trọng số chú ý cấp từ chuẩn hóa (tổng bằng 1,0) cho BiLSTM/PhoBERT và trọng số TF-IDF cho SVM.", "Trực quan hóa trực tiếp trên giao diện Demo."],
            ["M5", "Ứng dụng thực tế", "Đóng gói ứng dụng Demo Streamlit (4 tab) và nền tảng doanh nghiệp ViPulse chạy nội bộ (0 đồng phí API LLM).", "Hỗ trợ CascadeRouter, Bẫy 4–5 sao và cảnh báo 24h."],
        ],
        col_widths_cm=[1.2, 3.2, 7.6, 4.2],
        font_pt=9.5,
        alignments=["C", "L", "L", "L"],
        table_code="1-1",
    )
    eng.add_figure(
        str(FIG_DIR / "F1_01_System_Overview_3Tier_BW.png"),
        "Hình 1-1. Kiến trúc tổng thể hệ thống Phân tích Cảm xúc theo Khía cạnh thuần NLP và nền tảng ViPulse",
    )

    eng.add_h2("1.3. Phát biểu toán học bài toán ABSA kết hợp")
    eng.add_rich_p([
        "Cho một bình luận tiếng Việt đầu vào ",
        ("X = (w", {"italic": True}), ("1", {"italic": True, "sub": True}),
        (", w", {"italic": True}), ("2", {"italic": True, "sub": True}),
        (", ..., w", {"italic": True}), ("T", {"italic": True, "sub": True}),
        (")", {"italic": True}),
        " và tập cố định gồm 10 khía cạnh chuẩn hóa của bộ dữ liệu UIT-ViSFD [1]: ",
        ("A", {"italic": True}),
        " = {BATTERY, CAMERA, DESIGN, FEATURES, GENERAL, PERFORMANCE, PRICE, SCREEN, SER&ACC, STORAGE}. Mỗi khía cạnh ",
        ("a ∈ A", {"italic": True}),
        " nhận một nhãn rời rạc thuộc tập 4 giá trị {0: None, 1: Negative, 2: Neutral, 3: Positive}. Bài toán ABSA kết hợp (Joint Aspect Detection & Polarity Classification) tìm hàm ánh xạ tối ưu tham số θ theo biểu thức (1.1)–(1.2):",
    ])
    eng.add_formula([
        {
            "omml": m_omath([
                m_sub(m_r("f"), m_r("θ")),
                m_r(" : X ↦ ", upright=True),
                m_hat(m_r("y", bold=True)),
                m_r(" = ", upright=True),
                m_paren([
                    m_sub(m_hat(m_r("y")), m_r("1", upright=True)),
                    m_r(", ", upright=True),
                    m_sub(m_hat(m_r("y")), m_r("2", upright=True)),
                    m_r(", …, ", upright=True),
                    m_sub(m_hat(m_r("y")), m_r("10", upright=True)),
                ]),
                m_r(" ∈ {0, 1, 2, 3}", upright=True),
                m_sup(m_r(" ", upright=True), m_r("10", upright=True)),
            ]),
            "num": "(1.1)",
        },
        {
            "omml": m_omath([
                m_sub(m_r("z"), m_r("a")),
                m_r(" = 𝕀", upright=True),
                m_paren([m_sub(m_r("y"), m_r("a")), m_r(" > 0", upright=True)]),
                m_r(" ∈ {0, 1} ;   ", upright=True),
                m_sub(m_r("p"), m_r("a")),
                m_r(" ∈ {1, 2, 3}  khi ", upright=True),
                m_sub(m_r("z"), m_r("a")),
                m_r(" = 1", upright=True),
            ]),
            "num": "(1.2)",
        },
    ], label="Biểu diễn ánh xạ ABSA kết hợp và phân rã hai tác vụ con AD – SP")
    eng.add_p(
        "Cách phân rã thành Phát hiện Khía cạnh (AD) và Phân loại Cực tính (SP) cho phép hệ thống kiểm soát riêng biệt mất cân bằng lớp None ở tác vụ AD và tập trung giải quyết ranh giới cảm xúc Negative / Neutral / Positive ở tác vụ SP."
    )

    eng.add_h2("1.4. Cơ sở lý thuyết ba tầng kiến trúc NLP")
    eng.add_h3("1.4.1. Tầng 1 — Học máy cổ điển (TF-IDF kết hợp đặc trưng ngôn ngữ học)")
    eng.add_p(
        "Tầng cơ sở kết hợp không gian vector thưa Word n-gram TF-IDF (1,2), Character-within-word TF-IDF (3,5) và các đặc trưng ngôn ngữ học tiếng Việt (từ điển phủ định, liên từ tương phản, mật độ từ khóa khía cạnh, cấu trúc độ dài câu). Mô hình LinearSVC hiệu chỉnh xác suất và Logistic Regression được triển khai theo sơ đồ phân tách 2 giai đoạn để tách biệt ranh giới phát hiện khía cạnh với bài toán phân loại cực tính 3 lớp."
    )

    eng.add_h3("1.4.2. Tầng 2 — Mạng chuỗi sâu BiLSTM và Aspect-Specific Attention")
    eng.add_p(
        "Mạng bộ nhớ ngắn-dài hai chiều (BiLSTM) đọc tuần tự cả chiều xuôi lẫn chiều ngược của câu nhằm bảo toàn trật tự từ và phạm vi phủ định. Khi tích hợp cơ chế chú ý cộng tính Bahdanau [5] với 10 vector truy vấn riêng biệt cho từng khía cạnh, mô hình có khả năng tập trung chính xác vào cụm từ mô tả Pin cho BATTERY và cụm từ mô tả Camera cho CAMERA trên cùng một câu tương phản."
    )

    eng.add_h3("1.4.3. Tầng 3 — Mô hình Transformer tiền huấn luyện tiếng Việt (PhoBERT)")
    eng.add_p(
        "PhoBERT [2] là mô hình ngôn ngữ tiền huấn luyện chuyên biệt cho tiếng Việt dựa trên kiến trúc RoBERTa và đầu vào đã tách từ (word-segmented). Việc kết hợp PhoBERT-base-v2 với gộp trọng số 4 tầng cuối, Aspect-Specific Attention, kiến trúc đa nhiệm 3 đầu ra, Multi-Sample Dropout [7] và hàm mất mát Focal Loss [6] giúp mô hình tận dụng sâu ngữ nghĩa ngữ cảnh, xử lý thành ngữ và cải thiện mạnh độ nhạy đối với lớp hiếm Neutral và khía cạnh đuôi dài STORAGE."
    )
    eng.add_p(
        "Ngoài hướng phân biệt (discriminative), kiến trúc sinh chuỗi ViT5 [3] cũng được xây dựng sẵn ở dạng mô-đun mở rộng CLI (cho các hạ tầng GPU từ 8 GB VRAM trở lên), bên cạnh bộ chuyển đổi chuẩn liên miền VLSP-2018 [4] phục vụ tổng quát hóa sang lĩnh vực nhà hàng và khách sạn."
    )
