# -*- coding: utf-8 -*-
"""
KẾT LUẬN (KHÔNG ĐÁNH SỐ CHƯƠNG 5!) VÀ TÀI LIỆU THAM KHẢO [1]..[8]
Chuẩn VKU — 0 trích dẫn thừa, 1-to-1 tuyệt đối với thân bài.
"""


def build_conclusion_and_refs(eng):
    eng.add_chapter("KẾT LUẬN", page_break=True)

    eng.add_p(
        "Đề tài \"Phân tích Cảm xúc theo Khía cạnh Tiếng Việt (Vietnamese ABSA) thuần NLP 3 tầng và nền tảng ứng dụng ViPulse\" đã hoàn thành trọn vẹn từ khâu khảo sát, chuẩn hóa bộ dữ liệu thực UIT-ViSFD (11.122 đánh giá), thiết kế – huấn luyện 07 mô hình qua 3 tầng kiến trúc, nghiên cứu cắt bỏ – kiểm định thống kê – phân tích lỗi ngôn ngữ học, đến đóng gói hai ứng dụng hoàn chỉnh phục vụ trực tiếp trình diễn học thuật và vận hành doanh nghiệp nội bộ."
    )

    eng.add_h2("1. Tổng kết các kết quả chính đạt được")
    eng.add_table(
        "Đối chiếu kết quả thực tế với 05 mục tiêu đề ra ở Chương 1",
        ["Mã", "Mục tiêu đề ra", "Kết quả thực tế đã nghiệm thu", "Đánh giá"],
        [
            ["M1", "Dữ liệu thực & sạch", "11.122 mẫu UIT-ViSFD (7.786/1.112/2.224), 0 trùng lặp chuỗi gốc, kèm adapter VLSP-2018.", "Đạt"],
            ["M2", "Tiền xử lý 7 bước", "Hoàn thiện pipeline có 340 mục teencode, bảo vệ âm vị học và truy vết từng bước.", "Đạt"],
            ["M3", "Kiến trúc 3 tầng", "Joint Micro-F1 tăng từ 75,22% (SVM) → 81,91% (BiLSTM+Attn) → 84,64% (PhoBERT-MT), p < 0,001.", "Đạt"],
            ["M4", "Khả năng giải thích XAI", "Trọng số chú ý chuẩn hóa tổng bằng 1,0 tách biệt chuẩn xác cụm từ của từng khía cạnh.", "Đạt"],
            ["M5", "Ứng dụng thực tế", "Demo Streamlit 4 tab + nền tảng ViPulse (Cascade 2,33×, Bẫy 4–5 sao AUC 0,9376, Cảnh báo F1 100%).", "Đạt"],
        ],
        col_widths_cm=[1.2, 3.6, 9.6, 1.8],
        font_pt=9.2,
        alignments=["C", "L", "L", "C"],
        table_code="KL-1",
    )

    eng.add_h2("2. Các hạn chế hiện tại")
    eng.add_bullet(
        "Do giới hạn bộ nhớ GPU thực nghiệm (NVIDIA GeForce MX570 2,0 GB VRAM), mô hình PhoBERT-base-v2 mới mở băng 6/12 tầng trên (44,96M / 137,44M tham số) và chưa thể huấn luyện đầy đủ mô hình sinh chuỗi ViT5-base.",
        bold_prefix="Giới hạn tài nguyên huấn luyện: ",
    )
    eng.add_bullet(
        "Khía cạnh đuôi dài STORAGE chỉ có 91 mẫu dương trong tập huấn luyện nên điểm Joint F1 mới dừng ở mức 63,33%, dù đã giải cứu hoàn toàn so với mức 0,00% của PhoBERT Vanilla.",
        bold_prefix="Dữ liệu khía cạnh hiếm còn mỏng: ",
    )
    eng.add_bullet(
        "Các lối nói giảm tiếng Việt như \"cũng ok\", \"cũng tạm\" nằm sát ranh giới chủ quan giữa Positive và Neutral, hiện chiếm 24,9% tổng số ô sai còn lại của mô hình tốt nhất.",
        bold_prefix="Nhập nhằng ngữ nghĩa ở lớp Neutral: ",
    )

    eng.add_h2("3. Hướng phát triển tiếp theo")
    eng.add_bullet(
        "Sử dụng GPU dung lượng lớn hơn (≥ 12–24 GB VRAM) để mở băng toàn bộ 12 tầng PhoBERT-base-v2, thử nghiệm PhoBERT-large và huấn luyện mô-đun ViT5Seq2SeqABSA sẵn có nhằm kết hợp mô hình (Ensemble).",
        bold_prefix="Mở rộng huấn luyện mô hình lớn: ",
    )
    eng.add_bullet(
        "Áp dụng tăng cường dữ liệu có kiểm soát cho khía cạnh STORAGE, kết hợp hàm mất mát có thứ tự (Ordinal Loss) phản ánh đúng quan hệ Negative < Neutral < Positive để giảm lỗi nhầm lớp Neutral.",
        bold_prefix="Cải thiện khía cạnh hiếm và lớp Neutral: ",
    )
    eng.add_bullet(
        "Thực hiện chưng cất tri thức (Knowledge Distillation) từ phobert_multitask (84,64% F1) sang bilstm_attention (3,99M tham số, 9,37 ms/mẫu) để triển khai thời gian thực trên thiết bị cấu hình thấp.",
        bold_prefix="Chưng cất tri thức cho triển khai biên: ",
    )
    eng.add_bullet(
        "Tận dụng bộ chuyển đổi VLSP-2018 và cơ chế Active Learning để mở rộng nhanh sang các ngành hàng khác như F&B, mỹ phẩm, thời trang và dịch vụ ngân hàng.",
        bold_prefix="Chuyển giao đa miền nghiệp vụ: ",
    )

    # =========================================================================
    # TÀI LIỆU THAM KHẢO ([1]..[8] — Khớp 1-1 tuyệt đối với thân bài)
    # =========================================================================
    eng.add_chapter("TÀI LIỆU THAM KHẢO", page_break=True)
    eng.add_p(
        "Danh mục các công trình khoa học, mô hình nền tảng và bộ dữ liệu chuẩn được trích dẫn trong báo cáo:"
    )
    refs = [
        ("[1] ", "Phan, L., et al. (2021). SA2SL: From Aspect-Based Sentiment Analysis to Social Listening System for Business Intelligence (UIT-ViSFD Dataset). In KSEM 2021, Springer / UIT-NLP."),
        ("[2] ", "Nguyen, D. Q., & Nguyen, A. T. (2020). PhoBERT: Pre-trained language models for Vietnamese. Findings of EMNLP 2020, pp. 1037–1042."),
        ("[3] ", "Phan, L., et al. (2022). ViT5: Pretrained Text-to-Text Transformer for Vietnamese Language Generation. NAACL-HLT 2022 Student Research Workshop, pp. 136–142."),
        ("[4] ", "Phan, H. T., et al. (2018). VLSP 2018 Shared Task: Sentiment Analysis (Aspect-Based Sentiment Analysis for Vietnamese). Journal of Computer Science and Cybernetics, VLSP 2018."),
        ("[5] ", "Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. International Conference on Learning Representations (ICLR 2015)."),
        ("[6] ", "Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal Loss for Dense Object Detection. Proceedings of IEEE ICCV 2017, pp. 2980–2988."),
        ("[7] ", "Inoue, H. (2019). Multi-Sample Dropout for Accelerated Training and Better Generalization. arXiv preprint arXiv:1905.09788."),
        ("[8] ", "McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 12(2), 153–157."),
    ]
    for code, txt in refs:
        eng.add_p(txt, bold_prefix=code, first_indent=0.0, space_before=2.5, space_after=4.0, size_pt=12.5)
