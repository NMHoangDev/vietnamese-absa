# -*- coding: utf-8 -*-
"""
Master Builder — Báo Cáo Dự Án NLP Tiếng Việt (Vietnamese ABSA & ViPulse)
Chuẩn 100% Format VKU (EduBot Standard) — Ưu Tiên In Đen Trắng (B&W Print-First)
Chủ trì: Chị Thảo Văn (DOC-THAOVAN-4B8E21)
"""
import os
import sys

SKILL_SCRIPTS = r"e:\Agent_Staff\.agents\skills\vku-academic-report-studio\scripts"
BUILDER_DIR = os.path.dirname(os.path.abspath(__file__))
for p in (SKILL_SCRIPTS, BUILDER_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from vku_docx_engine import VKUAcademicReportEngine
from nlp_content_ch1 import build_chapter_1
from nlp_content_ch2 import build_chapter_2
from nlp_content_ch3 import build_chapter_3
from nlp_content_ch4 import build_chapter_4
from nlp_content_end import build_conclusion_and_refs

OUT_DOCX = r"e:\Agent_Staff\vietnamese-absa\reports\BaoCao_NLP_Vietnamese_ABSA_ViPulse_23IT086.docx"

METADATA = {
    "report_type": "BÁO CÁO ĐỒ ÁN MÔN HỌC",
    "title": "PHÂN TÍCH CẢM XÚC THEO KHÍA CẠNH TIẾNG VIỆT (VIETNAMESE ABSA) THUẦN NLP 3 TẦNG VÀ NỀN TẢNG ỨNG DỤNG VIPULSE",
    "student_line": "Sinh viên thực hiện : NGUYỄN MINH HOÀNG - 23IT086",
    "course_line": "Lớp học phần          : Xử lý ngôn ngữ tự nhiên (NLP)",
    "instructor_line": "Giảng viên hướng dẫn : Giảng viên phụ trách học phần NLP",
    "date_line": "Đà Nẵng, tháng 12 năm 2026",
    "acknowledgment_paragraphs": [
        "Em xin gửi lời cảm ơn chân thành đến tất cả những thầy cô, gia đình và bạn bè đã luôn hỗ trợ, động viên và tạo điều kiện thuận lợi để em hoàn thành báo cáo đồ án này.",
        "Trước tiên, em xin bày tỏ lòng biết ơn sâu sắc đến quý thầy cô Trường Đại học Công nghệ Thông tin và Truyền thông Việt – Hàn (VKU), đặc biệt là giảng viên phụ trách học phần Xử lý ngôn ngữ tự nhiên đã truyền đạt nền tảng kiến thức vững chắc, định hướng phương pháp nghiên cứu thực nghiệm và góp ý tận tình trong suốt quá trình thực hiện đề tài.",
        "Em xin trân trọng cảm ơn các nhóm nghiên cứu công khai bộ dữ liệu chuẩn UIT-ViSFD, mô hình ngôn ngữ tiền huấn luyện PhoBERT, ViT5 và cộng đồng mã nguồn mở PyTorch, Transformers, Scikit-learn đã tạo tiền đề dữ liệu và công cụ quý báu cho đề tài.",
        "Bên cạnh đó, em xin gửi lời cảm ơn đến gia đình đã luôn là chỗ dựa tinh thần, động viên và tiếp thêm động lực để em hoàn thành tốt các học phần cũng như sản phẩm nghiên cứu.",
        "Mặc dù đã nỗ lực hoàn thiện toàn bộ từ dữ liệu, thuật toán, kiểm định thống kê đến ứng dụng demo và báo cáo in ấn, đề tài khó tránh khỏi những thiếu sót nhất định. Em rất mong nhận được ý kiến đóng góp quý báu của quý thầy cô để hệ thống ngày càng hoàn thiện hơn.",
        "Em xin chân thành cảm ơn!",
    ],
}

ABBR_ROWS = [
    ["ABSA", "Aspect-Based Sentiment Analysis", "Phân tích cảm xúc theo từng khía cạnh sản phẩm/dịch vụ."],
    ["AD", "Aspect Detection", "Tác vụ phát hiện khía cạnh có xuất hiện trong bình luận hay không."],
    ["AMP / BF16", "Automatic Mixed Precision / Brain Float 16", "Huấn luyện nửa độ chính xác giúp tiết kiệm bộ nhớ VRAM."],
    ["BiLSTM", "Bidirectional Long Short-Term Memory", "Mạng nơ-ron hồi quy bộ nhớ ngắn-dài hai chiều."],
    ["Char-CNN", "Character Convolutional Neural Network", "Mạng tích chập cấp ký tự bắt lỗi chính tả và hình thái từ."],
    ["EDA", "Exploratory Data Analysis", "Phân tích khám phá phân bố và đặc trưng ngôn ngữ học của dữ liệu."],
    ["F1-Score", "Harmonic Mean of Precision & Recall", "Trung bình điều hòa giữa độ chính xác và độ bao phủ."],
    ["fastBPE", "Fast Byte-Pair Encoding", "Bộ tách từ phụ sử dụng cho mô hình PhoBERT-base-v2."],
    ["LLM", "Large Language Model", "Mô hình ngôn ngữ lớn (hệ thống hoàn toàn không gọi API LLM)."],
    ["MHSA", "Multi-Head Self-Attention", "Cơ chế tự chú ý đa đầu giúp nắm bắt quan hệ ngữ cảnh xa."],
    ["MSD", "Multi-Sample Dropout", "Kỹ thuật lấy trung bình nhiều nhánh Dropout chống quá khớp."],
    ["MTTD", "Mean Time To Detect", "Thời gian trung bình phát hiện sự cố khủng hoảng 24h."],
    ["NLP", "Natural Language Processing", "Xử lý ngôn ngữ tự nhiên."],
    ["OMML", "Office Math Markup Language", "Định dạng công thức toán học gốc của Microsoft Word."],
    ["ROC-AUC", "Area Under ROC Curve", "Diện tích dưới đường cong ROC đo khả năng phân tách lớp."],
    ["ROI", "Return on Investment", "Hiệu quả hoàn vốn và tiết kiệm chi phí vận hành nội bộ."],
    ["SP", "Sentiment Polarity", "Tác vụ phân loại cực tính (Negative / Neutral / Positive)."],
    ["SVM", "Support Vector Machine", "Máy vector hỗ trợ dùng ở tầng học máy cổ điển."],
    ["TF-IDF", "Term Frequency – Inverse Document Frequency", "Trọng số biểu diễn tần suất từ đặc trưng văn bản."],
    ["UIT-ViSFD", "Vietnamese Smartphone Feedback Dataset", "Bộ 11.122 đánh giá điện thoại thông minh tiếng Việt chuẩn."],
    ["VRAM", "Video Random Access Memory", "Bộ nhớ đồ họa GPU phục vụ huấn luyện và suy luận."],
    ["XAI", "Explainable Artificial Intelligence", "Trí tuệ nhân tạo có khả năng giải thích quyết định mô hình."],
]


def main():
    print("Cloning VKU base template in-place...")
    eng = VKUAcademicReportEngine(output_path=OUT_DOCX, metadata=METADATA)

    print("Adding Danh muc Bang bieu & Danh muc Tu viet tat...")
    eng.add_frontmatter_tables_and_abbreviations(
        abbr_rows=ABBR_ROWS,
        intro_text="Bảng dưới đây liệt kê các thuật ngữ và ký hiệu viết tắt thường dùng trong báo cáo đồ án Xử lý ngôn ngữ tự nhiên.",
    )

    print("Building Chapter 1...")
    build_chapter_1(eng)

    print("Building Chapter 2 (Dataset snapshots, EDA, 7-step preprocessing, 3-tier architectures)...")
    build_chapter_2(eng)

    print("Building Chapter 3 (Experiments, Ablation, McNemar, Error Analysis & XAI)...")
    build_chapter_3(eng)

    print("Building Chapter 4 (Streamlit Demo, ViPulse Platform, B&W UI Screenshots & ROI)...")
    build_chapter_4(eng)

    print("Building Conclusion & References [1]..[8]...")
    build_conclusion_and_refs(eng)

    eng.save()
    print("NLP REPORT DOCX ASSEMBLY COMPLETE!")


if __name__ == "__main__":
    main()
