# -*- coding: utf-8 -*-
"""
CHƯƠNG 4: XÂY DỰNG ỨNG DỤNG DEMO TƯƠNG TÁC VÀ NỀN TẢNG VIPULSE (ON-PREMISE)
Bao gồm ảnh chụp màn hình Demo App thật bản đen trắng độ tương phản cao, CascadeRouter,
HiddenComplaintScorer, CrisisAnomalyDetector (OMML) và bài toán ROI 0đ LLM API.
"""
from pathlib import Path
from vku_docx_engine import (
    m_omath, m_r, m_sub, m_frac, m_rad, m_paren,
)

FIG_DIR = Path(r"e:\Agent_Staff\vietnamese-absa\reports\figures_bw")


def build_chapter_4(eng):
    eng.add_chapter("CHƯƠNG 4. XÂY DỰNG ỨNG DỤNG DEMO TƯƠNG TÁC VÀ NỀN TẢNG VIPULSE", page_break=True)

    eng.add_p(
        "Chương 4 trình bày hai sản phẩm phần mềm hoàn chỉnh hiện thực hóa các mô hình đã huấn luyện ở Chương 2–3: (1) ứng dụng học thuật Streamlit gồm 4 tab trực quan hóa so sánh 3 tầng và giải thích XAI; và (2) nền tảng phân tích trải nghiệm khách hàng doanh nghiệp ViPulse / InsightGuard vận hành 100% nội bộ (On-Premise, 0 đồng phí API LLM)."
    )

    # =========================================================================
    # 4.1 ỨNG DỤNG DEMO TƯƠNG TÁC STREAMLIT (4 TAB)
    # =========================================================================
    eng.add_h2("4.1. Ứng dụng Demo nghiên cứu Streamlit (4 tab)")
    eng.add_p(
        "Ứng dụng Streamlit (app/streamlit_app.py, cổng 8501) tích hợp bộ suy luận hợp nhất UnifiedABSAPredictor nạp lười đồng thời 6 checkpoint đã huấn luyện để so sánh trực tiếp theo thời gian thực. Tab 1 tích hợp sẵn 6 kịch bản thử thách ngôn ngữ học (Bảng 4-1), hiển thị vết tiền xử lý 7 bước, độ trễ suy luận và ma trận đồng thuận giữa 3 tầng (Hình 4-1). Tab 2 hiển thị bản đồ nhiệt trọng số Attention trên từng từ của BiLSTM/PhoBERT đối chiếu với top trọng số TF-IDF của SVM (Hình 4-2). Tab 3 và Tab 4 lần lượt trình bày biểu đồ tổng kết Ablation/McNemar và trình duyệt mẫu lỗi thực tế."
    )
    eng.add_table(
        "Sáu kịch bản thử thách ngôn ngữ học tích hợp sẵn trên ứng dụng Demo Streamlit",
        ["STT", "Tên kịch bản", "Hiện tượng NLP kiểm thử", "Câu ví dụ mẫu"],
        [
            ["1", "Mệnh đề tương phản", "Tách cực tính trái ngược quanh từ \"nhưng\"", "Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ"],
            ["2", "Phủ định & sắc thái ẩn", "Phủ định kép đối lập phủ định đơn", "Máy không hề nóng khi chơi game, nhưng sạc không nhanh..."],
            ["3", "Teencode & tiếng lóng", "Chuẩn hóa viết tắt, kéo dài và emoji", "Đt xài cx đc, pin okela lắm nhg cam chụp hơi mờ vs nv tgdd..."],
            ["4", "Giá & dịch vụ hàm ý", "Nhận diện khía cạnh không nhắc trực tiếp từ khóa", "Bỏ ra hơn 20 củ mà mới dùng 2 tuần đã lỗi cảm ứng..."],
            ["5", "Đa khía cạnh mật độ cao", "Đồng thời 7 khía cạnh trong một bình luận", "Thiết kế sang trọng, màn hình 120Hz siêu mượt, chip mạnh..."],
            ["6", "Trung lập / hỗn hợp", "Phân biệt lớp hiếm Neutral", "Sản phẩm ở mức bình thường trong tầm giá, màn hình tạm ổn..."],
        ],
        col_widths_cm=[1.0, 3.6, 4.9, 6.7],
        font_pt=8.9,
        alignments=["C", "L", "L", "L"],
        table_code="4-1",
    )
    eng.add_figure(
        str(FIG_DIR / "F4_01_Demo_Streamlit_Tab1_Comparison_BW.png"),
        "Hình 4-1. Giao diện Demo Streamlit Tab 1 — Tiền xử lý 7 bước và so sánh trực tiếp 3 tầng mô hình",
        width_cm=15.4,
    )
    eng.add_figure(
        str(FIG_DIR / "F4_02_Demo_Streamlit_Tab2_Attention_BW.png"),
        "Hình 4-2. Giao diện Demo Streamlit Tab 2 — Bản đồ nhiệt XAI Attention và đặc trưng TF-IDF",
        width_cm=15.4,
    )

    # =========================================================================
    # 4.2 NỀN TẢNG DOANH NGHIỆP VIPULSE / INSIGHTGUARD
    # =========================================================================
    eng.add_h2("4.2. Nền tảng phân tích trải nghiệm khách hàng ViPulse / InsightGuard")
    eng.add_p(
        "ViPulse chuyển hóa lõi nghiên cứu ABSA 3 tầng thành một hệ thống Full-Stack hoàn chỉnh (FastAPI backend với 17+ REST API, cơ sở dữ liệu SQLite WAL, giao diện React/TypeScript/Tailwind cổng 8000). Hệ thống tích hợp ba mô-đun học máy và thống kê chuyên biệt chạy hoàn toàn nội bộ."
    )

    eng.add_h3("4.2.1. Bộ định tuyến thông minh CascadeRouter 3 tầng")
    eng.add_p(
        "Thay vì ép mọi bình luận đơn giản đi qua mạng Transformer tốn tài nguyên, CascadeRouter sử dụng hai cổng phân loại xác suất hiệu chỉnh (20 đặc trưng ở Cổng 1 và 32 đặc trưng ở Cổng 2 kết hợp entropy bất định, biên độ ngưỡng AD/Polarity, mệnh đề tương phản, phủ định và mật độ teencode). Ở chế độ mặc định cascade_balanced (τ12 = 0,2942; τ23 = 0,6318), hệ thống chỉ đẩy 23,79% câu khó nhất lên PhoBERT nhưng giữ tới 98,30% chất lượng Joint Micro-F1, tăng tốc 2,33 lần và tiết kiệm 57,02% tải tính toán (Bảng 4-2 và Hình 4-6)."
    )
    eng.add_table(
        "Hiệu năng đường biên Pareto của CascadeRouter trên tập Test UIT-ViSFD (N = 2.224)",
        ["Mô hình / Chế độ", "AD Micro", "Pol Macro", "Joint Micro", "Giữ lại vs T3", "Phân bổ T1/T2/T3", "Latency (ms)", "Tăng tốc"],
        [
            ["classical_svm (T1)", "87,93%", "72,50%", "75,22%", "88,87%", "100 / 0 / 0%", "3,13", "17,50×"],
            ["bilstm_attention (T2)", "90,55%", "80,93%", "81,91%", "96,77%", "0 / 100 / 0%", "9,37", "5,85×"],
            ["phobert_multitask (T3)", "91,56%", "83,48%", "84,64%", "100,00%", "0 / 0 / 100%", "54,81", "1,00×"],
            ["cascade_fast", "89,60%", "79,09%", "80,53%", "95,15%", "65,8 / 28,0 / 6,2%", "9,76", "5,61×"],
            ["cascade_balanced", "91,04%", "81,87%", "83,20%", "98,30%", "21,2 / 55,0 / 23,8%", "23,55", "2,33×"],
            ["cascade_high_accuracy", "91,63%", "83,05%", "84,39%", "99,71%", "9,5 / 30,7 / 59,8%", "44,39", "1,23×"],
        ],
        col_widths_cm=[3.6, 1.5, 1.5, 1.6, 1.8, 2.8, 1.7, 1.7],
        font_pt=8.4,
        alignments=["L", "C", "C", "C", "C", "C", "C", "C"],
        highlight_rows=[4],
        table_code="4-2",
    )
    eng.add_figure(
        str(FIG_DIR / "F4_06_Cascade_Pareto_BW.png"),
        "Hình 4-3. Đường biên Pareto giữa độ trễ suy luận và Joint Micro-F1 của CascadeRouter",
    )

    eng.add_h3("4.2.2. Phát hiện Bẫy 4–5 sao và cảnh báo khủng hoảng sớm 24h")
    eng.add_p(
        "Kiểm toán thực tế trên tập Test UIT-ViSFD cho thấy trong 1.397 đánh giá 4–5 sao (điểm trung bình bề nổi 4,72 sao) có tới 459 mẫu (32,86%) vẫn chứa phàn nàn tiêu cực rõ ràng. Mô hình HiddenComplaintScorer chấm điểm rủi ro ẩn (0–100) đạt Precision 80,48%, Recall 88,02%, F1-Score 84,08% và ROC-AUC 0,9376. Song song, CrisisAnomalyDetector giám sát đột biến tiêu cực 24h so với nền 7 ngày trượt theo kiểm định z-test hai tỷ lệ một phía (4.1)–(4.2), chỉ kích hoạt khi Δ ≥ +15%, n ≥ 4 và p < 0,05:"
    )
    eng.add_formula([
        {
            "omml": m_omath([
                m_r("z = ", upright=True),
                m_frac(
                    [m_sub(m_r("p"), m_r("24h", upright=True)), m_r(" − ", upright=True), m_sub(m_r("p"), m_r("7d", upright=True))],
                    [m_rad([
                        m_sub(m_r("p"), m_r("pool", upright=True)),
                        m_paren([m_r("1 − ", upright=True), m_sub(m_r("p"), m_r("pool", upright=True))]),
                        m_paren([m_frac([m_r("1", upright=True)], [m_sub(m_r("n"), m_r("24h", upright=True))]), m_r(" + ", upright=True), m_frac([m_r("1", upright=True)], [m_sub(m_r("n"), m_r("7d", upright=True))])]),
                    ])],
                ),
            ]),
            "num": "(4.1)",
        },
        {
            "omml": m_omath([
                m_r("Δ = (", upright=True),
                m_sub(m_r("p"), m_r("24h", upright=True)),
                m_r(" − ", upright=True),
                m_sub(m_r("p"), m_r("7d", upright=True)),
                m_r(") × 100% ≥ 15%   ∧   ", upright=True),
                m_sub(m_r("neg"), m_r("24h", upright=True)),
                m_r(" ≥ 4   ∧   p < 0,05", upright=True),
            ]),
            "num": "(4.2)",
        },
    ], label="Kiểm định z-test hai tỷ lệ một phía và ngưỡng kích hoạt cảnh báo khủng hoảng 24h")
    eng.add_table(
        "Kết quả Backtest 30 ngày của bộ phát hiện khủng hoảng sớm (89 cửa sổ, 6 sự cố thực)",
        ["Chỉ số kiểm định", "Giá trị thực đo", "Ghi chú đánh giá"],
        [
            ["Số sự cố phát hiện thành công", "6 / 6 (100%)", "Bắt trọn BATTERY, SER&ACC, CAMERA, PERFORMANCE, SCREEN."],
            ["Event Precision / Recall / F1", "100,0% / 100,0% / 100,0%", "0 sự cố báo động giả trên dữ liệu kiểm thử."],
            ["Tỷ lệ dương tính giả theo cửa sổ (FPR)", "3,77%", "2 / 53 cửa sổ bình thường do nhiễu biên cục bộ."],
            ["Thời gian phát hiện trung bình (MTTD)", "8,0 giờ", "Sớm nhất 4,0 giờ (nhanh hơn nhiều lần báo cáo tuần)."],
        ],
        col_widths_cm=[6.4, 3.6, 6.2],
        font_pt=9.2,
        alignments=["L", "C", "L"],
        table_code="4-3",
    )

    eng.add_h3("4.2.3. Hình ảnh giao diện thực tế nền tảng ViPulse (bản tối ưu in đen trắng)")
    eng.add_p(
        "Các Hình 4-4, 4-5 và 4-6 trình bày ảnh chụp màn hình thực tế của ứng dụng ViPulse chạy cục bộ trên 1.200 đánh giá thực (683 ticket tự phân tuyến 4 phòng ban và 2 cảnh báo khủng hoảng đang hoạt động), đã chuyển đổi thang xám tăng tương phản để in ấn sắc nét."
    )
    eng.add_figure(
        str(FIG_DIR / "F4_03_Demo_ViPulse_Dashboard_BW.png"),
        "Hình 4-4. Giao diện ViPulse — Tổng quan Sức khỏe 10 khía cạnh, KPI đối chứng và ma trận R&D",
        width_cm=15.4,
    )
    eng.add_figure(
        str(FIG_DIR / "F4_04_Demo_ViPulse_HiddenTrap_BW.png"),
        "Hình 4-5. Giao diện ViPulse — Phát hiện Bẫy 4–5 sao kèm bản đồ nhiệt XAI Attention",
        width_cm=15.4,
    )
    eng.add_figure(
        str(FIG_DIR / "F4_05_Demo_ViPulse_Live_ROI_BW.png"),
        "Hình 4-6. Giao diện ViPulse — Phân tích Live 3 tầng, tải tệp CSV hàng loạt và ước tính ROI",
        width_cm=15.4,
    )

    eng.add_h2("4.3. Hiệu quả chi phí vận hành nội bộ (ROI) và kiểm thử tự động")
    eng.add_p(
        "Nhờ vận hành 100% thuần NLP tại máy chủ nội bộ (0 đồng phí token API LLM, không đưa dữ liệu khách hàng ra máy chủ ngoài), chi phí triển khai giảm mạnh khi quy mô đánh giá tăng (Bảng 4-4). Giả định quy đổi chuẩn 1 USD = 25.400 VNĐ, khấu hao máy trạm RTX 3060/4060 trong 36 tháng (1,8 triệu đ/node/tháng)."
    )
    eng.add_table(
        "Đối chứng chi phí hàng tháng giữa ViPulse On-Premise với LLM API và QA thủ công",
        ["Sản lượng/tháng", "ViPulse (0đ API)", "GPT-4o API", "Gemini Pro API", "QA thủ công", "Giảm vs GPT-4o"],
        [
            ["50.000", "1.890.000 đ", "3.603.752 đ", "1.801.876 đ", "37.500.000 đ", "−47,6%"],
            ["100.000", "1.980.000 đ", "7.207.250 đ", "3.603.752 đ", "75.000.000 đ", "−72,5%"],
            ["300.000", "2.340.000 đ", "21.621.750 đ", "10.810.748 đ", "225.000.000 đ", "−89,2%"],
            ["500.000", "4.500.000 đ", "36.036.250 đ", "18.017.998 đ", "375.000.000 đ", "−87,5%"],
            ["1.000.000", "7.200.000 đ", "72.072.500 đ", "36.036.250 đ", "750.000.000 đ", "−90,0%"],
        ],
        col_widths_cm=[2.6, 2.8, 2.8, 2.8, 2.8, 2.4],
        font_pt=8.9,
        alignments=["C", "R", "R", "R", "R", "C"],
        highlight_rows=[1, 4],
        table_code="4-4",
    )
    eng.add_table(
        "Tổng hợp kết quả kiểm thử tự động và nghiệm thu toàn hệ thống",
        ["Hạng mục kiểm thử", "Phạm vi / Công cụ", "Kết quả thực tế", "Đánh giá"],
        [
            ["Kiểm thử lõi NLP (vietnamese-absa)", "pytest (preprocess, metrics, models, e2e)", "55/55 PASSED (0 lỗi)", "Đạt"],
            ["Kiểm thử REST API (vipulse)", "FastAPI TestClient trên SQLite cô lập", "26/26 PASSED (kể cả ca biên 400/404)", "Đạt"],
            ["Kiểm thử biên dịch Frontend", "TypeScript strict + Vite 6.4.6", "0 lỗi TS, 0 cảnh báo build", "Đạt"],
            ["Kiểm thử giao diện E2E trình duyệt", "Playwright Chrome (cổng 8000 & 8501)", "0 lỗi console, 0 lỗi mạng HTTP ≥ 400", "Đạt"],
        ],
        col_widths_cm=[4.8, 4.8, 4.8, 1.8],
        font_pt=9.0,
        alignments=["L", "L", "C", "C"],
        table_code="4-5",
    )
