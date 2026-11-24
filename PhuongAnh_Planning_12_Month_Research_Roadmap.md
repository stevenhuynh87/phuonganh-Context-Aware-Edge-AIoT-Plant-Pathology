# PhuongAnh — 12-Month Research & Algorithm Development Roadmap

**Đề tài:** *Context-Aware Edge AIoT Plant Pathology: Fusing Morphological Vision with Microclimatic Environmental Dynamics*
**Tên đầy đủ (EN):** *Context-Aware Edge AIoT Plant Disease Diagnosis and Severity Grading: Fusing Leaf Image Features with Microclimatic Environmental Dynamics*
**Sinh viên:** Nguyễn Ngọc Phương Anh · **Cố vấn:** TS. Huỳnh Võ Trung Dũng (IU-VNUHCMC)
**Ngày lập:** 01/10/2026 · **Phiên bản:** v2.0 — thay thế bản v1.x (đề tài DT-02 chọn nhầm)
**Khung thời gian:** Sprint 1 bắt đầu Thứ Hai 05/10/2026 → Sprint 26 kết thúc 01/10/2027.
**Ràng buộc cứng:** chỉ dùng dữ liệu công khai + simulation + GPU sẵn có của trường. Không mua/nâng cấp phần cứng, không lắp node cảm biến, không chụp ảnh tại nhà lưới, không deploy lên thiết bị biên, không field test.

> **Quy ước nhãn.** `[SOURCE]` = sự kiện có nguồn kiểm chứng (Phụ lục A). `[INFERENCE]` = suy luận của người lập kế hoạch. `[TBD]` = chưa có thông tin, kèm giả định và cách kiểm chứng. Mọi con số hiệu năng là **mục tiêu hoặc ước lượng**, không phải kết quả.

---

## 0. Phạm vi yêu cầu đã điều chỉnh theo đề tài

Khung yêu cầu gốc dùng thuật ngữ robot navigation (3DGS, semantic 3DGS, path planning, traversability, collision avoidance). Roadmap này thay bằng các thành phần tương ứng của bài toán **ảnh lá + chuỗi vi khí hậu → chẩn đoán, phân cấp và dự báo diễn tiến bệnh**. Bản yêu cầu đã điều chỉnh đầy đủ ở **Phụ lục C**.

| Hạng mục trong khung gốc | Hạng mục tương ứng của đề tài | Vị trí |
|---|---|---|
| 3D scene representation / 3DGS | Biểu diễn ảnh lá (tile đã căn chỉnh theo thời gian) và biểu diễn chuỗi vi khí hậu (nhiệt độ, ẩm độ, đặc trưng dịch tễ học) | Mục 7.2, 8 |
| Semantic 3DGS / semantic representation | Phân đoạn ngữ nghĩa triệu chứng: vết bệnh, pycnidia, ổ rỉ sắt; mặt nạ lesion theo thời gian | Mục 8, 9 |
| Semantic-aware spatial understanding | Điều kiện hóa đặc trưng không gian của lá bằng ngữ cảnh vi khí hậu (FiLM / cross-attention) | Mục 7.3 |
| Traversability / occupancy map | Bản đồ mức độ bệnh: % diện tích lá tổn thương, cấp độ Grade 1–4 | Mục 3.1 |
| Path planning / navigation | Dự báo diễn tiến mức độ bệnh 1–3 ngày và logic cảnh báo sớm | Mục 7.4 |
| Collision avoidance | Kiểm soát cảnh báo giả: lão hóa lá, cháy nắng, thiếu vi lượng bị nhầm với bệnh | Mục 3.1, 13 |
| Uncertainty-aware planning | Fusion có cổng tin cậy (reliability gate) và dự báo có hiệu chỉnh xác suất | Mục 7.3 |
| Dynamic scene handling | Vết bệnh lớn dần theo thời gian; thời tiết không dừng giữa hai mùa vụ; cảm biến lỗi/thiếu | Mục 9.3, E7, E14 |
| Simulated navigation environment | Sequence-replay simulator, sensor-fault simulator, mô phỏng dịch tễ học bán tổng hợp | Mục 9.3 |
| `T_semantic + T_3DGS + T_planning` | `T_preproc + T_vision + T_context + T_fusion + T_decision` | Mục 12 |
| Success rate, collision rate, SPL | Severity MAE, Grade macro-F1 (đặc biệt Grade 1), forecast MAE, lead time, false alert rate | Mục 13 |
| mIoU | mIoU phân đoạn triệu chứng (áp dụng trực tiếp) | Mục 13 |
| Reconstruction / rendering quality | Độ trung thực của mô phỏng diễn tiến so với đường tăng trưởng vết bệnh quan sát thật | Mục 13, E9 |

**Hai vấn đề từ tài liệu nguồn:**

1. **File nguồn được lập cho sinh viên khác.** `2026_09_23_DiemQuynh_Research_Topics_AIoT_CV_DL.pdf` ghi sinh viên mục tiêu là **Diễm Quỳnh**; đề tài của Phương Anh là **DT-03** (cố vấn đã xác nhận ngày 01/10/2026).
2. **Thiết kế gốc của DT-03 dựa trên phần cứng tự lắp và dữ liệu tự đo** (ESP32 + SHT31 + cảm biến ẩm độ lá + BH1750, camera IMX219, Raspberry Pi/Jetson, đo tại nhà lưới của trường) và ghép với PlantVillage. Ràng buộc "không hardware, simulation-only" loại bỏ phần tự đo. Đồng thời, **ghép PlantVillage với dữ liệu thời tiết không đo trên cùng cây là một bẫy phương pháp** (Mục 3.2, G1). Roadmap chuyển sang bộ dữ liệu công khai **ETH Zurich wheat leaf image sequences** (Scientific Data 2026): 1,032 chuỗi ảnh lá lúa mì chụp gần như hằng ngày, có mặt nạ triệu chứng, số liệu mức độ bệnh và **nhiệt độ, ẩm độ trong tán lá đo hằng giờ tại chỗ** `[SOURCE: A1]`. Đây là dữ liệu ảnh–vi khí hậu **ghép thật** hiếm hoi tìm được.

---

## 1. Executive Summary

**Kết luận: 🟡 FEASIBLE WITH CONDITIONS — sau khi đổi nguồn dữ liệu, đổi cây trồng mục tiêu và định nghĩa lại "phát hiện sớm".**

- **Dữ liệu (quyết định khả thi):** ETH wheat leaf sequences — 12,520 ảnh RGB độ phân giải ~0.03 mm/pixel, 1,032 chuỗi từ 15 giống lúa mì, ảnh cách nhau 30.6 ± 25.1 giờ, mỗi chuỗi dài 14.9 ± 3.2 ngày; bệnh đốm lá Septoria (STB), rỉ nâu, rỉ vàng (thường nhiễm hỗn hợp); có mặt nạ phân đoạn triệu chứng, mặt nạ từng vết bệnh theo thời gian, số liệu incidence/severity; nhiệt độ và ẩm độ trong tán lá theo giờ; 2 mùa vụ (2022–23, 2023–24), 1 địa điểm (Thụy Sĩ); CC BY 4.0; có code GitHub `[SOURCE: A1]`.
- **Khoảng trống có bằng chứng:**
  - Nhiều công trình fusion ảnh + môi trường 2025–2026 **ghép dữ liệu nhân tạo**: ảnh PlantVillage + thời tiết từ một bộ Kaggle khác, nhãn severity tạo bằng công thức trọng số thời tiết `[SOURCE: A5]`; hoặc nhãn môi trường "đánh dấu theo tri thức chuyên gia" `[SOURCE: A6]`. Kết quả 96–99% từ dữ liệu như vậy không kiểm chứng được giá trị thật của ngữ cảnh.
  - Chính nhóm tác giả bộ ETH chỉ phân tích **tương quan** giữa thời tiết và tốc độ lớn của vết bệnh (nhiệt độ có ý nghĩa thống kê; khoảng 1/3 biến thiên được giải thích bởi 20 đặc trưng tốt nhất) và **không xây dựng mô hình fusion hay dự báo** `[SOURCE: A2]`.
- **Đóng góp đề xuất:**
  - **C1 — Epidemiology-Informed Context Conditioning (EICC):** mã hóa vi khí hậu bằng đặc trưng có cơ sở sinh học (thời gian nhiệt hiệu dụng, số giờ ẩm cao, VPD) cộng với chuỗi thô, rồi điều kiện hóa đặc trưng ảnh lá qua FiLM/cross-attention — cho cả **ước lượng mức độ bệnh hiện tại** và **dự báo mức độ bệnh 1–3 ngày tới**.
  - **C2 — Reliability-gated fusion + kiểm định "context-shuffle":** cổng tin cậy cho phép mô hình lui về image-only khi ngữ cảnh thiếu/lỗi; và một giao thức bắt buộc chứng minh mô hình **thực sự dùng** thời tiết (đảo thời tiết giữa các chuỗi → hiệu năng phải giảm).
  - **C3 (journal) — Benchmark bán tổng hợp có kiểm soát:** mô hình nhiễm bệnh cơ học + thời tiết thật (ERA5/NASA POWER, gồm các vùng trồng ở Việt Nam) + ảnh có nhãn mức độ, với tham số điều chỉnh "mức thông tin của ngữ cảnh", để đo **khi nào** fusion có ích và **ghép nhân tạo thổi phồng kết quả bao nhiêu**.
- **Điều chỉnh bắt buộc so với DT-03 gốc:**
  - "Phát hiện **trước khi có triệu chứng**" **không đo được**: chuỗi ETH bắt đầu từ khi triệu chứng đầu tiên xuất hiện `[SOURCE: A1]`. Thay bằng: chẩn đoán ở **giai đoạn sớm (Grade 1)** + **dự báo** thời điểm vượt ngưỡng → lead time tính theo ngày.
  - Cây trồng thực nghiệm chính là **lúa mì**, không phải dưa lưới/cà chua. Tính liên quan với Việt Nam đưa vào phần journal qua benchmark bán tổng hợp dùng thời tiết Việt Nam.
  - Cảm biến ẩm độ lá và bức xạ không có trong dữ liệu → ước lượng ẩm độ lá từ RH (heuristic, cần dẫn chứng ở SLR) và lấy bức xạ từ reanalysis.
- **Tính toán:** ảnh độ phân giải rất cao → cắt tile; mô hình nhẹ (EfficientNet-B0/MobileViT, TCN). Nút thắt: dung lượng bộ dữ liệu `[TBD]` và cấu hình GPU của trường `[TBD]`.
- **Publication:** bài hội nghị sẵn sàng **02/04/2027** (đích chính ICONIP 2027; ECML PKDD 2027 Applied Data Science nếu kịp hạn); bài Q1 sẵn sàng **01/10/2027** — đích chính **Computers and Electronics in Agriculture** (Q1, SJR 2025 = 2.165) `[SOURCE: A11]`. Hai venue trong tài liệu gốc: IEEE ICCE 2027 **đã hết hạn** (15/08/2026) `[SOURCE: A16]`; IEEE ATC 2027 chưa có thông tin `[TBD]`.

**Ba điều kiện để giữ trạng thái 🟡:**

| # | Điều kiện | Kiểm chứng | Hạn |
|---|---|---|---|
| K1 | Tải được bộ ETH (ảnh, mặt nạ, CSV severity, dữ liệu thời tiết) và code `sympathique-wheat` chạy được | Tải từ repository ETH (doi 10.3929/ethz-b-000739194); chạy notebook đọc dữ liệu | Sprint 1 |
| K2 | Dữ liệu thời tiết phủ ≥ 90% khoảng thời gian của các chuỗi ảnh ở cả hai mùa vụ; mỗi lớp bệnh có ≥ 100 chuỗi | Script `weather_coverage()`, `count_sequences()` | Sprint 1–2 |
| K3 | GPU ≥ 8 GB VRAM; lưu trữ đủ cho bộ dữ liệu + tile (dung lượng `[TBD]`) | Hỏi quản trị lab; pilot | Sprint 1–2 |

**Bước tiếp theo (05–09/10/2026):** Phương Anh tải bộ ETH, đọc bài Scientific Data và chạy code đọc dữ liệu; cố vấn xác nhận GPU/lưu trữ.

---

## 2. Current Research Status

Nguồn đã đọc: `2026_09_23_DiemQuynh_Research_Topics_AIoT_CV_DL.pdf` (6 trang; danh mục 5 đề tài, DT-03 ở mục "Đề tài 3"). Folder không có code, dữ liệu, kết quả hay bản thảo nào khác.

| Hạng mục | Trạng thái | Bằng chứng trong file | Ghi chú |
|---|---|---|---|
| Research problem | **PARTIAL** | DT-03 §2: bệnh lá (phấn trắng, sương mai, cháy lá vi khuẩn trên dưa lưới/cà chua), cần phát hiện ở giai đoạn ủ bệnh | Chưa định nghĩa vận hành "giai đoạn sớm" và "Grade 1–4" |
| Research gap | **PARTIAL / NEEDS VERIFICATION** | DT-03 §2: nghiên cứu chủ yếu image-only trên PlantVillage; "tam giác bệnh hại"; đốm mờ dễ nhầm cháy nắng/thiếu vi lượng | Không có trích dẫn; chưa so với công trình fusion 2025–2026 → Mục 3.2 |
| Research questions | **PARTIAL** | Focal RQ: phát hiện Grade 1 sớm hơn bao nhiêu ngày so với image-only, F1 cải thiện bao nhiêu | "Sớm hơn" cần dữ liệu chuỗi thời gian của cùng một lá → Mục 4 |
| Research objectives | **NOT STARTED** | — | → Mục 4 |
| Existing methodology | **PARTIAL (ý tưởng)** | DT-03 §3: nhánh không gian MobileViT/EfficientNet-B0; nhánh thời gian TCN/BiGRU trên 72 giờ (nhiệt độ, ẩm độ, ẩm độ lá, bức xạ); cross-attention; phân cấp Grade 1–4 | Chưa có công thức, loss, protocol |
| Existing code/model | **NOT STARTED** | — | |
| Biểu diễn ảnh lá & phân đoạn triệu chứng | **NOT STARTED** | — | ETH có sẵn mặt nạ triệu chứng `[A1]` |
| Biểu diễn chuỗi vi khí hậu | **PARTIAL (danh sách biến)** | 4 biến, cửa sổ 72 giờ | ETH chỉ có T và RH → ẩm độ lá ước lượng, bức xạ từ reanalysis |
| Cross-attention fusion | **PARTIAL (ý tưởng)** | DT-03 §3.1 | Novelty chưa kiểm chứng → Mục 5 |
| Severity grading (Grade 1–4) | **PARTIAL** | DT-03 §3.2: theo diện tích tổn thương và nguy cơ lây lan | Ngưỡng % diện tích chưa có → Mục 3.1 |
| Early-detection lead time | **PARTIAL / NEEDS VERIFICATION** | DT-03 §4: "số ngày phát hiện trước khi bệnh lan rộng" | Đổi thành lead time trước khi vượt ngưỡng mức độ (Mục 3.1) |
| Actuation (van phun qua rơ-le IoT) | **OUT OF SCOPE** | DT-03 §3.2 | Thay bằng logic cảnh báo trong simulation |
| Edge hardware, ESP-NOW/LoRa, MQTT, đo năng lượng | **OUT OF SCOPE** | DT-03 §4 | Giữ đánh giá params/MACs/latency trong simulation |
| Existing datasets | **PARTIAL (thiết kế gốc không khả thi)** | PlantVillage, New Plant Diseases Dataset + vi khí hậu tự đo | Tự đo bị loại; ghép PlantVillage với thời tiết không cùng nguồn là leakage → ETH `[A1]` |
| Existing baselines | **NOT STARTED** | — | → Mục 10 |
| Existing experiments | **NOT STARTED** | — | → Mục 14 |
| Evaluation metrics | **PARTIAL** | Macro-F1 theo cấp (đặc biệt Grade 1), lead time, latency, năng lượng | Năng lượng thay bằng MACs/params (không đo phần cứng) |
| Current progress | **Giai đoạn chọn đề tài** | Danh mục đề tài lập 23/09/2026 | Chưa đọc tài liệu, chưa có dữ liệu, chưa có code |

---

## 3. Research Problem & Gap

### 3.1 Problem statement (đã tái định nghĩa)

Cho ảnh lá `I_t` tại ngày `t` (và các ảnh trước đó của cùng lá) cùng chuỗi vi khí hậu trong tán lá `W_{t−72h:t}` (và thời tiết dự kiến `W_{t:t+Δ}`), hãy:

- **T1 — Chẩn đoán & phân cấp hiện tại:** nhận diện tác nhân (STB / rỉ nâu / rỉ vàng; đa nhãn) và ước lượng mức độ bệnh `s_t` (% diện tích lá có triệu chứng) cùng cấp độ `g_t ∈ {G1..G4}`.
- **T2 — Dự báo diễn tiến:** dự báo `s_{t+Δ}`, Δ ∈ {1, 2, 3} ngày.
- **T3 — Cảnh báo sớm:** phát cảnh báo khi dự báo cho thấy lá sẽ vượt ngưỡng `θ` (mặc định ranh giới G1→G2) trong ≤ 3 ngày.

Định nghĩa vận hành (đề xuất, chốt ở Sprint 2 dựa trên phân bố dữ liệu):

- **Severity `s_t`:** % diện tích lá thuộc mặt nạ triệu chứng (theo annotation của ETH).
- **Grade:** G1 `0 < s ≤ 5%`, G2 `5–15%`, G3 `15–30%`, G4 `> 30%` — **ngưỡng tạm thời**, sẽ hiệu chỉnh theo phân vị dữ liệu và thang đánh giá bệnh hại chuẩn trong SLR `[TBD]`.
- **Lead time:** `LT = t* − t_a`, trong đó `t*` là ngày đầu tiên quan sát thấy `s ≥ θ`, `t_a` là ngày mô hình phát cảnh báo; cảnh báo cho lá không bao giờ vượt `θ` tính là cảnh báo giả.
- **Hard negatives:** vùng lão hóa (senescence) và hoại tử không do bệnh — ETH group đã có công trình tách bệnh với lão hóa `[SOURCE: A21]`.

### 3.2 Literature map (đã kiểm chứng)

| Nhóm | Công trình | Làm gì | Hạn chế so với đề tài |
|---|---|---|---|
| Dataset ảnh–thời tiết ghép thật | Anderegg & McDonald, Scientific Data 2026 `[A1]` | 1,032 chuỗi ảnh lá lúa mì đã căn chỉnh, mặt nạ triệu chứng, T/RH tán lá theo giờ | Chỉ cung cấp dữ liệu & pipeline, không mô hình fusion |
| Phân tích thời tiết–vết bệnh | Anderegg et al., bioRxiv 2025 `[A2]` | Tốc độ lớn của vết STB chuẩn hóa theo thời gian nhiệt; RH/T nằm trong nhóm đặc trưng quan trọng; ~1/3 biến thiên được giải thích | Phân tích tương quan, **không dự báo, không fusion** |
| Theo dõi triệu chứng | Anderegg et al., SYMPATHIQUE, Plant Methods 2024 `[A3]` | Theo dõi triệu chứng theo thời gian trên ảnh | Không dùng thời tiết làm đầu vào mô hình (cần đọc full text) |
| Phát hiện bệnh lúa mì ngoài đồng | Zenkl et al., COMPAG 2025 `[A4]` + dataset Zenodo 5.1 GB | Detection/quantification bệnh lá lúa mì bằng DL | Image-only |
| Fusion ảnh + thời tiết (ghép nhân tạo) | Nasir et al., Sci Rep 2025 `[A5]` | PlantVillage + thời tiết Kaggle; severity từ công thức trọng số thời tiết; late fusion; 96.4% / 99.2% | **Severity là hàm của thời tiết do chính tác giả đặt → leakage** |
| Fusion ảnh + text + môi trường | Vanmathi et al., AgriFusionNet, Front. Fungal Biol. 2026 `[A6]` | PlantVillage + text + 4 biến môi trường gán theo tri thức; concat; 98.94% | Môi trường **không đo trên cùng cây** |
| Tổng quan | Plants 2026 systematic review `[A7]` | 8 khoảng trống: thiếu dữ liệu ghép, dự báo trong điều kiện khí hậu không dừng, khả năng giải thích, edge… | Xác nhận gap về dữ liệu ghép |
| Tách bệnh và lão hóa | Anderegg et al., Plant Phenomics 2024 `[A21]` | Ảnh độ phân giải cao + DL + mô hình động học | Image + dynamic modelling, không thời tiết |

### 3.3 Research gap

- **G1 — Leakage trong fusion ảnh–môi trường.** Các mô hình fusion gần đây báo cáo độ chính xác rất cao nhưng dùng ngữ cảnh môi trường không đo trên cùng cây, có khi nhãn được sinh từ chính ngữ cảnh `[A5, A6]`. Chưa có đánh giá fusion trên dữ liệu ghép thật với protocol chống leakage `[INFERENCE — SLR xác nhận ở Gate M1]`.
- **G2 — Dự báo diễn tiến từ ảnh + vi khí hậu.** Dữ liệu ETH có chuỗi ảnh và thời tiết nhưng mới được phân tích tương quan `[A2]`; chưa thấy mô hình học sâu dự báo mức độ bệnh ngắn hạn kết hợp hai nguồn `[INFERENCE]`.
- **G3 — Thiên kiến quy nạp dịch tễ học.** Thời tiết tác động lên bệnh qua các đại lượng như thời gian nhiệt và số giờ ẩm cao, không qua giá trị thô; chưa rõ việc đưa các đại lượng này vào encoder có giúp tổng quát hóa giữa hai mùa vụ có thời tiết khác nhau không `[INFERENCE — giả thuyết H3]`.
- **G4 — Độ tin cậy của ngữ cảnh.** Trên thiết bị biên, cảm biến môi trường có thể thiếu hoặc trôi; mô hình fusion không được kém hơn image-only khi ngữ cảnh hỏng — đúng tinh thần "sensor disagreement" trong nguyên tắc thiết kế đề tài của tài liệu nguồn.

---

## 4. Research Questions & Objectives

**Objective tổng:** xây dựng và kiểm chứng (trên dữ liệu công khai ghép thật + simulation) mô hình fusion ảnh lá – vi khí hậu giúp phân cấp mức độ bệnh ở giai đoạn sớm và dự báo diễn tiến tốt hơn có ý nghĩa thống kê so với image-only và weather-only, có bằng chứng mô hình thực sự dùng ngữ cảnh, bền khi cảm biến lỗi, trong ngân sách tính toán tương thích thiết bị biên.

| RQ | Hypothesis | Algorithm / Model | Experiment | Metric | Expected evidence | Paper contribution |
|---|---|---|---|---|---|---|
| **RQ1** — Ngữ cảnh vi khí hậu ghép thật có cải thiện chẩn đoán và phân cấp ở giai đoạn sớm so với image-only? | H1: fusion tăng macro-F1 của Grade 1–2 và giảm severity MAE, cross-season | Image encoder + context encoder + fusion (B3/B4/EICC) | E3, E4, E5 | Severity MAE, Grade macro-F1, F1 riêng G1, pathogen F1 | ΔF1(G1) > 0, p<0.05 (5 seed × fold) **và** giảm khi đảo thời tiết | Conference C1 |
| **RQ2** — Ngữ cảnh có cải thiện dự báo mức độ bệnh 1–3 ngày và lead time? | H2: fusion vượt cả ngoại suy image-only và mô hình thời tiết-only, lợi ích tăng theo Δ | Forecast heads của EICC | E6, E7 | Forecast MAE@Δ, lead time (ngày), false alert/chuỗi | Lead time dương hơn image-only; MAE@3 giảm | **Conference C1 (core)** |
| **RQ3** — Mã hóa dịch tễ học + cổng tin cậy có tốt hơn chuỗi thô + concat/cross-attention, và bền khi cảm biến lỗi? | H3: EICC tổng quát hóa giữa hai mùa tốt hơn; gate giữ hiệu năng ≥ image-only khi ngữ cảnh hỏng | EICC + `ReliabilityGate` + context corruption training | E8, E9 | Cross-season MAE, AURC theo mức lỗi, context-shuffle Δ | Gated ≥ image-only ở mọi mức lỗi | Conference C2 |
| **RQ4** — Fusion có ích khi nào, và ghép nhân tạo thổi phồng bao nhiêu? | H4: lợi ích fusion tăng đơn điệu theo mức thông tin của ngữ cảnh κ; ghép nhân tạo cho lợi ích ảo lớn hơn nhiều so với ghép thật | Benchmark bán tổng hợp: mô hình nhiễm bệnh + thời tiết thật + ảnh có nhãn | E10, E11, E12 | ΔMAE/ΔF1 theo κ; chênh lệch "artificial vs real pairing" | Đường cong κ có ngưỡng; chênh lệch có ý nghĩa | Journal C3 |
| **RQ5** — Đạt ngân sách biên mà không mất độ chính xác đáng kể? | H5: pruning/INT8 (mô phỏng) giữ |ΔMAE| nhỏ | Compression | E13 | Params, MACs, latency P50/P99, MAE sau nén | Pareto front | Conference (phụ) + Journal |

Ngưỡng tuyệt đối không đặt trước; mục tiêu tương đối chốt sau Sprint 5 khi có baseline.

---

## 5. Novelty Analysis

### 5.1 Cái KHÔNG còn là novelty

| Ý tưởng trong DT-03 | Vì sao không đủ | Nguồn |
|---|---|---|
| Concat đặc trưng ảnh + vector môi trường | Đã có nhiều (EfficientNet + MLP/RNN, concat) | `[A5, A6]` |
| EfficientNet-B0 / MobileViT cho bệnh lá | Kỹ thuật chuẩn | — |
| Phân cấp severity bằng CNN | Đã có tổng quan và nhiều dataset severity | `[A22]` |
| Ghép PlantVillage với thời tiết để "có ngữ cảnh" | Không hợp lệ về phương pháp (leakage) | `[A5, A6]` |
| Điều khiển van phun qua IoT | Ngoài phạm vi simulation; không phải đóng góp thuật toán | — |

### 5.2 Core novelty đề xuất

| Mã | Loại novelty | Mô tả | Kiểm chứng tính mới |
|---|---|---|---|
| **C1** | New representation + learning architecture | **EICC:** context encoder gồm (a) TCN trên chuỗi thô hằng giờ, (b) đặc trưng dịch tễ học khả vi (thời gian nhiệt theo hàm beta với nhiệt độ ngưỡng học được, số giờ RH cao, VPD tích lũy); điều kiện hóa patch token của ảnh bằng FiLM + cross-attention; dùng chung cho chẩn đoán và dự báo Δ = 1–3 ngày | SLR Gate M1 |
| **C2** | Uncertainty/reliability-aware fusion + giao thức đánh giá | Fusion dạng residual `h = h_v + g·Δh_c` với cổng `g` học từ độ bất định của ảnh và chất lượng ngữ cảnh; huấn luyện với ngữ cảnh bị hỏng; **context-shuffle test** bắt buộc | So với MetaBlock, FiLM, cross-attention thường |
| **C3** | Benchmark + phân tích khoa học | Benchmark bán tổng hợp có tham số κ (mức thông tin của ngữ cảnh) dựa trên mô hình nhiễm bệnh cơ học và thời tiết thật (gồm vùng Việt Nam); đo lợi ích thật vs ảo của fusion | SLR + so với cách ghép của `[A5, A6]` |
| C4 (phụ) | Computational efficiency | Tile-level inference, nén mô hình, Pareto MAE–MACs | Bằng chứng hỗ trợ, không là novelty chính |

### 5.3 Vì sao C1/C2 là đóng góp thuật toán

- Ngữ cảnh thời tiết là **prior**, không phải bằng chứng chẩn đoán. Fusion concat có thể học "thời tiết ẩm → có bệnh" và đúng trên dữ liệu ghép nhân tạo nhưng sai trên lá thật. C2 đưa ràng buộc cấu trúc (residual + gate, `g = 0` trả về đúng mô hình image-only) và kiểm định đảo ngữ cảnh để tách lợi ích thật khỏi lợi ích ảo.
- C1 thay việc để mạng tự học quan hệ nhiệt độ–tốc độ phát triển từ ~1,000 chuỗi (ít dữ liệu) bằng thiên kiến quy nạp từ dịch tễ học, với tham số (nhiệt độ ngưỡng, ngưỡng ẩm) vẫn được học. Giả thuyết kiểm chứng được qua tổng quát hóa giữa hai mùa vụ (E8).

### 5.4 Giao thức kiểm tra novelty (Sprint 1–2)

- **Cơ sở dữ liệu:** Scopus, Web of Science/IEEE Xplore, ScienceDirect (COMPAG, Smart Agri Tech, Plant Phenomics), arXiv/bioRxiv, Semantic Scholar; 2018–2026.
- **Chuỗi truy vấn:** ("plant disease" OR "leaf disease" OR "foliar disease") AND ("weather" OR "microclimate" OR "environmental") AND ("image" OR "vision") AND ("fusion" OR "multimodal"); ("disease progression" OR "lesion growth" OR "severity forecast") AND ("deep learning") AND ("time series" OR "sequence"); ("thermal time" OR "degree days" OR "epidemiological model") AND ("neural network" OR "physics-informed"); tất cả bài trích dẫn `[A1]`.
- **Tiêu chí trùng lặp với C1:** đồng thời (a) ảnh lá + vi khí hậu **đo trên cùng cây/lô**, (b) dự báo mức độ bệnh theo thời gian, (c) đặc trưng dịch tễ học học được trong mạng.
- **Đầu ra:** `literature_matrix.xlsx` (≥ 30 bài) + `novelty_statement.md`.

### 5.5 Nếu novelty yếu (Plan B theo thứ tự)

1. Nâng **C3** thành đóng góp chính cho conference (benchmark + phân tích leakage), C1 thành phương pháp minh họa.
2. Đổi RQ sang **forecasting-first**: dự báo tăng trưởng từng vết bệnh (lesion-level, dùng mặt nạ instance theo thời gian của ETH) với thời tiết — mức hạt mịn hơn, ít người làm hơn `[INFERENCE]`.
3. Contribution dạng **benchmark có phân tích sâu** trên ETH (protocol chống leakage + đánh giá có hệ thống các họ fusion) — đủ cho conference B, không đủ cho Q1.

---

## 6. Feasibility Assessment

| Dimension | Đánh giá | Evidence | Risk | Mitigation |
|---|---|---|---|---|
| Research Gap | 🟢 | Leakage trong `[A5, A6]` có bằng chứng trực tiếp; ETH chưa có mô hình fusion/dự báo `[A1, A2]` | Có thể có bài 2026 dùng ETH chưa tìm thấy | SLR + theo dõi bài trích dẫn `[A1]` |
| Novelty | 🟡 | C1–C3 chưa thấy trùng | FiLM/cross-attention là kỹ thuật biết trước | Novelty nằm ở formulation dịch tễ học + gate + protocol; Plan B 5.5 |
| Algorithmic Feasibility | 🟢 | Các khối chuẩn; mặt nạ sẵn có → severity không cần gán nhãn tay | Gate suy biến (luôn 0 hoặc luôn 1) | Mục tiêu gate có giám sát khi hỏng ngữ cảnh; ablation |
| Model Feasibility | 🟢 | Ảnh 0.03 mm/px cắt tile; backbone nhẹ | Ít chuỗi (1,032) cho dự báo | Pretrain image encoder trên mặt nạ ETH + dataset Zenkl `[A4]`; đặc trưng dịch tễ học giảm số tham số |
| Dataset | 🟡 | Dữ liệu ghép thật, có severity & thời tiết `[A1]` | 1 địa điểm, 2 mùa; không có ẩm độ lá/bức xạ; bắt đầu từ triệu chứng đầu tiên; lúa mì ≠ cây trồng Việt Nam | Cross-season split; ước lượng biến thiếu; C3 bán tổng hợp với thời tiết Việt Nam; nêu limitation |
| Simulation | 🟢 | Replay chuỗi thật; mô phỏng lỗi cảm biến đơn giản; mô hình nhiễm bệnh cơ học có trong tài liệu kinh điển | Mô phỏng C3 có thể quá đơn giản | Hiệu chỉnh tham số bằng đường tăng trưởng quan sát của ETH (E9) |
| Computational | 🟡 | Mô hình nhẹ; tile hóa được | Dung lượng dữ liệu `[TBD]`; GPU `[TBD]` | Pilot S2–S4; lưu tile ở độ phân giải giảm |
| Baseline | 🟢 | Code ETH công khai; FiLM/MetaBlock/concat dễ cài | Pipeline ETH phức tạp | Chỉ dùng mặt nạ và CSV đã xuất; tự cài baseline fusion |
| Real-time | 🟢 | Quyết định theo ngày; ngân sách latency rộng | CPU-proxy ≠ thiết bị thật | Báo cáo params/MACs độc lập phần cứng |
| Experimental | 🟢 | Đủ chiều: chẩn đoán, dự báo, cross-season, lỗi cảm biến, κ | Hiệu ứng thời tiết có thể nhỏ (~1/3 biến thiên `[A2]`) | Báo cáo trung thực effect size; nhấn dự báo Δ dài hơn nơi thời tiết quan trọng hơn |
| Conference ≤6M | 🟡 | RQ1–RQ3 chỉ cần ETH | Tải dữ liệu, Tết 2027 rơi vào S9–S10 | Buffer S13; scope conference = RQ1–RQ3 |
| Journal ≤12M | 🟡 | C3 + robustness + efficiency + cross-season tạo đủ độ sâu | Mô phỏng C3 bị phản biện là quá lý tưởng | Hiệu chỉnh bằng dữ liệu thật; trình bày như nghiên cứu có kiểm soát, không thay dữ liệu thật |

---

## 7. Proposed Algorithm — EICC-Fusion

### 7.1 Pipeline tổng thể

```
ETH leaf image sequences (ảnh đã căn chỉnh, mặt nạ, CSV severity)      Weather: T, RH tán lá (giờ)
            │                                                         + bức xạ/mưa từ reanalysis
            ▼                                                                       │
  Tile hóa lá + chuẩn hóa màu                                         Làm sạch, nội suy, đặc trưng dịch tễ học
            │                                                         (thời gian nhiệt, giờ RH cao, VPD)
            ▼                                                                       ▼
  Image encoder f_v → patch tokens V_t                                Context encoder f_c → c_t (+ chất lượng q_t)
            │                                                                       │
            └──────────────► EICC: FiLM + cross-attention (c_t điều kiện hóa V_t) ◄─┘
                                          │
                              Reliability gate g_t  (h = h_v + g·Δh_c)
                                          │
        Heads: pathogen (đa nhãn) · severity s_t · grade (ordinal) · forecast s_{t+1..t+3}
                                          │
                     Early-warning logic (ngưỡng θ, độ tin cậy, hysteresis)
                                          │
              Sequence-replay simulator: cảnh báo theo ngày, lead time, latency
```

### 7.2 Ký hiệu

- `I_t`: ảnh lá ngày `t`, cắt thành `N` tile 384×384 (độ phân giải giảm từ ảnh gốc — tỷ lệ chốt ở pilot).
- `W_{a:b} ∈ R^{L×m}`: chuỗi hằng giờ, `m` biến (T, RH, VPD, bức xạ, mưa); `L = 72` cho quá khứ, `L = 24Δ` cho thời tiết dự kiến.
- `s_t ∈ [0, 1]`: tỷ lệ diện tích triệu chứng; `g_t ∈ {1..4}`; `y_t ∈ {0,1}^3`: tác nhân.
- Thiết lập dự báo: **observed-future** (dùng thời tiết thật của Δ ngày tới — cận trên, tương đương dự báo thời tiết hoàn hảo) và **past-only** (chỉ 72 giờ quá khứ — thực tế hơn). Báo cáo cả hai.

### 7.3 Mô hình và hàm mục tiêu

**Đặc trưng dịch tễ học khả vi (C1):**
- Thời gian nhiệt hiệu dụng theo hàm beta:
  `r(T) = [((T_max − T)/(T_max − T_opt)) · ((T − T_min)/(T_opt − T_min))^{(T_opt − T_min)/(T_max − T_opt)}]` với `T_min < T < T_max`, bằng 0 ngoài khoảng; `TT = Σ_h r(T_h)/24`. `(T_min, T_opt, T_max)` khởi tạo từ tài liệu (Anderegg et al. dùng nhiệt độ ngưỡng từ nghiên cứu tăng trưởng sợi nấm `[A2]`) và được học có ràng buộc.
- Số giờ ẩm cao: `H_RH = Σ_h σ((RH_h − ρ)/τ)` — xấp xỉ khả vi của "số giờ RH ≥ ρ"; `ρ` khởi tạo 90% (heuristic thường dùng cho ẩm độ lá, **cần dẫn chứng ở SLR**).
- VPD tích lũy từ T và RH (công thức Tetens).
- `e_t = [TT, H_RH, ΣVPD, thống kê cửa sổ]`; `c_t = MLP([TCN(W), e_t])`.

**Fusion EICC:**
- FiLM: `V'_t = (1 + γ(c_t)) ⊙ V_t + β(c_t)`.
- Cross-attention (thiết kế gốc của DT-03): `a_t = softmax(q(c_t) K(V'_t)^T / √d) · Val(V'_t)`.
- Residual + gate (C2): `h_v = pool(V_t)`, `Δh_c = W_c [a_t ; c_t]`, `h_t = h_v + g_t · Δh_c`, `g_t = σ(MLP([H(p_v), q_t, ‖c_t‖]))`, trong đó `H(p_v)` là entropy của head image-only, `q_t` là chỉ số chất lượng ngữ cảnh (tỷ lệ thiếu, độ trôi).

**Hàm mất mát:**

```
L = L_sev + λ_ord·L_ord + λ_path·L_path + λ_fc·L_fc + λ_g·L_gate
L_sev  = Huber( logit(ŝ_t), logit(s_t) )
L_ord  = CORAL ordinal loss trên grade
L_path = BCE đa nhãn tác nhân
L_fc   = Σ_{Δ∈{1,2,3}} Huber( logit(ŝ_{t+Δ}), logit(s_{t+Δ}) )   (chỉ khi có ảnh tại t+Δ ± 12h)
L_gate = BCE( g_t, 0 ) trên mẫu có ngữ cảnh bị hỏng có chủ đích  +  β·mean(g_t)
```

**Context corruption training:** với xác suất `p_c`, thay `W` bằng (a) chuỗi của một lá khác cùng giai đoạn mùa vụ, (b) chuỗi có đoạn mất dữ liệu, (c) chuỗi có trôi offset ±2 °C / ±10% RH. Mẫu (a) dùng cho `L_gate`.

### 7.4 Early-warning logic (tương ứng "planning")

```
for mỗi lá, mỗi ngày t:
    p = P(ŝ_{t+Δ} ≥ θ) với Δ ≤ 3       (từ head dự báo + độ bất định)
    if p ≥ π_on trong n_on ngày liên tiếp: cảnh báo (t_a = t)
    if lá đã vượt θ: dừng theo dõi lá đó
```
`π_on, n_on` chọn trên validation để tối đa lead time với ràng buộc cảnh báo giả ≤ mức cho phép.

### 7.5 Pseudocode huấn luyện

```
Stage 0: build_index → align weather to images → split (cross-season, theo lá/lô/giống)
Stage 1: pretrain f_v: segmentation triệu chứng trên mặt nạ ETH (+ Zenkl dataset) → severity từ mặt nạ
Stage 2: baselines: image-only, weather-only, ngoại suy chuỗi, concat
Stage 3: EICC joint training (f_v fine-tune lr thấp), context corruption, gate warm-up (g cố định 1 trong 3 epoch)
Stage 4: chọn ngưỡng cảnh báo trên validation; context-shuffle test
Stage 5: nén mô hình; đo lại
```

### 7.6 Độ phức tạp

- Image encoder: O(N · cost(backbone)) — EfficientNet-B0 ~0.39 GFLOPs ở 224² (số liệu kiến trúc chuẩn) → tile 384² cao hơn; đo thật ở pilot.
- Context encoder: O(L · m · d) với L ≤ 144 → không đáng kể.
- Cross-attention: O(N_tok · d) cho một query ngữ cảnh.
- Mục tiêu thiết kế: ≤ 6M tham số, ≤ 2 GFLOPs/tile `[INFERENCE]`.

---

## 8. Proposed Model Architecture

| Module | Input | Output | Kiến trúc (v1) | Loss | Huấn luyện | Inference | Complexity (mục tiêu) |
|---|---|---|---|---|---|---|---|
| `SymptomSegmenter` (tiền huấn luyện) | Tile RGB | Mặt nạ: nền/lá khỏe/triệu chứng/pycnidia/pustule | SegFormer-B0 hoặc U-Net-EfficientNet-B0 | CE + Dice | Mặt nạ ETH + Zenkl `[A1, A4]` | Tạo `s_t` từ mặt nạ (baseline B1b) | ~3.8M (SegFormer-B0, theo bài gốc) |
| `ImageEncoder` f_v | Tile RGB | Patch tokens `V_t ∈ R^{n×d}` | Encoder của segmenter, hoặc MobileViT-S / EfficientNet-B0 | — | Fine-tune lr thấp | Có | 3–6M |
| `ContextEncoder` f_c | `W ∈ R^{L×m}` + `e_t` | `c_t ∈ R^d`, `q_t` | TCN 3 lớp (dilation 1-2-4) ‖ `EpiFeatures` khả vi → MLP | — | Joint | Có | < 0.2M |
| `EpiFeatures` | T, RH hằng giờ | TT, H_RH, ΣVPD | Hàm beta + sigmoid mềm, tham số học có ràng buộc | — | Joint | Có | < 10 tham số |
| `EICCFusion` | `V_t, c_t` | `Δh_c` | FiLM + 1 lớp cross-attention 4 head | — | Joint | Có | ~0.3M |
| `ReliabilityGate` | `H(p_v), q_t, ‖c_t‖` | `g_t ∈ (0,1)` | MLP 2 lớp | `L_gate` | Joint | Có | < 5k |
| `Heads` | `h_t` | pathogen, `ŝ_t`, grade, `ŝ_{t+1..3}` | MLP riêng từng head | `L_*` | Joint | Có | ~0.1M |
| `WarningLogic` | chuỗi dự báo | cảnh báo | Mục 7.4 | — | Grid search trên val | Có | O(1) |
| `InfectionSimulator` (journal) | Thời tiết thật, tham số bệnh | Đường diễn tiến severity | Mô hình nhiễm bệnh cơ học dạng "nhiệt độ × thời gian ẩm" + tăng trưởng logistic | Hiệu chỉnh với ETH | S15–S16 | Offline | CPU |
| `PairingBenchmark` (journal) | Ảnh có nhãn severity + chuỗi mô phỏng | Bộ dữ liệu có tham số κ | Ghép ảnh theo mức severity mô phỏng với nhiễu điều khiển bởi κ | — | S16–S17 | Offline | CPU |

**Ablation bắt buộc:** bỏ `EpiFeatures` (chỉ TCN thô); bỏ TCN (chỉ `EpiFeatures`); FiLM vs cross-attention vs cả hai; bỏ gate (`g ≡ 1`); bỏ context corruption; past-only vs observed-future; image encoder từ segmenter vs ImageNet.

---

## 9. Dataset & Simulation Strategy

### 9.1 Nguồn dữ liệu

| Dataset | Nội dung | Vai trò | Trạng thái kiểm chứng |
|---|---|---|---|
| **ETH wheat leaf image sequences** `[A1]` | 12,520 ảnh, 1,032 chuỗi, 15 giống, 2 mùa vụ, 1 địa điểm; mặt nạ triệu chứng & instance lesion; CSV incidence/severity, kiểu gen, phenology; T & RH tán lá theo giờ; CC BY 4.0; code GitHub | **Dev / Val / Test chính** | Nội dung: `[SOURCE]`. Dung lượng, độ phủ thời tiết, số chuỗi mỗi tác nhân: `[TBD — S1]` |
| **Wheat Foliar Diseases in Context** (Zenkl et al.) `[A4]` | Ảnh bệnh lá lúa mì có keypoint & segmentation; 5.1 GB; CC BY 4.0 | Pretrain `SymptomSegmenter` | Có ngày/địa điểm hay không: `[TBD]` |
| **Reanalysis thời tiết** (ERA5-Land / NASA POWER) | Bức xạ, mưa, gió theo giờ tại tọa độ trạm ETH (47.449°N, 8.682°E `[A1]`) và các vùng trồng ở Việt Nam | Bổ sung biến thiếu; thời tiết thật cho C3 | Điều kiện truy cập và độ phân giải: `[TBD — S2, S14]` |
| **PlantVillage, PlantDoc, New Plant Diseases Dataset** `[A8–A10]` | Ảnh bệnh lá (lab / ngoài đồng), không có thời tiết | Chỉ dùng để **minh họa leakage** khi ghép nhân tạo (E12) và pretrain phụ | Không dùng làm bằng chứng fusion |
| **Dataset severity có cấp độ** (ví dụ cotton leaf severity, Mendeley) `[A23]` | Ảnh có nhãn mức độ | Nguồn ảnh cho benchmark C3 | Licence: `[TBD — S14]` |

### 9.2 Split

- **Development:** mùa vụ 2022–23 (theo `[A1]`), chia theo lá và lô; không lá nào xuất hiện ở hai split.
- **Validation:** 15% lô của mùa 2022–23 — chọn hyperparameter, ngưỡng cảnh báo.
- **Test chính (cross-season):** toàn bộ mùa 2023–24 → kiểm tra tổng quát hóa khi thời tiết khác.
- **Test phụ:** đảo vai trò hai mùa (train 2023–24, test 2022–23) để kiểm tra tính đối xứng; cross-genotype (giữ lại 3 giống).
- **Quy tắc chống leakage:** không chọn mô hình trên test; không trộn ảnh cùng lá giữa các split; chuẩn hóa thời tiết chỉ bằng thống kê của train.

### 9.3 Simulation

1. **Sequence-replay simulator (conference):** phát lại từng chuỗi lá theo ngày như một trạm AIoT ảo — ảnh + thời tiết đến theo thời gian, mô hình chạy và phát cảnh báo; ghi lead time, cảnh báo giả, latency.
2. **Sensor-fault simulator (conference, RQ3):** mất dữ liệu (k giờ liên tục), trôi offset/gain, nhiễu, đông cứng giá trị, đảo chuỗi giữa các lá.
3. **Semi-synthetic benchmark (journal, RQ4):** thời tiết thật (ETH + reanalysis cho vùng Việt Nam) → `InfectionSimulator` sinh đường diễn tiến → ghép ảnh có nhãn severity tương ứng với mức nhiễu do κ điều khiển. κ = 0: ngữ cảnh vô thông tin; κ = 1: ngữ cảnh quyết định hoàn toàn (tương đương kiểu ghép của `[A5]`).

---

## 10. Baseline Strategy

| # | Vai trò | Method | Nguồn | Dataset | Code | Độ khó | Metrics | Hạn chế dự kiến | Vai trò so sánh |
|---|---|---|---|---|---|---|---|---|---|
| B1a | Image-only (phân loại/hồi quy) | EfficientNet-B0, MobileViT-S hồi quy severity + grade | Kiến trúc chuẩn [F] | ETH | timm | Thấp | MAE, macro-F1 | Không dùng ngữ cảnh | Mốc chính cho RQ1 |
| B1b | Image-only (phân đoạn) | SegFormer-B0 / U-Net → severity từ mặt nạ | [F]; pipeline ETH `[A1]` | ETH | Có | TB | mIoU, MAE | Như trên | Mốc mạnh nhất về ước lượng hiện tại |
| B2 | Weather-only | Mô hình tăng trưởng theo thời gian nhiệt (kiểu `[A2]`); GBM trên đặc trưng thời tiết + severity hiện tại | `[A2]` | ETH | Tự cài | Thấp | Forecast MAE | Không nhìn lá | Mốc cho RQ2 |
| B3 | Temporal image-only | Persistence; ngoại suy logistic theo chuỗi severity; GRU trên chuỗi đặc trưng ảnh | Tự cài | ETH | Tự cài | Thấp | Forecast MAE, lead time | Không biết thời tiết sắp tới | Đối thủ trực tiếp cho RQ2 |
| B4 | Fusion đơn giản | Early concat; late fusion (kiểu `[A5]`); concat 3 nhánh (kiểu `[A6]`) | `[A5, A6]` | ETH | Tự cài | Thấp | Như trên + context-shuffle Δ | Không có cơ chế tin cậy | Đại diện công trình gần đây |
| B5 | Image–metadata fusion SOTA | FiLM; MetaBlock; cross-attention (thiết kế gốc DT-03) | [F] | ETH | Triển khai công khai / tự cài | TB | Như trên | Không có thiên kiến dịch tễ học | **Đối thủ trực tiếp của C1/C2** |
| B6 | Prior xác suất | Product-of-experts: `p(y|I) · p(y|W)` (kiểu geo-prior) | [F] | ETH | Tự cài | Thấp | Như trên | Giả định độc lập | Kiểm tra fusion có hơn "nhân xác suất" không |

**Backup:** nếu pipeline ETH không chạy được trong 2 tuần → dùng trực tiếp mặt nạ/CSV đã xuất; nếu MetaBlock không tái lập được → giữ FiLM + cross-attention (tự cài).

---

## 11. Computational Plan

GPU của trường: **`[TBD]`**. Giả định lập kế hoạch: 1 GPU ≥ 8 GB VRAM, ~40 giờ/tuần. Không đề xuất mua phần cứng.

### 11.1 Pilot benchmark (Sprint 2–4)

```
50 chuỗi, 1 mùa vụ
      ↓
Tile 384×384 ở 1/4 độ phân giải gốc
      ↓
Train SegFormer-B0 10 epoch; train EICC 20 epoch
      ↓
Đo: VRAM đỉnh, thời gian/epoch, I/O, latency/tile (GPU, CPU 1 luồng)
      ↓
Ngoại suy lên 1,032 chuỗi → chốt độ phân giải tile và budget Mục 11.2
```

### 11.2 Ước lượng (thay bằng số đo pilot)

| Hạng mục | Ước lượng `[INFERENCE]` | Cơ sở |
|---|---|---|
| VRAM segmenter (batch 16, 384²) | 6–8 GB | Mô hình B0 cỡ nhỏ |
| VRAM EICC (batch 32 cửa sổ, nhiều tile/lá) | 4–8 GB | Encoder đóng băng một phần |
| Thời gian / run | 1–3 GPU-giờ | Phụ thuộc số tile |
| Số run conference | ~250 (≈ 25 cấu hình × 5 seed × 2 hướng split) | Mục 14 |
| Số run journal thêm | ~300 + mô phỏng CPU | Mục 14 |
| Tổng GPU-giờ | Conference 250–750; Journal thêm 300–900 | Cần pilot |
| Lưu trữ | Ảnh gốc `[TBD]`; tile giảm độ phân giải: mục tiêu < 100 GB | |

Nếu tổng vượt 60% quỹ GPU đến Month 6 → cache đặc trưng ảnh (encoder đóng băng) để huấn luyện fusion trên đặc trưng; giảm seed ablation phụ xuống 3.

---

## 12. Real-time Simulation Plan

```
T_total(leaf, day) = T_preproc + T_vision(N tiles) + T_context + T_fusion + T_decision
```

| Chỉ số | Mục tiêu (đề xuất) | Cơ sở |
|---|---|---|
| Tần số quyết định | 1 lần/ngày/lá (ảnh ETH gần như hằng ngày `[A1]`) | Bệnh lá diễn tiến theo ngày |
| `T_total` GPU FP16 | ≤ 100 ms/lá | `[INFERENCE]` |
| `T_total` CPU 1 luồng (edge proxy) | ≤ 2 s/lá | Đủ cho trạm chụp định kỳ |
| `T_context + T_fusion` | ≤ 5% `T_total` | Nhánh ngữ cảnh rất nhẹ |
| Params / MACs | ≤ 6M / ≤ 2 GFLOPs mỗi tile | Độc lập phần cứng |

**Đo:** `eval/latency.py::profile_latency()` — warm-up 20, đo 200 lần, mean/P50/P99; CPU giới hạn 1 luồng. CPU-proxy **không** tương đương Raspberry Pi; chỉ dùng để so sánh tương đối.
**Mốc:** đo lần đầu ở Sprint 6 (Real-time Gate M3). Nếu không đạt: giảm độ phân giải tile → giảm số tile (chọn tile có triệu chứng bằng segmenter nhẹ) → FP16 → pruning → INT8 mô phỏng → cache đặc trưng ảnh theo ngày.

---

## 13. Evaluation Framework

| RQ | Metric chính | Metric phụ | Mức |
|---|---|---|---|
| RQ1 | Severity MAE (điểm %), macro-F1 grade, F1 G1 | Pathogen F1 đa nhãn, ECE, confusion với senescence | Ảnh |
| RQ2 | Forecast MAE@Δ (Δ = 1, 2, 3), lead time (ngày) | Cảnh báo giả/chuỗi, Brier score cho `P(s ≥ θ)` | Chuỗi |
| RQ3 | Cross-season MAE, AURC theo mức lỗi cảm biến | Context-shuffle Δ, giá trị trung bình của `g` theo mức lỗi | Ảnh/chuỗi |
| RQ4 | ΔMAE/ΔF1 (fusion − image-only) theo κ | Chênh lệch giữa ghép nhân tạo và ghép thật | Benchmark |
| RQ5 | Params, MACs, latency P50/P99 | MAE sau pruning/INT8 | Mô hình |
| Phân đoạn | mIoU triệu chứng | Pixel accuracy | Tile |

**Context-shuffle test (bắt buộc cho mọi mô hình fusion):** thay thời tiết của mỗi mẫu bằng thời tiết của một lá khác (a) cùng thời điểm (kiểm tra mô hình dùng thông tin thời tiết hay chỉ dùng mùa vụ), (b) khác thời điểm. Mô hình "dùng ngữ cảnh thật" phải giảm hiệu năng ở (b); báo cáo Δ.

**Thống kê:** 5 seed × 2 hướng cross-season; mean ± std; bootstrap 95% CI theo lá; Wilcoxon signed-rank theo lá, hiệu chỉnh Holm.

---

## 14. Experiment Matrix

| ID | RQ | Mô tả | Cấu hình | Dataset / split | Metric | Tiêu chí thành công | Paper |
|---|---|---|---|---|---|---|---|
| E1 | — | Segmentation & severity image-only | B1a, B1b | ETH cross-season | mIoU, MAE | Severity từ mặt nạ tương quan cao với CSV severity của ETH | Conf §Setup |
| E2 | — | Weather-only & temporal baselines | B2, B3 | ETH | Forecast MAE | Mốc dự báo hợp lý | Conf |
| E3 | RQ1 | Fusion đơn giản | B4 vs B1 | ETH | MAE, F1 G1, shuffle Δ | Xác định fusion đơn giản có dùng ngữ cảnh không | Conf Table 1 |
| E4 | RQ1 | Fusion SOTA | B5, B6 vs B1 | ETH | Như trên | — | Conf Table 1 |
| E5 | RQ1 | **EICC (C1)** | EICC vs B4–B6 | ETH | Như trên | ΔF1(G1) > 0 so với B1 và ≥ B5, p<0.05; shuffle Δ > 0 | **Conf Table 1** |
| E6 | RQ2 | Dự báo | EICC vs B2, B3, B5; past-only & observed-future | ETH | MAE@Δ | EICC thấp nhất ở Δ = 3 | **Conf Table 2** |
| E7 | RQ2 | Lead time trong replay | Như E6 + warning logic | ETH replay | Lead time, false alerts | Lead time trung bình > image-only với cùng mức cảnh báo giả | Conf Fig. |
| E8 | RQ3 | Tổng quát hóa giữa mùa | EICC ± EpiFeatures, ± TCN | Hai hướng cross-season | MAE | EpiFeatures giảm khoảng cách train–test | Conf Table 3 |
| E9 | RQ3 | Lỗi cảm biến | ± gate, ± corruption training | Sensor-fault simulator | AURC, g theo mức lỗi | Gated ≥ image-only ở mọi mức lỗi | Conf Fig. |
| E10 | RQ4 | Hiệu chỉnh mô phỏng | InfectionSimulator vs đường tăng trưởng thật | ETH | MAE đường cong | Sai số chấp nhận được trên lá held-out | Journal |
| E11 | RQ4 | Đường cong κ | Mọi họ fusion, κ ∈ {0, .25, .5, .75, 1} | Benchmark bán tổng hợp (thời tiết Thụy Sĩ + Việt Nam) | ΔMAE theo κ | Có ngưỡng κ rõ ràng | Journal |
| E12 | RQ4 | Ghép nhân tạo vs ghép thật | B4 trên PlantVillage+thời tiết ngẫu nhiên vs ETH | PlantVillage, ETH | Lợi ích fusion | Lợi ích ảo >> lợi ích thật | Journal |
| E13 | RQ5 | Nén mô hình | Pruning 30/50/70%, INT8 PTQ/QAT mô phỏng | ETH | Pareto MAE–MACs | |ΔMAE| ≤ 0.5 điểm % ở ≥ 50% giảm MACs | Journal |
| E14 | RQ3 | Độ nhạy tham số & stress | λ, κ_gate, độ dài cửa sổ 24/48/72/120 h, độ phân giải tile | Val | MAE | Kết luận ổn định | Conf (ngắn) + Journal |
| E15 | RQ1 | Giải thích | Attention map vs mặt nạ triệu chứng (pointing game) | ETH | Pointing accuracy | Attention trùng vùng triệu chứng | Journal |

---

## 15. 12-Month Roadmap

Thiết kế ngược từ publication:

```
Q1 Journal (01/10/2027)  ← cần: C1 + C2 + C3, cross-season, sensor faults, κ-curve, leakage analysis, efficiency
      ↑
Journal experiments E10–E15  ← cần: InfectionSimulator đã hiệu chỉnh, benchmark bán tổng hợp, nén mô hình
      ↑
Conference paper (02/04/2027)  ← cần: E1–E9 (RQ1–RQ3 + real-time)
      ↑
EICC v2 + reliability gate  ← cần: EICC v1, context-shuffle test, baseline fusion
      ↑
Baselines B1–B6  ← cần: segmenter, severity, đặc trưng thời tiết, split cross-season
      ↑
ETH dataset + thời tiết đã căn chỉnh  ← cần: K1–K3
      ↑
Research gap + novelty (SLR)
```

| Phase | Tháng | Sprint | Mục tiêu | Evidence cho paper |
|---|---|---|---|---|
| P1 — Gap, Data, Baseline | M1–M2 | S1–S4 | SLR, tải ETH, căn chỉnh thời tiết, segmenter, baseline image/weather/temporal | Related work, E1, E2, pilot compute |
| P2 — Fusion baseline & prototype | M2–M3 | S5–S6 | Fusion đơn giản + SOTA, context-shuffle, replay simulator, real-time | E3, E4, latency |
| P3 — Proposed method | M4–M5 | S7–S9 | EICC v1 → v2 + gate, sensor-fault simulator | E5, E6, E8, E9 |
| P4 — Conference experiments | M5 | S9–S10 | 5 seed, thống kê, lead time | E5–E9, E14 |
| P5 — Conference paper | M6 | S11–S13 | Viết, review nội bộ, nộp | Bản thảo |
| P6 — Journal extension | M7–M8 | S14–S16 | InfectionSimulator, hiệu chỉnh, benchmark κ | E10 |
| P7 — Large-scale experiments | M9–M10 | S17–S21 | κ-curve, leakage, thời tiết Việt Nam, nén, giải thích | E11–E15 |
| P8 — Journal paper | M11–M12 | S22–S26 | Viết, review, nộp | Bản thảo Q1 |

---

## 16. Biweekly Sprints (26 sprints)

Repo đề xuất: `plantctx/` (Python 3.10+, PyTorch). Cấu trúc: `data/`, `features/`, `models/`, `losses/`, `train/`, `eval/`, `sim/`, `baselines/`, `configs/`, `tests/`, `docs/`. Mọi experiment chạy qua config YAML + seed cố định; kết quả ghi `results/*.csv`.

---

### Sprint 1 · 05/10–16/10/2026 · M1
- **Objective:** khóa điều kiện K1–K3; bắt đầu SLR.
- **Research:** đọc `[A1]`, `[A2]`, `[A5]`, `[A6]`, `[A7]`; chạy truy vấn Mục 5.4 trên 3 cơ sở dữ liệu.
- **Algorithm/Model:** —
- **Coding:** `data/eth_index.py::build_index(root) -> pd.DataFrame` (leaf_id, sequence_id, plot, genotype, season, date_time, image_path, mask_path, severity, pathogens); `data/weather.py::load_station(root) -> pd.DataFrame` (timestamp, T, RH); `data/eth_index.py::count_sequences(index) -> dict`. Deps: pandas, pillow, numpy. Test: `tests/test_index.py` (1,032 chuỗi, 12,520 ảnh theo `[A1]`).
- **Simulation:** tải bộ ETH; chạy notebook/toolkit đọc dữ liệu của tác giả; đo dung lượng.
- **Expected results:** bảng số chuỗi theo tác nhân, giống, mùa; độ phủ thời tiết theo chuỗi.
- **Milestone:** K1 đạt; K2 sơ bộ.
- **Deliverables:** `docs/dataset_audit.md`, `docs/literature_matrix.xlsx` (≥15 bài).
- **Risk & Plan B:** dữ liệu quá lớn → chỉ tải ảnh đã căn chỉnh + mặt nạ + CSV; thời tiết thiếu → hỏi tác giả hoặc dùng reanalysis tại tọa độ trạm.

### Sprint 2 · 19/10–30/10/2026 · M1
- **Objective:** Gate M1; căn chỉnh thời tiết và định nghĩa nhãn.
- **Research:** hoàn tất ≥30 bài; viết novelty statement; tìm dẫn chứng cho ngưỡng RH ẩm độ lá, nhiệt độ ngưỡng của Z. tritici và nấm rỉ sắt; thang phân cấp mức độ bệnh chuẩn.
- **Algorithm/Model:** chốt định nghĩa severity, Grade 1–4, ngưỡng θ, lead time (Mục 3.1).
- **Coding:** `data/align.py::weather_window(index, hours=72, future_days=3) -> np.ndarray`; `features/epi.py::thermal_time(T, Tmin, Topt, Tmax)`, `humid_hours(RH, rho, tau)`, `vpd(T, RH)`; `data/splits.py::make_splits(index, mode='cross_season')`; `data/weather.py::fetch_reanalysis(lat, lon, start, end)`. Test: thermal_time = 0 ngoài [Tmin, Tmax]; không lá nào nằm ở 2 split.
- **Simulation:** pilot 50 chuỗi: đo dung lượng tile ở 1/2, 1/4 độ phân giải.
- **Expected results:** phân bố severity, phân bố grade theo ngưỡng đề xuất, độ phủ thời tiết.
- **Milestone:** **Gate M1 — Research & Novelty.**
- **Deliverables:** `docs/novelty_statement.md`, `docs/gate_M1.md`, `splits/*.json`, `docs/label_definition.md`.
- **Risk & Plan B:** novelty trùng → áp dụng Mục 5.5; phân bố grade quá lệch → dùng ngưỡng theo phân vị.

### Sprint 3 · 02/11–13/11/2026 · M2
- **Objective:** segmenter triệu chứng + severity image-only.
- **Research:** đọc SegFormer, EfficientNet, MobileViT; xem pipeline `sympathique-wheat`.
- **Algorithm/Model:** `SymptomSegmenter` (SegFormer-B0 hoặc U-Net-EfficientNet-B0); severity từ mặt nạ (B1b).
- **Coding:** `data/tiles.py::LeafTileDataset(index, split, tile=384, scale=0.25)`; `models/segmenter.py::SymptomSegmenter`; `train/train_seg.py`; `eval/metrics.py::miou, severity_mae`. Test: overfit 1 batch; severity từ mặt nạ ground truth trùng CSV ETH (sai số nhỏ).
- **Simulation:** train trên mùa 2022–23, test 2023–24.
- **Expected results:** E1 — mIoU, severity MAE của B1b.
- **Milestone:** pipeline ảnh end-to-end.
- **Deliverables:** `results/E1_seg.csv`, checkpoint segmenter, notebook EDA.
- **Risk & Plan B:** mặt nạ không đủ cho mọi ảnh → huấn luyện bán giám sát hoặc chỉ dùng ảnh có mặt nạ.

### Sprint 4 · 16/11–27/11/2026 · M2
- **Objective:** baseline image-only hồi quy, weather-only, temporal; pilot compute.
- **Research:** đọc mô hình tăng trưởng theo thời gian nhiệt `[A2]`; persistence/ngoại suy trong dự báo dịch bệnh.
- **Algorithm/Model:** B1a (EfficientNet-B0/MobileViT-S hồi quy severity + grade CORAL); B2 (thermal-time growth + GBM); B3 (persistence, logistic extrapolation, GRU trên đặc trưng ảnh).
- **Coding:** `models/image_regressor.py::ImageRegressor`; `baselines/weather_only.py::fit_tt_growth, fit_gbm`; `baselines/temporal.py::persistence, logistic_extrap, SeqGRU`; `losses/ordinal.py::coral_loss`. Test: CORAL loss giảm khi nhãn đúng; persistence MAE@0 = 0.
- **Simulation:** cross-season, 3 seed.
- **Expected results:** E1 (B1a), E2 (B2, B3).
- **Milestone:** baseline đầy đủ; **báo cáo pilot compute**.
- **Deliverables:** `results/E1.csv`, `results/E2.csv`, `docs/compute_pilot.md`.
- **Risk & Plan B:** B2 vượt mọi mô hình ảnh ở dự báo → đây là kết quả có giá trị; giữ làm baseline mạnh và nhấn RQ1.

### Sprint 5 · 30/11–11/12/2026 · M3
- **Objective:** fusion baselines + context-shuffle test; Prototype Gate.
- **Research:** đọc FiLM, MetaBlock, geo-prior; ghi lại cách ghép dữ liệu của `[A5, A6]`.
- **Algorithm/Model:** B4 (early/late concat), B5 (FiLM, MetaBlock, cross-attention), B6 (product-of-experts).
- **Coding:** `models/context_encoder.py::ContextEncoder` (TCN); `models/fusion.py::ConcatFusion, FiLMFusion, MetaBlockFusion, CrossAttnFusion, PoEFusion`; `eval/shuffle.py::context_shuffle(model, loader, mode='same_date'|'other_date')`. Test: FiLM với γ=β=0 trả về đặc trưng gốc; shuffle không làm đổi nhãn.
- **Simulation:** cross-season, 3 seed; shuffle test cho mọi fusion.
- **Expected results:** E3, E4 sơ bộ; shuffle Δ cho từng phương pháp.
- **Milestone:** **Prototype Gate (M2–M3).**
- **Deliverables:** `results/E3_prelim.csv`, `results/E4_prelim.csv`, `results/shuffle_prelim.csv`.
- **Risk & Plan B:** mọi fusion có shuffle Δ ≈ 0 (không dùng ngữ cảnh) → chuyển trọng tâm sang dự báo (RQ2) nơi thời tiết tương lai có vai trò rõ hơn.

### Sprint 6 · 14/12–25/12/2026 · M3
- **Objective:** sequence-replay simulator + đo real-time; Real-time Gate.
- **Research:** định nghĩa lead time, cảnh báo giả theo chuỗi.
- **Algorithm/Model:** `WarningLogic` (ngưỡng + hysteresis).
- **Coding:** `sim/replay.py::SequenceReplayer(index, model, warning)`; `models/warning.py::WarningLogic`; `eval/leadtime.py::lead_time, false_alerts`; `eval/latency.py::profile_latency(model, n=200, threads=1)`. Test: replay giữ đúng thứ tự thời gian; lead time = 0 khi cảnh báo trùng ngày vượt ngưỡng.
- **Simulation:** replay toàn bộ test season với B1, B3, B5.
- **Expected results:** latency/tile, latency/lá, lead time sơ bộ.
- **Milestone:** **Real-time Gate M3.**
- **Deliverables:** `results/E7_prelim.csv`, `results/latency_prelim.csv`, `docs/gate_M3.md`.
- **Risk & Plan B:** latency vượt mục tiêu → giảm độ phân giải tile, chọn tile có triệu chứng, cache đặc trưng.

### Sprint 7 · 28/12/2026–08/01/2027 · M4
- **Objective:** EICC v1 (C1).
- **Research:** chốt giá trị khởi tạo nhiệt độ ngưỡng & ngưỡng RH từ SLR.
- **Algorithm/Model:** `EpiFeatures` khả vi + TCN → FiLM + cross-attention; heads hiện tại + dự báo Δ=1–3.
- **Coding:** `features/epi.py::EpiFeatures(nn.Module)` (tham số học có ràng buộc); `models/eicc.py::EICC`; `losses/forecast.py::forecast_loss`; `train/train_fusion.py`. Test: gradient chảy vào Tmin/Topt/Tmax; ràng buộc Tmin < Topt < Tmax được giữ.
- **Simulation:** cross-season, 3 seed.
- **Expected results:** E5, E6 sơ bộ.
- **Milestone:** EICC v1 chạy ổn định.
- **Deliverables:** `results/E5_prelim.csv`, `results/E6_prelim.csv`, hình tham số dịch tễ học học được.
- **Risk & Plan B:** tham số dịch tễ học trôi khỏi miền hợp lý → cố định theo tài liệu, chỉ học trọng số.

### Sprint 8 · 11/01–22/01/2027 · M4
- **Objective:** EICC v2 = v1 + reliability gate + context corruption; ablation.
- **Research:** phân tích lỗi v1 theo giai đoạn bệnh và theo điều kiện thời tiết.
- **Algorithm/Model:** `ReliabilityGate`; residual fusion `h = h_v + g·Δh_c`; `L_gate`.
- **Coding:** `models/gate.py::ReliabilityGate`; `data/corrupt.py::ContextCorruptor(p, modes=['swap','gap','drift','noise','freeze'])`; `eval/ablation.py::run_ablation(cfg_list)`. Test: g = 0 cho kết quả trùng image-only; corruptor có thể tái lập theo seed.
- **Simulation:** ablation Mục 8 (7 cấu hình × 3 seed).
- **Expected results:** E5 v2, bảng ablation.
- **Milestone:** chốt thiết kế cho conference.
- **Deliverables:** `results/E5_v2.csv`, `results/ablation.csv`.
- **Risk & Plan B:** v2 không hơn v1 → giữ v1, đưa gate vào journal.

### Sprint 9 · 25/01–05/02/2027 · M5
- **Objective:** cross-season & sensor faults (E8, E9); Gate M4–M5.
- **Research:** kiểm tra hạn nộp ICONIP 2027, ECML PKDD 2027 và hạng CORE.
- **Algorithm/Model:** —
- **Coding:** `sim/sensor_faults.py::FaultSimulator(levels)`; `eval/robustness.py::aurc(curve)`. Test: mức lỗi 0 = dữ liệu gốc.
- **Simulation:** hai hướng cross-season; 5 mức lỗi × 5 loại lỗi.
- **Expected results:** E8, E9.
- **Milestone:** **Gate M4–M5.**
- **Deliverables:** `results/E8.csv`, `results/E9.csv`, `docs/gate_M5a.md`, `docs/venue_check.md`.
- **Risk & Plan B:** Tết Nguyên Đán 2027 rơi vào khoảng đầu tháng 2 `[TBD lịch trường]` → chỉ chạy batch dài, không đặt deadline viết.

### Sprint 10 · 08/02–19/02/2027 · M5
- **Objective:** chạy đủ thí nghiệm chính (5 seed) + thống kê; Conference Readiness.
- **Research:** chốt venue (Mục 22).
- **Algorithm/Model:** chốt hyperparameter trên val.
- **Coding:** `tools/run_grid.py`; `eval/stats.py::wilcoxon_holm, bootstrap_ci`; `tools/make_tables.py`. Test: bảng tự sinh từ CSV.
- **Simulation:** E3–E9 + E14, 5 seed.
- **Expected results:** bảng chính có CI, p-value, shuffle Δ.
- **Milestone:** **Conference Readiness M5.**
- **Deliverables:** `results/main_tables.xlsx`, hình chính.
- **Risk & Plan B:** không có ý nghĩa thống kê ở RQ1 → nhấn RQ2 (dự báo) và kết quả shuffle; viết trung thực effect size.

### Sprint 11 · 22/02–05/03/2027 · M6
- **Objective:** bản thảo conference v0.
- **Research:** related work định vị so với `[A1, A2, A5, A6]`.
- **Algorithm/Model:** —
- **Coding:** `tools/make_figures.py` (đường dự báo, lead time, attention vs mặt nạ).
- **Simulation:** latency cuối; replay cho hình minh họa.
- **Expected results:** bản thảo đủ các mục.
- **Milestone:** draft v0.
- **Deliverables:** `paper/conf/main.tex` v0.
- **Risk & Plan B:** quá trang → chuyển E14 vào supplementary.

### Sprint 12 · 08/03–19/03/2027 · M6
- **Objective:** review nội bộ; nộp ECML PKDD ADS nếu hạn nằm trong sprint này và Gate M5 xanh.
- **Research:** mô phỏng reviewer (novelty, leakage, baseline, thống kê).
- **Algorithm/Model:** chỉ sửa lỗi.
- **Coding:** release code tối thiểu (README, config, seed).
- **Simulation:** thí nghiệm bổ sung ≤ 20 run.
- **Expected results:** draft v1.
- **Milestone:** review nội bộ xong.
- **Deliverables:** draft v1, `docs/review_internal.md`.
- **Risk & Plan B:** hạn ECML PKDD không kịp → giữ đích ICONIP 2027.

### Sprint 13 · 22/03–02/04/2027 · M6–M7
- **Objective:** **Conference Milestone** — bản nộp hoàn chỉnh; lập kế hoạch journal.
- **Research:** chính sách mở rộng bài hội nghị thành bài tạp chí của journal đích.
- **Algorithm/Model:** —
- **Coding:** tag `v1.0-conf`.
- **Simulation:** —
- **Expected results:** bản nộp.
- **Milestone:** **Conference paper ready/submitted (≤ 6 tháng).**
- **Deliverables:** PDF nộp, `docs/journal_extension_plan.md`.
- **Risk & Plan B:** sprint đệm cho trễ ở S11–S12.

### Sprint 14 · 05/04–16/04/2027 · M7
- **Objective:** thiết kế benchmark bán tổng hợp (C3).
- **Research:** đọc mô hình nhiễm bệnh cơ học (generic infection model), mô hình tăng trưởng logistic của dịch bệnh; kiểm tra truy cập ERA5-Land/NASA POWER; chọn 3 vùng trồng ở Việt Nam và dataset ảnh có nhãn severity (kiểm licence).
- **Algorithm/Model:** đặc tả `InfectionSimulator` và quy tắc ghép theo κ.
- **Coding:** `sim/weather_sources.py::get_hourly(lat, lon, start, end, source)`; `docs/benchmark_spec.md`. Test: chuỗi giờ đủ độ dài, không trùng lặp.
- **Simulation:** tải thời tiết 3 vùng Việt Nam + tọa độ ETH.
- **Expected results:** đặc tả benchmark được cố vấn duyệt.
- **Milestone:** benchmark spec v1.
- **Deliverables:** `docs/benchmark_spec.md`, dữ liệu thời tiết đã tải.
- **Risk & Plan B:** không truy cập được ERA5 → dùng NASA POWER hoặc Open-Meteo historical.

### Sprint 15 · 19/04–30/04/2027 · M8
- **Objective:** `InfectionSimulator` + hiệu chỉnh trên ETH (E10).
- **Research:** chọn thước đo sai số đường cong.
- **Algorithm/Model:** nhiễm bệnh theo nhiệt độ × thời gian ẩm; tăng trưởng severity logistic theo thời gian nhiệt; tham số hiệu chỉnh bằng tối ưu hóa trên lá train.
- **Coding:** `sim/infection.py::InfectionSimulator(params).simulate(weather) -> severity_curve`; `sim/calibrate.py::fit_params(curves, weather)`. Test: thời tiết khô hoàn toàn → không có nhiễm mới.
- **Simulation:** hiệu chỉnh mùa 2022–23, kiểm tra 2023–24.
- **Expected results:** E10.
- **Milestone:** simulator đã hiệu chỉnh.
- **Deliverables:** `results/E10.csv`, hình đường cong mô phỏng vs thật.
- **Risk & Plan B:** sai số lớn → dùng mô hình thống kê học từ ETH (GBM) làm simulator dữ liệu-hóa.

### Sprint 16 · 03/05–14/05/2027 · M8
- **Objective:** sinh benchmark theo κ; thí nghiệm leakage (E12); Journal Extension Gate.
- **Research:** thiết kế minh họa leakage theo đúng cách ghép của `[A5]`.
- **Algorithm/Model:** quy tắc ghép ảnh–chuỗi theo κ.
- **Coding:** `sim/pairing.py::build_benchmark(images, curves, kappa, seed)`; `baselines/artificial_pairing.py::pair_like_A5(plantvillage, weather_table)`. Test: κ = 0 → tương quan ngữ cảnh–nhãn ≈ 0.
- **Simulation:** 5 mức κ; PlantVillage + thời tiết ngẫu nhiên.
- **Expected results:** benchmark v1, E12.
- **Milestone:** **Gate M8.**
- **Deliverables:** `data_bench/v1/`, `results/E12.csv`, `docs/gate_M8.md`.
- **Risk & Plan B:** benchmark bị coi là tầm thường → thêm biến thể có ngữ cảnh gây hiểu nhầm (misleading context).

### Sprint 17 · 17/05–28/05/2027 · M9
- **Objective:** đường cong κ cho mọi họ fusion (E11).
- **Research:** phân tích lý thuyết đơn giản: lợi ích fusion vs thông tin tương hỗ giữa ngữ cảnh và nhãn.
- **Algorithm/Model:** —
- **Coding:** `eval/kappa_curve.py::run_kappa(models, kappas)`. Test: cấu hình chạy lại cho cùng kết quả theo seed.
- **Simulation:** 6 họ fusion × 5 κ × 3 seed.
- **Expected results:** đường cong ΔMAE theo κ.
- **Milestone:** bằng chứng RQ4.
- **Deliverables:** `results/E11.csv`, hình κ-curve.
- **Risk & Plan B:** quá nhiều run → cache đặc trưng ảnh, chỉ huấn luyện phần fusion.

### Sprint 18 · 31/05–11/06/2027 · M9
- **Objective:** kịch bản Việt Nam (thời tiết 3 vùng) trên benchmark.
- **Research:** mô tả khí hậu các vùng chọn và bệnh hại liên quan trong tài liệu.
- **Algorithm/Model:** đánh giá chuyển miền thời tiết: huấn luyện trên thời tiết Thụy Sĩ, kiểm tra trên thời tiết Việt Nam.
- **Coding:** `eval/domain_shift.py::weather_shift_eval`. Test: phân phối thời tiết hai miền được báo cáo.
- **Simulation:** benchmark với thời tiết Việt Nam.
- **Expected results:** mức suy giảm khi đổi miền thời tiết; vai trò của EpiFeatures.
- **Milestone:** —
- **Deliverables:** `results/E11_vn.csv`.
- **Risk & Plan B:** thời tiết Việt Nam nằm ngoài miền nhiệt độ của simulator → giới hạn phân tích trong miền hợp lệ, nêu rõ.

### Sprint 19 · 14/06–25/06/2027 · M10
- **Objective:** nén mô hình (E13).
- **Research:** chọn pruning có cấu trúc và PTQ/QAT.
- **Algorithm/Model:** pruning kênh; INT8 fake-quant; chọn tile thông minh.
- **Coding:** `compress/prune.py::structured_prune`; `compress/quant.py::ptq_int8, qat_int8`; `eval/latency.py` thêm MACs. Test: tỷ lệ tham số giảm đúng; FP32 vs fake-quant sai khác nhỏ.
- **Simulation:** 3 mức pruning × PTQ/QAT.
- **Expected results:** Pareto front.
- **Milestone:** bằng chứng RQ5.
- **Deliverables:** `results/E13.csv`, hình Pareto.
- **Risk & Plan B:** QAT không ổn định → chỉ báo cáo PTQ + pruning.

### Sprint 20 · 28/06–09/07/2027 · M10
- **Objective:** giải thích & hiệu chỉnh xác suất (E15).
- **Research:** pointing game, ECE, reliability diagram.
- **Algorithm/Model:** temperature scaling cho head xác suất vượt ngưỡng.
- **Coding:** `eval/explain.py::pointing_game(attn, mask)`; `eval/calibration.py::ece, temperature_scale`. Test: pointing game = 1 khi attention trùng mặt nạ.
- **Simulation:** ETH test season.
- **Expected results:** E15, ECE trước/sau hiệu chỉnh.
- **Milestone:** —
- **Deliverables:** `results/E15.csv`, hình attention vs mặt nạ.
- **Risk & Plan B:** attention không trùng triệu chứng → báo cáo trung thực, phân tích vùng mô hình dựa vào.

### Sprint 21 · 12/07–23/07/2027 · M11
- **Objective:** Journal Experiment Gate M10 (đặt ở S21 để có 1 sprint gom kết quả); chạy lại toàn bộ bằng cấu hình cuối.
- **Research:** checklist Q1: robustness, generalization, ablation, efficiency, real-time.
- **Algorithm/Model:** final = EICC v2 + gate (+ nén nếu E13 đạt).
- **Coding:** tag `v2.0-journal-rc`; `tools/reproduce_all.sh`.
- **Simulation:** chạy lại E1–E15.
- **Expected results:** bảng journal đầy đủ.
- **Milestone:** **Gate M10.**
- **Deliverables:** `results/journal_tables.xlsx`, `docs/gate_M10.md`.
- **Risk & Plan B:** thiếu một trụ bằng chứng → bỏ claim tương ứng, không kéo dài thí nghiệm quá S22.

### Sprint 22 · 26/07–06/08/2027 · M11
- **Objective:** bản thảo journal v0 (Method, Experiments).
- **Research:** cập nhật related work 2027.
- **Algorithm/Model:** —
- **Coding:** hình/bảng tự động.
- **Simulation:** thí nghiệm bổ sung ≤ 20 run.
- **Expected results:** v0.
- **Milestone:** —
- **Deliverables:** `paper/journal/main.tex` v0.
- **Risk & Plan B:** trùng lặp nhiều với conference → viết lại theo cấu trúc journal, dẫn chiếu rõ ràng.

### Sprint 23 · 09/08–20/08/2027 · M12
- **Objective:** bản thảo journal v1 (Intro, Discussion, Limitations).
- **Research:** limitation: một địa điểm, hai mùa, lúa mì, không có ẩm độ lá đo trực tiếp, simulator đơn giản hóa.
- **Algorithm/Model:** —
- **Coding:** release code + model card + benchmark card.
- **Simulation:** —
- **Expected results:** v1.
- **Milestone:** —
- **Deliverables:** draft v1, repo công khai.
- **Risk & Plan B:** —

### Sprint 24 · 23/08–03/09/2027 · M12
- **Objective:** review nội bộ chuẩn Q1.
- **Research:** mô phỏng reviewer + AE.
- **Algorithm/Model:** sửa lỗi nhỏ.
- **Coding:** chạy `reproduce_all.sh` trên máy sạch.
- **Simulation:** thí nghiệm theo review ≤ 30 run.
- **Expected results:** v2.
- **Milestone:** review nội bộ xong.
- **Deliverables:** draft v2, bảng phản hồi review.
- **Risk & Plan B:** yêu cầu lớn → đưa vào future work.

### Sprint 25 · 06/09–17/09/2027 · M12
- **Objective:** hoàn thiện gói nộp, chọn journal cuối.
- **Research:** kiểm tra lại quartile, scope, APC tại thời điểm nộp.
- **Algorithm/Model:** —
- **Coding:** tag `v2.0-journal`.
- **Simulation:** —
- **Expected results:** gói nộp.
- **Milestone:** —
- **Deliverables:** PDF, cover letter, highlights, supplementary.
- **Risk & Plan B:** —

### Sprint 26 · 20/09–01/10/2027 · M12
- **Objective:** **Journal Milestone** — nộp; buffer.
- **Research:** kế hoạch revision.
- **Algorithm/Model:** —
- **Coding:** —
- **Simulation:** —
- **Expected results:** nộp Q1.
- **Milestone:** **Q1 Journal ready/submitted (≤ 12 tháng).**
- **Deliverables:** xác nhận nộp, `docs/final_report.md`.
- **Risk & Plan B:** buffer cho trễ từ S21–S25.

---

## 17. Algorithm Development Plan

| Version | Sprint | Problem addressed | Algorithm change | Expected improvement | Experiment | Success criteria |
|---|---|---|---|---|---|---|
| **v0 — Baseline** | S3–S4 | Cần mốc so sánh | Segmenter + severity từ mặt nạ; hồi quy image-only; weather-only; temporal extrapolation | — | E1, E2 | Severity từ mặt nạ khớp CSV ETH |
| **v0.5 — Baseline enhancement** | S4–S5 | Grade lệch lớp, ít chuỗi | CORAL ordinal loss; pretrain segmenter; fusion concat/FiLM/MetaBlock/cross-attn | Mốc fusion công bằng | E3, E4 | Ổn định qua 3 seed |
| **v1 — EICC** | S7 | Fusion không có thiên kiến dịch tễ học | `EpiFeatures` khả vi + TCN; FiLM + cross-attention; heads dự báo | H1, H2 | E5, E6 | EICC ≥ B5 và > B1 ở F1(G1), MAE@3 |
| **Ablation** | S8 | Thành phần nào tạo lợi ích | 7 cấu hình Mục 8 | Xác định thành phần cốt lõi | Ablation, E8 | Kết luận nhất quán giữa hai hướng cross-season |
| **v2 — EICC + gate** | S8 | Ngữ cảnh hỏng làm hại mô hình | Residual fusion + `ReliabilityGate` + context corruption | H3 | E9 | Gated ≥ image-only ở mọi mức lỗi |
| **Optimization** | S10 (conf), S19 (journal) | Ngân sách biên | Chọn tile, FP16, pruning, INT8 mô phỏng | H5 | E13 | |ΔMAE| ≤ 0.5 điểm % ở ≥ 50% giảm MACs |
| **Final** | S21 | Tổng quát hóa & khả năng giải thích | v2 + nén + hiệu chỉnh xác suất | — | E1–E15 | Mọi tiêu chí Mục 25 |

Quy tắc: mỗi thay đổi ghi vào `docs/decision_log.md`: hypothesis → experiment ID → kết quả → giữ/bỏ.

---

## 18. Model Development Plan

- **Representation:** ảnh — tile 384×384 ở độ phân giải giảm (chốt ở pilot), chuẩn hóa màu theo ảnh; mặt nạ lá để loại nền. Thời tiết — chuỗi hằng giờ 72 giờ quá khứ (+ 24Δ giờ tương lai trong thiết lập observed-future), chuẩn hóa theo thống kê train; đặc trưng dịch tễ học `e_t`.
- **Loss:** Mục 7.3. Giá trị khởi đầu (tune trên val): λ_ord ∈ {0.5, 1}, λ_path ∈ {0.5, 1}, λ_fc ∈ {0.5, 1, 2}, λ_g ∈ {0.1, 0.5}, β ∈ {0.01, 0.05}, p_c ∈ {0.2, 0.4}.
- **Training:** AdamW (lr 3e-4 fusion/heads, 3e-5 image encoder), cosine schedule, 60 epoch, early stopping theo val severity MAE, AMP. Gom các tile của cùng lá bằng attention pooling.
- **Validation:** theo lô trong mùa train; không xem test đến S10 (conference) và S21 (journal).
- **Augmentation:** ảnh — lật, xoay 90°, color jitter nhẹ, blur; **không** dùng augmentation làm thay đổi diện tích triệu chứng. Thời tiết — jitter nhỏ trong miền sai số cảm biến; augmentation lỗi cảm biến chỉ dùng trong context corruption.
- **Ablation bắt buộc:** Mục 8.
- **Complexity/latency:** báo cáo cho mọi mô hình trong bảng chính.
- **Nguyên tắc:** không thêm độ phức tạp nếu không gắn với H1–H5 và một experiment trong Mục 14.

---

## 19. Milestones & Feasibility Gates

| Gate | Thời điểm | Tiêu chí 🟢 | 🟡 | 🔴 → hành động |
|---|---|---|---|---|
| **M1 — Research & Novelty** | Cuối S2 (30/10/2026) | K1–K3 đạt; SLR ≥ 30 bài không thấy trùng C1; nhãn đã định nghĩa | Thời tiết phủ 70–90% | Không tải được ETH hoặc thời tiết < 70% → Plan B dữ liệu (Mục 21); novelty trùng → Mục 5.5 |
| **M2–M3 — Prototype** | Cuối S5 (11/12/2026) | Segmenter, severity, baseline B1–B6, context-shuffle chạy; benchmark sơ bộ | Shuffle Δ ≈ 0 cho mọi fusion ở T1 | Không pipeline nào chạy end-to-end → tạm bỏ phân đoạn, dùng severity CSV |
| **M3 — Real-time** | Cuối S6 (25/12/2026) | Đạt bảng Mục 12 trong replay | Vượt ≤ 2× trên CPU-proxy | Vượt > 2× → tối ưu Mục 12 trước S8 |
| **M4–M5 — Conference Research** | Cuối S9 (05/02/2027) | Bằng chứng sơ bộ H1 hoặc H2, và H3 | Chỉ H2 | Không H1, không H2 → thu hẹp contribution (Mục 21) |
| **M5 — Conference Readiness** | Cuối S10 (19/02/2027) | E3–E9 đủ 5 seed, thống kê, dàn ý bài | Thiếu E9 | Thiếu E5/E6 → chỉ nộp venue B |
| **M6 — Conference Milestone** | Cuối S13 (02/04/2027) | Bản nộp hội nghị | — | Trễ → buffer, venue kế tiếp |
| **M8 — Journal Extension** | Cuối S16 (14/05/2027) | Simulator hiệu chỉnh đạt; benchmark κ và E12 có kết quả | Chỉ có E12 | Cả hai fail → journal dựa trên C1/C2 + E13–E15 |
| **M10 — Journal Experiment** | Cuối S21 (23/07/2027) | Robustness, generalization, ablation, efficiency, real-time đầy đủ | Thiếu kịch bản Việt Nam | Thiếu ≥ 2 trụ → hạ đích sang Smart Agricultural Technology |
| **M12 — Journal Milestone** | Cuối S26 (01/10/2027) | Nộp Q1 | — | — |

---

## 20. Critical Path

```
[S1] Tải ETH + K1–K3 ──► [S2] Căn chỉnh thời tiết + nhãn + Gate M1 ──► [S3–S4] Segmenter + baselines
     ──► [S5] Fusion baselines + shuffle test ──► [S7–S8] EICC v1/v2 + gate
     ──► [S9–S10] E5–E9 đủ seed + thống kê ──► [S11–S13] Conference paper
     ──► [S14–S16] Simulator + benchmark κ (Gate M8) ──► [S17–S18] κ-curve + Việt Nam
     ──► [S21] Chạy lại final + Gate M10 ──► [S22–S26] Journal paper
```

- **Critical tasks:** tải và căn chỉnh ETH (S1–S2); segmenter (S3); context-shuffle test (S5); EICC ổn định (S7); thống kê chính (S10); hiệu chỉnh simulator (S15).
- **Song song:** SLR (S1–S2, liên tục); replay & latency (S6); sensor-fault simulator (có thể làm sớm từ S6); tải thời tiết reanalysis (từ S2); nén mô hình (S19, có thể bắt đầu S14).
- **Bottlenecks:** (1) dung lượng ảnh độ phân giải cao; (2) quỹ GPU ở S10 và S17; (3) ít chuỗi cho dự báo.
- **Buffer:** S13 (conference), S26 (journal); Gate M10 ở S21.

---

## 21. Risk & Contingency

| Risk | Trigger | Plan A | Plan B |
|---|---|---|---|
| Novelty yếu | SLR thấy bài trùng tiêu chí 5.4 | Tăng độ sâu C1 (tham số dịch tễ học học được, dự báo lesion-level) | C3 làm đóng góp chính (Mục 5.5) |
| Không tải được ETH / thời tiết thiếu | K1/K2 fail | Liên hệ tác giả; dùng reanalysis tại tọa độ trạm | Benchmark bán tổng hợp làm dữ liệu chính, **đổi tên đề tài** thành nghiên cứu có kiểm soát |
| Ngữ cảnh không được dùng | Shuffle Δ ≈ 0 | Chuyển trọng tâm sang dự báo Δ = 2–3 ngày | Kết luận âm tính có giá trị: báo cáo "thời tiết không giúp chẩn đoán tức thời" + C3 giải thích khi nào giúp |
| Hiệu ứng thời tiết nhỏ | ΔMAE trong khoảng nhiễu | Tăng số seed, đánh giá theo lá | Nhấn lead time và robustness thay vì độ chính xác |
| Model không hội tụ | Val loss dao động | Giảm lr, đóng băng image encoder | Huấn luyện fusion trên đặc trưng cache |
| Baseline không tái lập | > 2 tuần | Dùng mặt nạ/CSV đã xuất | Tự cài bản rút gọn, ghi rõ khác biệt |
| Real-time không đạt | Vượt Mục 12 | Giảm tile, FP16 | Pruning + INT8 mô phỏng; cache đặc trưng |
| Simulator C3 kém | Gap held-out lớn | Mô hình thống kê dữ liệu-hóa | Chỉ dùng κ-curve định tính, không claim định lượng |
| Conference evidence yếu | Gate M5 🔴 | Thêm seed, phân tích theo lá | Thu hẹp về 1 RQ mạnh nhất; nộp venue B |
| Journal novelty yếu | Gate M8 🔴 | Thêm chiều đánh giá (domain shift thời tiết, giải thích) | Hạ đích sang Smart Agricultural Technology (vẫn Q1, OA) |
| Reviewer phản biện "lúa mì, Thụy Sĩ" | Phản hồi review | Nêu limitation; kịch bản thời tiết Việt Nam | Đề xuất bước tiếp theo có dữ liệu cây trồng Việt Nam (ngoài phạm vi 12 tháng) |

**Kill criteria:**
- KC1: Hết S2 không tải được ETH **và** không có dữ liệu ghép thật thay thế → bỏ claim "real paired"; đề tài trở thành nghiên cứu benchmark có kiểm soát (C3).
- KC2: Hết S8 mà EICC không vượt B5 ở bất kỳ RQ1/RQ2 nào (3 seed) → bỏ C1 khỏi claim chính, giữ C2 + C3.
- KC3: Hết S16 simulator không đạt sai số chấp nhận được → bỏ phần định lượng của C3.
- KC4: Hết S10 mọi fusion đều không vượt image-only **và** weather-only ở dự báo → dừng hướng fusion, viết bài phân tích âm tính + protocol chống leakage.

---

## 22. Conference Strategy

Bài sẵn sàng **02/04/2027 (S13)**. Hạn nộp dưới đây kiểm chứng ngày 01/10/2026. **Hạng CORE chưa kiểm chứng được** (cổng CORE chặn truy cập tự động) — tra tại portal.core.edu.au trước S10.

| Venue | Hạn nộp | Địa điểm / thời gian | Định dạng | Hạng CORE | Phù hợp | Vai trò |
|---|---|---|---|---|---|---|
| **ICONIP 2027** | `[TBD]` — năm 2026 hạn 10/05/2026 `[A17]` → ước lượng tháng 5/2027 | `[TBD]` | Springer LNCS 12–15 trang (theo 2026) | `[TBD]` (hiểu biết: B, chưa xác minh) | Neural networks & applications | **Primary** |
| **ECML PKDD 2027 — Applied Data Science track** | `[TBD]` — năm 2026 hạn bài 12/03/2026 `[A15]` → ước lượng tháng 3/2027 | Eindhoven, 30/08–03/09/2027 `[A14]` | Springer LNCS 16 trang (theo 2026) | `[TBD]` (hiểu biết: A, chưa xác minh) | Ứng dụng ML có tác động thực tế; "methodological novelty is not required" nhưng cần cơ sở khoa học `[A15]` | **Stretch** — chỉ khi hạn ≥ 19/03/2027 và Gate M5 🟢 |
| IEEE ICCE 2027 (trong tài liệu gốc) | 15/08/2026 `[A16]` | Las Vegas, 08–11/01/2027 | — | — | — | **Đã hết hạn** |
| IEEE ATC 2027 (trong tài liệu gốc) | `[TBD]` — ATC 2026 diễn ra 15–17/10/2026 `[A20]` | `[TBD]` | `[TBD]` | `[TBD]` (không chắc có trong CORE) | Viễn thông, IoT | Dự phòng nếu cần venue Việt Nam |
| IJCNN 2027 / EUSIPCO 2027 | 31/01/2027 `[A18]` / 06/02/2027 `[A19]` | Cape Town / Darmstadt | 6 trang IEEE / `[TBD]` | `[TBD]` | Phù hợp | Không khuyến nghị: rơi vào S9, trước Conference Readiness |

**Khuyến nghị:** lập kế hoạch cho **ICONIP 2027**; nâng lên ECML PKDD ADS chỉ khi hạn và Gate M5 cho phép. Lý do (C13 mức 1 — academic quality): nộp sớm vào IJCNN/EUSIPCO buộc bỏ E8–E9 và thống kê đầy đủ.
**Yêu cầu tối thiểu cho venue B:** E1–E6 + context-shuffle + ablation cốt lõi + 5 seed. Venue A: thêm E7–E9 đầy đủ, hai hướng cross-season.

---

## 23. Journal Strategy

Quartile theo SCImago (SJR 2025), kiểm chứng ngày 01/10/2026:

| Journal | Q (SJR 2025) | Scope fit | APC | Yêu cầu contribution | Vai trò |
|---|---|---|---|---|---|
| **Computers and Electronics in Agriculture** (Elsevier) | Q1 ở 5 chuyên ngành; SJR 2.165 `[A11]` | Computing + agriculture; công trình ETH liên quan đã đăng ở đây `[A4]` | Subscription; SCImago ước lượng APC nếu chọn OA ~3,704 USD `[A11]` | Phương pháp mới + đánh giá nghiêm ngặt + ý nghĩa nông học | **Primary** (không bắt buộc APC) |
| **Plant Phenomics** (Elsevier) | Q1; SJR 1.710 `[A13]` | Phenotyping, mô hình hóa dữ liệu thực vật | OA; ước lượng ~3,536 USD `[A13]` | Phương pháp + insight sinh học | Fallback 1 (cần kinh phí APC) |
| **Smart Agricultural Technology** (Elsevier) | Q1; SJR 1.169 `[A12]` | Hệ thống thông minh cho nông nghiệp | OA; ước lượng ~3,314 USD `[A12]` | Ứng dụng + hệ thống | Fallback 2 (cần kinh phí APC) |

**Khác biệt bắt buộc so với conference:** C3 (simulator + benchmark κ + phân tích leakage), kịch bản thời tiết Việt Nam, nén mô hình, giải thích, hiệu chỉnh xác suất, release code và benchmark.
**Kiểm chứng:** S25 — tra lại quartile, scope, APC, chính sách mở rộng bài hội nghị.

---

## 24. Final Feasibility Report

| Category | Status | Evidence | Risk | Mitigation | Confidence |
|---|---|---|---|---|---|
| Research Gap | 🟢 | Leakage trong `[A5, A6]`; ETH chưa có fusion/dự báo `[A1, A2]` | Bài mới 2026 chưa tìm thấy | SLR Gate M1 | Cao |
| Novelty | 🟡 | C1–C3 chưa thấy trùng | FiLM/cross-attn đã biết | Formulation dịch tễ học + gate + protocol; Plan B 5.5 | Trung bình |
| Algorithm | 🟢 | Khối chuẩn, ràng buộc rõ | Gate suy biến | Mục tiêu gate có giám sát | Cao |
| Model | 🟢 | Mặt nạ sẵn có; backbone nhẹ | Ít chuỗi | Pretrain + đặc trưng dịch tễ học | Cao |
| Dataset | 🟡 | Ghép thật, có severity & thời tiết `[A1]` | 1 địa điểm, 2 mùa, lúa mì, thiếu ẩm độ lá | Cross-season; reanalysis; C3 | Trung bình |
| Simulation | 🟢 | Replay + lỗi cảm biến đơn giản; simulator hiệu chỉnh bằng dữ liệu thật | Simulator đơn giản hóa | Định vị là nghiên cứu có kiểm soát | Trung bình–cao |
| Computation | 🟡 | Mô hình nhẹ | Dung lượng ảnh & GPU `[TBD]` | Pilot S2–S4; cache đặc trưng | Trung bình |
| Baseline | 🟢 | Code ETH công khai; baseline fusion dễ cài | Pipeline ETH phức tạp | Dùng mặt nạ/CSV đã xuất | Cao |
| Real-time | 🟢 | Quyết định theo ngày | CPU-proxy ≠ thiết bị | Báo cáo params/MACs | Cao (trong simulation) |
| Conference ≤6M | 🟡 | RQ1–RQ3 chỉ cần ETH | Hiệu ứng thời tiết có thể nhỏ `[A2]`; Tết | Nhấn dự báo + shuffle test; buffer S13 | Trung bình |
| Journal ≤12M | 🟡 | C3 + Việt Nam + nén + giải thích | Phản biện về tính đại diện | Limitation rõ; hiệu chỉnh bằng dữ liệu thật | Trung bình |

**Kết luận: 🟡 FEASIBLE WITH CONDITIONS.** Điều kiện: K1 (tải được ETH), K2 (thời tiết phủ đủ, đủ chuỗi mỗi tác nhân), K3 (GPU + lưu trữ), và Gate M1 xác nhận novelty C1. Nếu K1/K2 fail, đề tài chuyển sang dạng nghiên cứu benchmark có kiểm soát (KC1) — vẫn công bố được nhưng claim hẹp hơn.

---

## 25. Success Criteria

**Conference (≤ 02/04/2027):**
1. E1: severity từ mặt nạ khớp CSV ETH; baseline B1–B6 đầy đủ.
2. H1: EICC cải thiện F1(G1) hoặc severity MAE so với image-only, p<0.05, cross-season.
3. H2: EICC có forecast MAE@3 thấp nhất và lead time trung bình lớn hơn image-only ở cùng mức cảnh báo giả.
4. Context-shuffle Δ > 0 có ý nghĩa cho EICC (bằng chứng mô hình dùng thời tiết thật).
5. H3: gated EICC ≥ image-only ở mọi mức lỗi cảm biến.
6. Real-time trong replay đạt Mục 12; code tái lập bằng một lệnh.

**Journal (≤ 01/10/2027):**
1. Toàn bộ tiêu chí conference trên mô hình cuối.
2. H4: κ-curve có ngưỡng rõ; E12 cho thấy ghép nhân tạo thổi phồng lợi ích fusion.
3. Kịch bản thời tiết Việt Nam được báo cáo với phân tích domain shift.
4. H5: |ΔMAE| ≤ 0.5 điểm % ở ≥ 50% giảm MACs.
5. Nộp một journal Q1 (SJR hiện hành).

**Quy trình:** mỗi sprint có deliverable trong repo; mỗi Gate có biên bản `docs/gate_*.md`; mọi kết quả có config + seed + commit hash.

---

## Phụ lục A — Nguồn đã kiểm chứng (truy cập 01/10/2026)

- **A1** — Anderegg J., McDonald B. A. *High-Resolution Leaf Image Sequences with Geometric Alignment for Dynamic Phenotyping of Foliar Diseases*. Scientific Data, 2026. [Bài báo](https://www.nature.com/articles/s41597-026-06567-y) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12913674/) · Dữ liệu: doi 10.3929/ethz-b-000739194 · Code: [github.com/and-jonas/sympathique-wheat](https://github.com/and-jonas/sympathique-wheat)
- **A2** — Anderegg J. et al. *Tracking Lesion Growth in the Field: Imaging and Deep Learning Reveal Components of Quantitative Resistance*. bioRxiv, 2025. [Link](https://www.biorxiv.org/content/10.1101/2025.05.20.655031v1.full)
- **A3** — Anderegg J. et al. *SYMPATHIQUE: image-based tracking of symptoms and monitoring of pathogenesis to decompose quantitative disease resistance in the field*. Plant Methods, 2024. [Link](https://link.springer.com/article/10.1186/s13007-024-01290-4) — trang này không đọc được trong phiên lập kế hoạch (bị giới hạn truy cập); thông tin lấy từ phần tài liệu tham khảo của A1.
- **A4** — Zenkl R. et al. *Towards high throughput in-field detection and quantification of wheat foliar diseases using deep learning*. Computers and Electronics in Agriculture, 2025. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0168169924012456) · Dataset *Wheat Foliar Diseases in Context* (5.1 GB, CC BY 4.0): [Zenodo 15310826](https://zenodo.org/records/15310826)
- **A5** — Nasir et al. *Interpretable deep multimodal-based tomato disease diagnosis and severity estimation*. Scientific Reports, 2025. [Link](https://www.nature.com/articles/s41598-025-21611-4)
- **A6** — Vanmathi C. et al. *AgriFusionNet: a context-aware multimodal leaf disease diagnosis and classification system*. Frontiers in Fungal Biology, 2026. [Link](https://www.frontiersin.org/journals/fungal-biology/articles/10.3389/ffunb.2026.1779786/full)
- **A7** — *Multimodal Deep Learning and Foundation Models for Early Detection and Forecasting of Plant Diseases* (systematic review). Plants 15(17):2564, 2026. [Link](https://www.mdpi.com/2223-7747/15/17/2564)
- **A8** — Singh D. et al. *PlantDoc: A Dataset for Visual Plant Disease Detection*. [arXiv 1911.10317](https://arxiv.org/pdf/1911.10317)
- **A9** — *New Plant Diseases Dataset* (Kaggle). [Link](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
- **A10** — Hughes D. P., Salathé M. *An open access repository of images on plant health to enable the development of mobile disease diagnostics* (PlantVillage), arXiv 1511.08060, 2015 [F — kiểm link khi tải].
- **A11** — SCImago: Computers and Electronics in Agriculture. [Link](https://www.scimagojr.com/journalsearch.php?q=30441&tip=sid&clean=0)
- **A12** — SCImago: Smart Agricultural Technology. [Link](https://www.scimagojr.com/journalsearch.php?q=21101111783&tip=sid&clean=0)
- **A13** — SCImago: Plant Phenomics. [Link](https://www.scimagojr.com/journalsearch.php?q=21101043443&tip=sid&clean=0)
- **A14** — ECML PKDD 2027. [Link](https://ecmlpkdd.org/2027/)
- **A15** — ECML PKDD 2026 Applied Data Science Track (hạn và định dạng). [Link](https://ecmlpkdd.org/2026/submissions-ads-track/)
- **A16** — IEEE ICCE 2027 Call for Papers. [PDF](https://icce.org/2027/wp-content/uploads/2026/04/ICCE2027CFP_20260421_v1.pdf)
- **A17** — ICONIP 2026 CFP (EasyChair). [Link](https://easychair.org/cfp/iconip2026)
- **A18** — IJCNN 2027 Call for Papers. [Link](https://ijcnn.org/2027/authors/call-for-papers)
- **A19** — EUSIPCO 2027. [Link](https://eusipco2027.de/)
- **A20** — ATC 2026 (15–17/10/2026). [Link](https://www.clocate.com/international-conference-on-advanced-technologies-for-communications-atc/22301/)
- **A21** — Anderegg J. et al. *Combining High-Resolution Imaging, Deep Learning, and Dynamic Modeling to Separate Disease and Senescence in Wheat Canopies*. Plant Phenomics, 2024. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2643651524001717)
- **A22** — *Recent advances in plant disease severity assessment using convolutional neural networks*. Scientific Reports, 2023. [Link](https://www.nature.com/articles/s41598-023-29230-7)
- **A23** — *Cotton Leaf Disease Dataset with Severity Levels*. Mendeley Data. [Link](https://data.mendeley.com/datasets/74jsdxtmx2/1)

**Tài liệu nền tảng [F]** (trích theo hiểu biết, kiểm tra link khi tải): FiLM (Perez et al., AAAI 2018); MetaBlock (Pacheco & Krohling, IEEE JBHI 2021); presence-only geographical priors (Mac Aodha et al., ICCV 2019); generic infection model for foliar fungal pathogens (Magarey et al., Phytopathology 2005); SegFormer (Xie et al., NeurIPS 2021); EfficientNet (Tan & Le, ICML 2019); MobileViT (Mehta & Rastegari, ICLR 2022); TCN (Bai et al., arXiv 1803.01271); CORAL ordinal regression (Cao et al., Pattern Recognition Letters 2020); ERA5-Land (Muñoz-Sabater et al., ESSD 2021).

## Phụ lục B — Danh sách `[TBD]` cần kiểm chứng

| # | Mục | Giả định hiện tại | Cách kiểm chứng | Sprint |
|---|---|---|---|---|
| 1 | Dung lượng bộ ETH | Vài chục–vài trăm GB | Tải thử | S1 |
| 2 | Độ phủ thời tiết theo chuỗi | ≥ 90% | `weather_coverage()` | S1 |
| 3 | Số chuỗi mỗi tác nhân | ≥ 100 | `count_sequences()` | S1 |
| 4 | Ngưỡng Grade 1–4 | 5 / 15 / 30% | Phân bố dữ liệu + thang chuẩn trong SLR | S2 |
| 5 | Ngưỡng RH cho ẩm độ lá; nhiệt độ ngưỡng cho STB và rỉ sắt | 90%; theo `[A2]` | SLR | S2 |
| 6 | Truy cập ERA5-Land / NASA POWER từ mạng trường | Được | Thử API | S2 |
| 7 | GPU và lưu trữ của trường | ≥ 8 GB VRAM | Hỏi quản trị lab | S1 |
| 8 | Dataset Zenkl có ngày/địa điểm | Không | Đọc README | S3 |
| 9 | Licence dataset severity dùng cho C3 | Cho phép nghiên cứu | Trang dataset | S14 |
| 10 | Hạn ICONIP 2027, ECML PKDD 2027; hạng CORE | Tháng 5 / tháng 3 năm 2027; B / A | Trang venue; portal CORE | S9 |
| 11 | ATC 2027 | Chưa công bố | Trang REV/ATC | S9 |
| 12 | Lịch nghỉ Tết 2027 của trường | Đầu tháng 2/2027 | Lịch học vụ IU | S1 |
| 13 | Chính sách mở rộng bài hội nghị của COMPAG | Cần nội dung mới đáng kể | Guide for authors | S13 |

## Phụ lục C — Bản yêu cầu nghiên cứu đã điều chỉnh theo đề tài

*Dùng thay cho bản yêu cầu gốc (có thể dán làm Project instructions). Ánh xạ thuật ngữ ở Mục 0.*

**NHIỆM VỤ.** Đọc và phân tích toàn bộ file của đề tài *"Context-Aware Edge AIoT Plant Pathology: Fusing Morphological Vision with Microclimatic Environmental Dynamics"* và xây dựng Research & Algorithm Development Roadmap 12 tháng, tập trung hoàn toàn vào phát triển giải thuật + mô hình AI/ML + simulation + experimental validation trên GPU sẵn có tại trường. Không lắp node cảm biến, không chụp ảnh tại nhà lưới, không mua hoặc nâng cấp phần cứng, không deploy lên thiết bị biên, không điều khiển thiết bị phun, không field test. Mục tiêu: **≤ 6 tháng** có kết quả đủ mạnh để nộp conference rank B trở lên; **≤ 12 tháng** mở rộng thành journal Q1.

1. **Phân tích toàn bộ file** và phân loại (COMPLETED / PARTIAL / NOT STARTED / NEEDS VERIFICATION / TBD): research problem; research gap; RQ; objectives; methodology; code/model; biểu diễn ảnh lá & phân đoạn triệu chứng; biểu diễn chuỗi vi khí hậu; cross-attention fusion; severity grading; early-detection lead time; datasets (ghép ảnh–môi trường thật hay nhân tạo); baselines; experiments; metrics; tiến độ. Không giả định nội dung không có trong file.
2. **Feasibility check** (🟢/🟡/🔴, Evidence → Risk → Mitigation): research gap; novelty; algorithmic; model; dataset (có dữ liệu ảnh–vi khí hậu đo trên cùng cây/lô, có nhãn mức độ, có chuỗi thời gian?); simulation (replay, lỗi cảm biến, mô phỏng dịch tễ học); computational; baseline; real-time; experimental; conference ≤ 6 tháng; journal ≤ 12 tháng.
3. **Novelty-first analysis:** existing methods (image-only severity, fusion ảnh–môi trường, dự báo dịch bệnh theo thời tiết, image–metadata fusion); gap; proposed contribution; core novelty ở: representation mới cho vi khí hậu; kiến trúc fusion mới; loss mới; uncertainty/reliability-aware fusion; dự báo diễn tiến; xử lý cảm biến lỗi; benchmark chống leakage; hiệu quả tính toán. Kiểm tra literature; nếu novelty yếu thì điều chỉnh RQ/thuật toán trước khi triển khai lớn.
4. **3–5 RQ**, mỗi RQ ánh xạ RQ → Hypothesis → Algorithm/Model → Experiment → Metric → Expected Evidence → Paper Contribution.
5. **Kiến trúc:** dataset ghép thật / bán tổng hợp → biểu diễn ảnh lá (tile, mặt nạ triệu chứng) → biểu diễn vi khí hậu (chuỗi thô + đặc trưng dịch tễ học) → fusion có điều kiện + cổng tin cậy → heads chẩn đoán, severity, grade, dự báo → logic cảnh báo sớm → đánh giá trong replay simulator. Với từng module: input, output, công thức, kiến trúc, thuật toán, loss, huấn luyện, suy luận, độ phức tạp.
6. **Simulation-only:** dữ liệu công khai; sequence replay; mô phỏng lỗi cảm biến; benchmark bán tổng hợp từ mô hình nhiễm bệnh + thời tiết thật; GPU training/inference. Real-time đánh giá bằng latency, params, MACs.
7. **Dataset & simulation:** development / validation / test (chia theo lá/lô, cross-season); cross-dataset nếu khả thi; synthetic: đường diễn tiến bệnh, cặp ảnh–ngữ cảnh có tham số mức thông tin, lỗi cảm biến; ground truth: severity, grade, tác nhân, thời điểm vượt ngưỡng.
8. **Baselines:** image-only (phân loại/hồi quy, phân đoạn); weather-only (mô hình thời gian nhiệt, GBM); temporal image-only; fusion đơn giản (concat, late fusion); image–metadata fusion SOTA (FiLM, MetaBlock, cross-attention); prior xác suất. Mỗi baseline: method, paper, dataset, code, độ khó, metrics, hạn chế, vai trò; có backup.
9. **Computational feasibility:** VRAM, thời gian huấn luyện, latency, số run, GPU-giờ, dung lượng dữ liệu; pilot nhỏ trước khi chạy đầy đủ.
10. **Real-time:** `T_total = T_preproc + T_vision + T_context + T_fusion + T_decision`; tần số quyết định; nếu không đạt: giảm tile, FP16, pruning, quantization, cache đặc trưng. Kiểm tra ở Month 2–3.
11. **Algorithm development:** Baseline → Enhancement → v1 → Ablation → v2 → Optimization → Final; mỗi version có problem, change, expected improvement, experiment, success criteria.
12. **Model development:** architecture, I/O, representation, loss, training, validation, hyperparameters, augmentation (không làm sai diện tích triệu chứng), ablation, complexity, latency; mỗi thay đổi gắn hypothesis.
13. **Experiment framework:** baseline comparison; proposed method; ablation; sensitivity; robustness (lỗi cảm biến); generalization (cross-season, cross-genotype, đổi miền thời tiết); efficiency; real-time. Metrics: severity MAE, grade macro-F1 (đặc biệt Grade 1), pathogen F1, mIoU, forecast MAE@Δ, lead time, cảnh báo giả, context-shuffle Δ, AURC, ECE, params/MACs/latency.
14. **Backward planning** từ Q1 journal; task không tạo evidence → OPTIONAL hoặc loại bỏ.
15. **Roadmap 12 tháng** theo phase; **16. 25–26 biweekly sprints** (objective, research, algorithm/model, coding với module/function/I-O/deps/test, simulation, expected results, milestone, deliverables, risk & Plan B).
17. **Gates:** M1 Research & Novelty; M2–M3 Prototype (segmenter, severity, baseline, fusion, shuffle test); M3 Real-time; M4–M5 Conference Research; M5 Readiness; M6 Conference; M8 Journal Extension; M10 Journal Experiment; M12 Journal. Gate RED → điều chỉnh.
18. **Risk & contingency** (novelty yếu; không có dữ liệu ghép thật; ngữ cảnh không được dùng; hiệu ứng nhỏ; không hội tụ; baseline không tái lập; real-time; simulator kém; evidence yếu) + kill criteria.
19. **Critical path**, song song, bottleneck, buffer.
20. **Publication strategy:** venue và journal Q1 phù hợp (agri-informatics, ML ứng dụng, phenotyping); ranking, deadline, APC phải kiểm chứng.
21. **Final feasibility report** và kết luận dựa trên evidence.
22. **Final output:** `PhuongAnh_Planning_12_Month_Research_Roadmap.md` gồm 25 mục; lưu vào folder hiện tại.

**Nguyên tắc:** không lập kế hoạch phần cứng; toàn bộ validation bằng dữ liệu công khai và simulation; không bịa kết quả, paper, dataset, ranking, deadline; thiếu thông tin → TBD + assumption + cách kiểm chứng; hướng không khả thi → Plan B; **không ghép ảnh với dữ liệu môi trường không đo trên cùng cây mà không kiểm soát leakage**. Thứ tự ưu tiên: Research Gap → Algorithm/Model → Simulation → Experiment → Evidence → Conference → Extended Contribution → Q1 Journal.
