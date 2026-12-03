# data_mining_hk261

## Phương pháp

1. **Mô hình cơ sở.** Mỗi mô hình cho dự đoán out-of-fold trên 5 fold cố định của 2 494 bài train; dự đoán test là trung bình qua 5 fold.
   - TF-IDF, embedding đóng băng (SPECTER2, BGE, E5, Qwen3-Embedding) và các bộ phân loại cổ điển.
   - Fine-tune encoder (SPECTER2, SciBERT, SciNCL, DeBERTa-v3, RoBERTa, …) với head thứ bậc, có TAPT/DAPT, giảm trọng số mẫu nhiễu, paraphrase tiêu đề và pseudo-label.
   - LLM fine-tune bằng LoRA (Qwen3, Qwen2.5, Phi-4, OLMo-2, Granite-3.1, Falcon3) và LLM in-context.
   - Đặc trưng quan hệ: nhãn của láng giềng kNN và của tác giả, tài liệu tham khảo, cấu trúc kỷ yếu, luật kết hợp, lan truyền nhãn, mô hình đồ thị.
2. **Stacking hai tầng.** Đầu vào là cumulative logit (hoặc điểm) của mọi mô hình cơ sở cùng venue, năm, việc có abstract và số trích dẫn. Một hồi quy logistic ước lượng P(y > 1), một hồi quy logistic khác ước lượng phân phối nhãn khi y ≥ 2.
3. **Dựng danh sách.** Với E[gain] = Σ P(y = k)·(k − 1)/4, bài được chọn xếp theo E[gain] giảm dần, priority = 1 + 9·E[gain].
   - `iso`: chọn K bài có E[gain] cao nhất, K là số bài mà stack cơ sở cho E[gain] > 0.20 (371 bài).
   - `mix`: chọn bài có 0.75·E[gain] + 0.25·P(y > 1) > 0.31 (337 bài).

Stack cơ sở là hồi quy logistic đa lớp một tầng trên các mô hình cơ sở không nằm trong `EXTRA_KEYS`, dùng làm mốc so sánh và để chọn K.

Các bước TAPT/DAPT, paraphrase tiêu đề, trọng số ICLP theo phân phối test, pseudo-label, lan truyền nhãn, mô hình đồ thị và láng giềng theo thứ tự `id` có dùng đầu vào (không có nhãn) của 596 bài test. Nhãn test không được dùng ở bất kỳ bước nào.

## Đánh giá

- 596 bài train (không tính venue ICLP) được giữ riêng làm lockbox.
- Phần train còn lại chia đôi theo venue: nửa *tune* để chỉnh mô hình, nửa *confirm* để xác nhận.
- HM validation là trung bình trên 1 000 tập 298 bài lấy từ 1 318 bài confirm + lockbox, cùng tỉ lệ venue với test. CI90 của Δ lấy bằng bootstrap theo bài (200 lần × 100 tập).

| File | Số bài | HM validation | Δ so với stack cơ sở (CI90) | Public |
|---|---|---|---|---|
| Stack cơ sở, E[gain] > 0.20 | 371 | 0.6333 | – | – |
| `final_twostage_stack_iso` | 371 | 0.6425 | +0.0092 (+0.0010; +0.0147) | 0.66941 |
| `final_twostage_stack_mix_a0_25_t0_31` | 337 | 0.6418 | +0.0085 (+0.0010; +0.0169) | 0.67698 |

Độ lệch chuẩn của HM trên một tập 298 bài khoảng 0.018, nên chênh lệch Public giữa hai file (0.0076) nằm trong nhiễu của một tập.

## Chạy lại

Dữ liệu cuộc thi không có trong repo. Đặt dữ liệu trên Google Drive theo cấu trúc:

```
DATA_DIR/
├── train.csv
└── result/
    ├── public_test.csv
    └── private_test.csv
```

1. Mở `notebooks/pipeline.ipynb` trên Google Colab với GPU, sửa `DATA_DIR` ở cell 1 (mặc định `/content/drive/MyDrive/test_data`).
2. Chạy toàn bộ notebook. Kết quả nằm trong `DATA_DIR/runs/final/`:
   - `submissions/final_twostage_stack_iso_<thời gian>.csv`
   - `submissions/final_twostage_stack_mix_a0_25_t0_31_<thời gian>.csv`
   - `validation_<thời gian>.csv`

Ghi chú:

- Mọi mô hình được cache trong `DATA_DIR/runs/v1/cache/`, nên lần chạy sau chỉ tính phần còn thiếu.
- Mô hình cần nhiều VRAM hơn GPU hiện có sẽ bị bỏ qua (LLM 32B cần từ 85 GB). Bài nộp chạy trên RTX PRO 6000 96 GB.
- `MAILTO` và `S2_API_KEY` ở cell 1 là tùy chọn, dùng khi gọi API OpenAlex và Semantic Scholar.
- Nếu đặt hai file đã nộp vào `DATA_DIR/submitted/`, cell cuối in mức trùng khớp giữa file đã nộp và file vừa sinh.
