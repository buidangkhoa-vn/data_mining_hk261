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

## Cấu trúc source code

```
.
├── notebooks/
│   └── pipeline.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

Toàn bộ pipeline nằm trong `notebooks/pipeline.ipynb`, chạy tuần tự từ trên xuống:

| Cell | Nội dung |
|---|---|
| 1 | Cấu hình: `DATA_DIR`, danh sách mô hình fine-tune, siêu tham số |
| 2–5 | Cài đặt thư viện, đọc dữ liệu, chia fold, hàm tính HM và các tập kiểm định, luật dựng danh sách |
| 6–8 | Bổ sung metadata (OpenAlex, Semantic Scholar), danh sách tài liệu tham khảo, nơi lưu dự đoán của mô hình cơ sở |
| 9–19 | TF-IDF, embedding đóng băng, TAPT/DAPT, trọng số ICLP, cờ chất lượng dữ liệu, chủ đề, paraphrase tiêu đề, prompt có láng giềng, hàm hỗ trợ ensemble |
| 20–25 | Fine-tune encoder và LLM, kNN trong không gian fine-tune, bagging, cross-encoder theo cặp, pseudo-label, LLM in-context |
| 26–34 | Láng giềng và tác giả, tài liệu tham khảo và embedding của chúng, thứ tự `id`, cấu trúc kỷ yếu, hồ sơ người đọc, luật kết hợp, đồ thị đồng tác giả, lan truyền nhãn, bộ phân loại cổ điển, mô hình đồ thị |
| 35 | Stacking hai tầng, ghi 2 file nộp và bảng validation |

## Cách chạy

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
