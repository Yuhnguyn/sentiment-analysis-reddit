# 📊 Reddit Financial Sentiment Analysis: VADER vs. RoBERTa

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![NLP](https://img.shields.io/badge/NLP-Transformers-orange.svg)
![Sentiment Analysis](https://img.shields.io/badge/Sentiment-Analysis-brightgreen.svg)

## 📌 Tổng quan Dự án (Project Overview)
Dự án này là một hệ thống phân tích cảm xúc (Sentiment Analysis) chuyên sâu trên dữ liệu mạng xã hội Reddit, tập trung vào các chủ đề tài chính và đầu tư. Dự án giải quyết thách thức lớn trong NLP: **Đánh giá và phân loại ngôn ngữ mạng xã hội (slang, sarcasm)**. 

Bằng cách so sánh giữa mô hình dựa trên từ điển truyền thống (**VADER**) và mô hình Deep Learning tiên tiến sinh ra cho mạng xã hội (**Twitter-RoBERTa**), hệ thống chấm điểm cảm xúc (Positive, Negative, Neutral) của hàng ngàn bình luận và tìm ra mối tương quan giữa **cảm xúc đám đông** và **mức độ tương tác** (Upvote/Engagement).

---

## 🎯 Mục tiêu Dự án (Key Objectives)
*   **Khai thác dữ liệu:** Tiền xử lý tập dữ liệu lớn hơn 50,000 bình luận từ Reddit, làm sạch văn bản nhiễu.
*   **Thử nghiệm và So sánh Mô hình NLP:** Đánh giá hiệu năng giữa `NLTK VADER` (từ điển), `FinBERT` (chuyên ngành tài chính) và `Twitter-RoBERTa` (mạng xã hội).
*   **Phân tích Tương quan:** Trực quan hóa mối liên hệ giữa điểm tin cậy cảm xúc (sentiment confidence) và số điểm tương tác (Reddit Score).
*   **Phân tích Xu hướng:** Theo dõi sự thay đổi cảm xúc của cộng đồng đầu tư theo chuỗi thời gian (time-series).

---

## 🛠 Công nghệ & Kỹ năng áp dụng (Tech Stack & Skills)
*   **Ngôn ngữ lập trình:** Python
*   **Xử lý Ngôn ngữ Tự nhiên (NLP):**
    *   `HuggingFace Transformers` (Pipeline, Twitter-RoBERTa)
    *   `NLTK` (VADER SentimentIntensityAnalyzer)
*   **Xử lý Dữ liệu lớn (Data Manipulation):** `Pandas`, `NumPy`, `Regex`
*   **Trực quan hóa Dữ liệu (Data Visualization):** `Matplotlib`, `Seaborn`, `WordCloud`
*   **Tính toán hiệu năng cao:** Tích hợp tăng tốc phần cứng (`PyTorch` hỗ trợ GPU/MPS cho máy Mac/NVIDIA).

---

## 📂 Cấu trúc Repository (Repository Structure)
```bash
├── data/
│   ├── reddit_500posts_full_comments_merged.csv      # Dữ liệu RAW ban đầu
│   ├── reddit_sentiment_analysis_results.csv         # Dữ liệu sau khi qua model NLP
├── scripts/
│   ├── sentiment_analysis.py  # Luồng Data Pipeline & Inference chính
│   ├── visualization.py       # Script sinh biểu đồ trực quan
│   ├── model_comparison.py    # Script chứng minh lựa chọn RoBERTa thay vì FinBERT
├── results/                   # Thư mục chứa các biểu đồ đầu ra (Wordcloud, Scatter plots...)
└── README.md
```

---

## 🚀 Kết quả nổi bật (Key Findings & Visualizations)

### 1. Phân phối và Xu hướng Cảm xúc (Sentiment Distribution & Trends)
Hệ thống xử lý RoBERTa cho thấy tổng quan cảm xúc của Reddit về thị trường tài chính, cũng như xu hướng thay đổi mỗi ngày. Sự phân bổ thường nghiêng về những bình luận tiêu cực vào những ngày thị trường biến động mạnh.

![Sentiment Distribution](results/sentiment_distribution.png)  
*Phân khối cảm xúc từ mô hình Twitter-RoBERTa.*

![Sentiment Trend](results/sentiment_over_time.png)  
*Xu hướng cảm xúc của nhà đầu tư theo chỉ báo Thời gian (Time-series Analysis).*

### 2. Đám mây Từ vựng (Word Clouds)
Phân tích chiết xuất được những "từ khóa" đặc trưng mà cộng đồng thường sử dụng khi ở trạng thái tích cực (Bullish) và tiêu cực (Bearish).

**Tích cực (Positive Word Cloud):**
![Positive Word Cloud](results/wordcloud_positive.png)

**Tiêu cực (Negative Word Cloud):**
![Negative Word Cloud](results/wordcloud_negative.png)

### 3. Tương quan giữa Cảm xúc và Tương tác (Engagement Analysis)
Biểu đồ phân tán (Scatter Plot) cho thấy các bình luận có mức độ **Tiêu cực cực đoan** hoặc **Tích cực cực đoan** (điểm confidence score cao) thường thu hút khối lượng tương tác (Upvote Score) lớn và đột biến hơn so với các bình luận trung lập.

![Engagement vs Sentiment](results/engagement_vs_sentiment.png)  
*Mối tương quan giữa Điểm tin cậy Cảm xúc (RoBERTa) và lượt Upvotes (log scale).*

### 4. Sự ưu việt của Twitter-RoBERTa so với FinBERT và VADER
Qua kiểm thử trong `model_comparison.py`, FinBERT (được train trên báo cáo tài chính) thường xuyên phân loại nhầm các câu cảm thán, tiếng lóng của Reddit thành "Trung lập" (Neutral). Trong khi đó, **Twitter-RoBERTa** nắm bắt rất chính xác sắc thái mỉa mai, thiên vị hoặc hưng phấn của các Redditor trên môi trường mạng phi chính thống. VADER thường cho phân phối dải hẹp và không "nhạy" với ngữ cảnh bằng RoBERTa.

![VADER vs RoBERTa](results/vader_vs_roberta.png)  
*Điểm VADER Compound khi so đối chiếu cùng Nhãn phân loại của RoBERTa.*

---

## ⚙️ Hướng dẫn Cài đặt và Chạy dự án (How to run)

1. **Clone repository:**
   ```bash
   git clone https://github.com/your-username/reddit-sentiment-analysis.git
   cd reddit-sentiment-analysis
   ```

2. **Cài đặt thư viện (Install Requirements):**
   ```bash
   pip install pandas numpy nltk transformers torch torchvision torchaudio seaborn matplotlib wordcloud tqdm
   ```

3. **Chạy luồng phân tích Data Pipeline:**
   ```bash
   python scripts/sentiment_analysis.py
   ```
   *Quá trình này sẽ tự động chạy suy luận NLP.*

4. **Tạo biểu đồ trực quan hóa:**
   ```bash
   python scripts/visualization.py
   ```

---
*Phát triển bởi Huy Nguyen.*
