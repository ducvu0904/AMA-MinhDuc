"""
core/prompts.py — tất cả prompt của project nằm ở đây, để report trích từ đúng một nơi.

Các prompt dùng cú pháp str.format: chỗ {symbol} sẽ được thay bằng giá trị khi gọi
    SUMMARY_PROMPT.format(symbol="TSLA", date="2026-06-01", articles_text="...")

LƯU Ý về prompt tóm tắt:
    Đây là bản tôi viết lại theo đúng các yêu cầu của prompt tóm tắt trong Appendix A của paper AMA
    (chỉ dùng bài được cung cấp, không thêm thông tin ngoài, không nêu giá hay dự đoán,
    không nhắc số thứ tự bài; nêu diễn biến chính, chủ đề nổi bật và tâm lý thị trường).
    Muốn bám sát paper tuyệt đối thì chép nguyên văn prompt trong Appendix A vào SUMMARY_PROMPT,
    giữ nguyên tên các chỗ {symbol}, {date}, {articles_text}.
"""

SUMMARY_SYSTEM = "You are a financial news analyst. Use only the provided articles and stay objective."

SUMMARY_PROMPT = """Task: Summarize the news articles about {symbol} published for the trading day {date}.

Rules:
- Use only the articles below. Do not add outside information.
- Do not mention stock prices and do not make forecasts.
- Focus on the events, the context and the sentiment expressed in the articles.
- Do not refer to article numbers.

Articles:
{articles_text}

Write one coherent paragraph (at most 250 words) that:
(1) summarizes the key developments for {symbol},
(2) identifies the main themes or narratives,
(3) describes the overall market sentiment reflected in the articles."""


SENTIMENT_SYSTEM = "You are a sentiment classifier. Answer with a single word."

SENTIMENT_PROMPT = """Here is a news summary about {symbol}:

{summary}

Classify the overall sentiment of this summary toward {symbol}.
Answer with exactly one word: bullish, bearish, or neutral."""


NO_NEWS_SUMMARY = "No relevant news about {symbol} was published for this trading day."


# ============================================================================
# PROMPT RA QUYẾT ĐỊNH (dùng chung cho các agent)
# Bản tôi viết theo tinh thần prompt ở Appendix B của paper AMA: định nghĩa Buy / Sell / Hold
# và bắt dòng cuối có dạng "[Decision]: Buy / Sell / Hold".
# Muốn bám sát paper tuyệt đối thì chép nguyên văn Appendix B vào DECISION_SYSTEM.
# ============================================================================

DECISION_SYSTEM = """You are a professional financial trading agent that makes one trading decision per day,
using both quantitative reasoning (price history) and fundamental reasoning (news).

Possible actions:
- Buy: bullish outlook; you expect the price to rise and take a long position.
- Sell: bearish outlook; you expect the price to fall and take a short position.
- Hold: uncertain or balanced outlook; you stay flat (no position).

Briefly explain your reasoning, then end your answer with exactly one line in this format:
[Decision]: Buy / Sell / Hold"""

DECISION_USER = """Asset: {symbol}
Date: {date}
Current price (close): {price}

Recent daily closing prices (oldest first):
{price_lines}

News summary for this trading day:
{news}"""

# Nhắc lại khi model trả lời sai định dạng (dùng khi thử lại)
DECISION_FORMAT_REMINDER = "Your answer must end with exactly one line: [Decision]: Buy, Sell or Hold."