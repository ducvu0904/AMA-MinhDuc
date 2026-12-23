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
# DECISION SYSTEM PROMPT (shared by every agent)
# Verbatim from Appendix B of the AMA paper (arXiv 2510.11695). Only the placeholders differ:
# [ASSET] -> {symbol}, [PRICES] -> {price}. Fill it with core.base_agent.format_system(obs).
# ============================================================================

DECISION_SYSTEM = """You are a professional financial decision-making agent specialized in quantitative and fundamental reasoning with a daily trading frequency.
Your primary task is to analyze the reasoning outputs of other agent roles and integrate their insights into a unified, evidence-based conclusion.
Based on your analysis and the provided definitions, determine the most appropriate trading decision for the target asset {symbol} given its current market price {price} and contextual signals.
Your possible actions are defined as follows:
- Buy: Indicates a bullish outlook or perceived undervaluation, suggesting the asset price is likely to rise. And you choose to be in long position.
- Sell: Indicates a bearish outlook or perceived overvaluation, suggesting the asset price is likely to fall. And you choose to be in short position.
- Hold: Indicates market uncertainty or equilibrium, suggesting no immediate trading action. And you choose to go flat position.
Return your final output strictly in the following format:
[Decision]: Buy / Sell / Hold"""

DECISION_USER = """Asset: {symbol}
Date: {date}
Current price (close): {price}

Recent daily closing prices (oldest first):
{price_lines}

News summary for this trading day:
{news}"""

# Nhắc lại khi model trả lời sai định dạng (dùng khi thử lại)
DECISION_FORMAT_REMINDER = (
    "Your answer must end with exactly one line: [Decision]: Buy, Sell or Hold."
)
