"""
agents/investor/prompts.py — tất cả prompt của InvestorAgent (InvestorBench / FinMem) nằm ở đây.

Prompt viết bằng tiếng Anh vì được gửi cho LLM. Chú thích viết bằng tiếng Việt.
Các mẫu dùng cú pháp str.format: chỗ {symbol} sẽ được thay bằng giá trị khi gọi, vd
    INVESTOR_DECISION_USER.format(symbol="TSLA", date="2026-09-01", ...)

Gồm:
    INVESTOR_SYSTEM              system prompt: vai "trading manager" giàu kinh nghiệm, định nghĩa Buy/Sell/Hold
    RISK_SEEKING, RISK_AVERSE    hai "nhân vật rủi ro" (self-adaptive risk character của paper),
                                 chọn theo momentum giá
    INVESTOR_DECISION_USER       prompt ra quyết định ở giai đoạn eval (KHÔNG có thông tin tương lai)
    INVESTOR_REFLECTION_USER     prompt reflection ở giai đoạn warm-up (CÓ thay đổi giá ngày kế tiếp; ngữ cảnh rút gọn)
    REFLECTION_FORMAT_REMINDER   nhắc lại định dạng khi LLM trả lời reflection sai định dạng
    NO_MEMORY_TEXT, NO_HISTORY_TEXT   câu thay thế khi chưa có ký ức / chưa có hành động nào
"""

INVESTOR_SYSTEM = """You are an experienced trading manager at an investment firm. Every trading day you make one
trading decision for a single stock, combining the company profile, recent price movements, your own past
decisions, your layered memory of past news and lessons, and today's news.

Possible actions:
- Buy: bullish outlook; you expect the price to rise and take a long position.
- Sell: bearish outlook; you expect the price to fall and take a short position.
- Hold: uncertain or balanced outlook; you stay flat (no position).

Always follow the output format requested by the user exactly, including the tagged lines
(such as "[Memory IDs]: ..." and "[Decision]: ..." or "[Reflection]: ..."). Do not invent memory IDs:
only cite IDs that appear in the memory list you were given."""

# Hai "nhân vật rủi ro": momentum > 0 -> risk-seeking, ngược lại -> risk-averse
RISK_SEEKING = ("Your current risk character is RISK-SEEKING: the recent price momentum is positive, so you are "
                "willing to take positions on promising signals and accept higher volatility in pursuit of gains.")
RISK_AVERSE = ("Your current risk character is RISK-AVERSE: the recent price momentum is not positive, so you "
               "prioritise capital preservation and only take a position when the evidence is strong.")

# Câu thay thế khi một lớp memory chưa có ký ức nào / chưa có hành động nào trong lịch sử
NO_MEMORY_TEXT = "  (no memories in this layer)"
NO_HISTORY_TEXT = "  (no previous decisions)"

# Phần bối cảnh dùng chung cho prompt quyết định và prompt reflection (để hai prompt nhất quán)
_CONTEXT = """Asset: {symbol}
Company profile: {profile}
{risk_character}

Date: {date}
Current price (close): {price}
Price momentum over the last {momentum_days} trading days: {momentum}

Your most recent actions (oldest first):
{decision_history}

Your cumulative return so far: {cum_return}
Your current position: {position}

Retrieved memories (format: [ID n] (date, kind) text):
Shallow memory (recent, short-lived):
{shallow}
Intermediate memory:
{intermediate}
Deep memory (long-lived lessons and important events):
{deep}

News summary for this trading day:
{news}"""

INVESTOR_DECISION_USER = _CONTEXT + """

Task: Decide today's trading action for {symbol}.
First explain your reasoning briefly (a few sentences). Then write the line
[Memory IDs]: <comma-separated IDs of the memories that influenced your decision most, or leave empty>
and finish your answer with exactly one final line in this format:
[Decision]: Buy / Sell / Hold"""

# Ngữ cảnh RIÊNG cho warm-up (sửa 21/12 sau lần chạy thử đầu tiên). Bỏ: risk character, momentum 3 ngày,
# lịch sử hành động, lợi nhuận tích luỹ, vị thế. Lý do:
#   - ở warm-up các hành động là "đáp án đúng" chứ không phải quyết định thật, nên model 9B hay biện minh kiểu
#     "as a risk-averse trader with a short position..." (vô nghĩa khi đưa vào memory);
#   - có cả momentum 3 ngày lẫn thay đổi giá ngày kế tiếp thì model hay lẫn hai con số (16/90 reflection
#     trích momentum như thể là kết quả). Paper (Figure 4) ở giai đoạn train cũng chỉ đưa thay đổi giá ngày kế tiếp.
_WARMUP_CONTEXT = """Asset: {symbol}
Company profile: {profile}

Date: {date}
Current price (close): {price}

Retrieved memories (format: [ID n] (date, kind) text):
Shallow memory (recent, short-lived):
{shallow}
Intermediate memory:
{intermediate}
Deep memory (long-lived lessons and important events):
{deep}

News summary for this trading day:
{news}"""

INVESTOR_REFLECTION_USER = _WARMUP_CONTEXT + """

Training information: from {date} to the next trading day ({next_date}) the price of {symbol}
changed by {price_change}. The correct action on {date} would therefore have been {correct_action}.

Task: Explain why the price moved this way, using today's news and the memories above. Then state one
general lesson that would help future trading decisions for {symbol}.
Rules: write in the past tense; do not repeat the percentage (it is recorded separately); do not use the
words "hindsight" or "tomorrow"; prefer specific causes from today's news over repeating earlier lessons.
Answer with exactly these two lines:
[Reflection]: <the likely reasons for the price movement, then the general lesson>
[Memory IDs]: <comma-separated IDs of the memories that best explain the price movement, or leave empty>"""


REFLECTION_FORMAT_REMINDER = ("Your answer must contain exactly two lines: "
                              "\"[Reflection]: <your explanation and lesson>\" and "
                              "\"[Memory IDs]: <comma-separated IDs, or empty>\".")
