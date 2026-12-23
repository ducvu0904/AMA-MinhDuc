"""
agents/investor/prompts.py — tất cả prompt của InvestorAgent (InvestorBench / FinMem) nằm ở đây.

Prompt viết bằng tiếng Anh vì được gửi cho LLM. Chú thích viết bằng tiếng Việt.
Các mẫu dùng cú pháp str.format: chỗ {symbol} sẽ được thay bằng giá trị khi gọi, vd
    INVESTOR_DECISION_USER.format(symbol="TSLA", date="2026-09-01", ...)

Gồm:
    REFLECTION_SYSTEM            system prompt cho reflection ở warm-up (prompt quyết định dùng Appendix B, xem core/prompts.py)
    RISK_SEEKING, RISK_AVERSE    hai "nhân vật rủi ro" (self-adaptive risk character của paper),
                                 chọn theo momentum giá
    INVESTOR_DECISION_USER       prompt ra quyết định ở giai đoạn eval (KHÔNG có thông tin tương lai)
    INVESTOR_REFLECTION_USER     prompt reflection ở giai đoạn warm-up (CÓ thay đổi giá ngày kế tiếp; ngữ cảnh rút gọn)
    REFLECTION_FORMAT_REMINDER   nhắc lại định dạng khi LLM trả lời reflection sai định dạng
    NO_MEMORY_TEXT, NO_HISTORY_TEXT   câu thay thế khi chưa có ký ức / chưa có hành động nào
"""

# System prompt for warm-up reflections only. Decisions use the shared Appendix B prompt (core/prompts.py).
# It must not ask for a trading decision: during warm-up the outcome is already known.
REFLECTION_SYSTEM = """You are a financial analyst reviewing past trading days of a single stock. For each day you are given
the news, related memories and the price change that followed. Your job is to explain that price change and
to write down a lesson that can be reused later. You are not making a trading decision.

Always follow the output format requested by the user exactly. Do not invent memory IDs: only cite IDs
that appear in the text you were given."""

# Self-adaptive risk character, wording of InvestorBench (arXiv 2412.18174): momentum > 0 -> risk-seeking,
# otherwise risk-averse. Do not add trading advice here: it would push the model toward one action.
RISK_SEEKING = (
    "The recent price momentum is positive, so you are a risk-seeking investor."
)
RISK_AVERSE = (
    "The recent price momentum is not positive, so you are a risk-averse investor."
)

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

Recent daily closing prices (oldest first):
{price_lines}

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

INVESTOR_DECISION_USER = (
    _CONTEXT
    + """

Task: Decide today's trading action for {symbol}.
First explain your reasoning briefly (a few sentences). Then write the line
[Memory IDs]: <comma-separated IDs of the memories that influenced your decision most, or leave empty>
(cite only IDs shown above; do not invent IDs)
and finish your answer with exactly one final line in this format:
[Decision]: Buy / Sell / Hold"""
)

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

INVESTOR_REFLECTION_USER = (
    _WARMUP_CONTEXT
    + """

Training information: from {date} to the next trading day ({next_date}) the price of {symbol}
changed by {price_change}. The correct action on {date} would therefore have been {correct_action}.

Task: Explain why the price moved this way, using today's news and the memories above. Then state one
general lesson that would help future trading decisions for {symbol}.
Rules: write in the past tense; do not repeat the percentage (it is recorded separately); do not use the
words "hindsight" or "tomorrow"; prefer specific causes from today's news over repeating earlier lessons.
Answer with exactly these two lines:
[Reflection]: <the likely reasons for the price movement, then the general lesson>
[Memory IDs]: <comma-separated IDs of the memories that best explain the price movement, or leave empty>"""
)


REFLECTION_FORMAT_REMINDER = (
    "Your answer must contain exactly two lines: "
    '"[Reflection]: <your explanation and lesson>" and '
    '"[Memory IDs]: <comma-separated IDs, or empty>".'
)
