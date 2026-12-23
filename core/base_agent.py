"""
core/base_agent.py — khung chung cho MỌI agent.

Mọi agent (Vanilla, InvestorAgent, TradeAgent) đều kế thừa lớp BaseAgent và có cùng 2 hàm:
    decide(obs)               -> dict {"action": "BUY"/"SELL"/"HOLD", "raw": chữ LLM trả về, "parse_ok": True/False}
    update(obs, action, ret)  -> agent học từ kết quả (Vanilla không làm gì; InvestorAgent ghi vào memory)

Nhờ cùng "giao diện" (interface) này, run_backtest.py không cần biết bên trong agent là gì:
thay agent khác chỉ cần đổi tên class, không sửa vòng lặp backtest.

File này cũng có các hàm dùng chung:
    parse_decision    bóc "BUY"/"SELL"/"HOLD" từ chữ LLM trả về
    format_system     điền mã và giá vào system prompt chung (Appendix B)
    format_obs        biến observation thành đoạn chữ cho prompt (KHÔNG BAO GIỜ dùng trường "future")
    ask_decision      gọi LLM, parse, thử lại nếu sai định dạng (Table 2: retry 3 lần)
"""

import re

from core import llm_client
from core.prompts import DECISION_FORMAT_REMINDER, DECISION_SYSTEM, DECISION_USER

ACTIONS = ("BUY", "SELL", "HOLD")

# "[Decision]: Buy", but not a list of options such as "Buy / Sell / Hold" or "Buy, Sell or Hold".
# (?!...) = negative lookahead: reject the match if a separator and another action follow the first action.
_DECISION_RE = re.compile(
    r"\[?\s*decision\s*\]?\s*[:：]\s*\**\s*(buy|sell|hold)"
    r"(?![ \t*]*(?:[/,|;&]|\bor\b|\band\b)[ \t*]*(?:or\b|and\b)?[ \t*]*(?:buy|sell|hold)\b)",
    re.IGNORECASE,
)


def parse_decision(text):
    """
    Tìm dòng kiểu "[Decision]: Buy" trong câu trả lời (không phân biệt hoa/thường, có/không có ngoặc vuông,
    có/không có dấu ** in đậm). Lấy lần xuất hiện CUỐI, vì model có thể nhắc lại định dạng ở giữa bài.

    Bỏ qua dòng liệt kê nhiều lựa chọn ("Buy / Sell / Hold"): đó là model chép lại định dạng, không phải quyết định.

    Trả về "BUY", "SELL", "HOLD", hoặc None nếu không còn quyết định hợp lệ nào (ask_decision sẽ hỏi lại LLM).

    Mẫu regex giải thích:
        \\[?\\s*decision\\s*\\]?   chữ "decision", có thể có [ ] bao quanh
        \\s*[:：]\\s*             dấu hai chấm (cả dấu hai chấm kiểu châu Á)
        \\**\\s*                  có thể có ** của markdown
        (buy|sell|hold)          phần cần lấy
    """
    matches = _DECISION_RE.findall(text or "")
    return matches[-1].upper() if matches else None  # [-1] = phần tử cuối


def format_system(obs):
    """Fill the shared Appendix B system prompt with the symbol and price of this day."""
    return DECISION_SYSTEM.format(symbol=obs["symbol"], price=f"{obs['price']:.2f}")


def format_price_lines(obs):
    """Recent closing prices, one line per day (oldest first): "  2026-08-25: 340.12"."""
    return "\n".join(f"  {d}: {p:.2f}" for d, p in obs["history_price"])


def format_obs(obs):
    """
    Biến một observation thành phần nội dung của prompt (theo mẫu DECISION_USER).
    Chỉ đọc các trường được phép: symbol, date, price, history_price, news.
    KHÔNG đọc "future" -> agent không bao giờ thấy giá tương lai qua prompt này.
    """
    return DECISION_USER.format(
        symbol=obs["symbol"],
        date=obs["date"],
        price=f"{obs['price']:.2f}",
        price_lines=format_price_lines(obs),
        news=obs["news"] or "No news available.",
    )


def ask_decision(messages, backbone, temperature, retries, max_tokens=None):
    """
    Gọi LLM với messages, bóc quyết định. Nếu không bóc được thì nhắc lại định dạng và hỏi lại,
    tối đa `retries` lần (Table 2: retry times = 3). Hết lượt mà vẫn không được -> HOLD.

    Tham số:
        messages:    list tin nhắn (system + user) đã soạn sẵn.
        backbone:    dict cấu hình backbone trong config.yaml, vd {"provider": "ollama", "model": "...", "reasoning_effort": "none"}
        temperature: Table 2: 0.5
        retries:     Table 2: 3

    Trả về dict {"action", "raw", "parse_ok", "attempts", "completion_tokens", "reasoning_chars"}.
    Hai khoá cuối là tổng của mọi lần gọi trong ngày, để kiểm tra model có đang suy nghĩ ngầm không.

    max_tokens: giới hạn độ dài MỖI lần trả lời; None = không gửi giới hạn (Vanilla, InvestorAgent).
    Chỉ khi khác None, dict trả về có thêm khoá "truncated": True nếu có ít nhất một lần gọi chạm max_tokens
    (so số token của từng lần, không so tổng), kể cả khi vẫn đọc được quyết định.
    """
    msgs = list(
        messages
    )  # list(...) tạo bản sao, để thêm tin nhắn mà không sửa list gốc
    if backbone.get("no_think"):
        # Thêm "/no_think" vào cuối tin nhắn user cuối cùng (lệnh riêng của Qwen3)
        msgs[-1] = {
            **msgs[-1],
            "content": msgs[-1]["content"] + " /no_think",
        }  # {**d, k: v}: copy dict d rồi sửa khoá k

    raw = ""
    tokens, reasoning = 0, 0
    # Dict rỗng khi không có giới hạn, để kết quả của Vanilla và InvestorAgent giữ nguyên các khoá cũ
    limit_info = {} if max_tokens is None else {"truncated": False}
    for attempt in range(1, retries + 1):
        raw = llm_client.chat(
            msgs,
            model=backbone["model"],
            provider=backbone["provider"],
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=backbone.get("reasoning_effort"),
        )
        call_tokens = llm_client.LAST_CALL["completion_tokens"] or 0
        if max_tokens is not None and call_tokens >= max_tokens:
            limit_info["truncated"] = True
        tokens += call_tokens
        reasoning += llm_client.LAST_CALL["reasoning_chars"]
        action = parse_decision(raw)
        if action:
            return {
                "action": action,
                "raw": raw,
                "parse_ok": True,
                "attempts": attempt,
                "completion_tokens": tokens,
                "reasoning_chars": reasoning,
                **limit_info,
            }
        # Sai định dạng: đưa câu trả lời vừa rồi vào lịch sử và nhắc lại yêu cầu
        reminder = DECISION_FORMAT_REMINDER + (
            " /no_think" if backbone.get("no_think") else ""
        )
        msgs = msgs + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": reminder},
        ]
    return {
        "action": "HOLD",
        "raw": raw,
        "parse_ok": False,
        "attempts": retries,
        "completion_tokens": tokens,
        "reasoning_chars": reasoning,
        **limit_info,
    }


class BaseAgent:
    """
    Lớp cha của mọi agent. Agent con phải viết lại (override) hàm decide.

    Thuộc tính:
        name:          tên agent, dùng để đặt tên file kết quả
        backbone_name: tên backbone trong config.yaml, vd "qwen3-8b"
        backbone:      dict cấu hình của backbone đó
        temperature, retries: theo mục agent trong config.yaml (Table 2)
    """

    name = "Base"
    # Agent có học ở giai đoạn warm-up không. False (Vanilla): runner bỏ qua warm-up cho đỡ tốn thời gian.
    # True (InvestorAgent): runner gọi warmup(obs) cho mỗi ngày warm-up, obs CÓ trường "future".
    uses_warmup = False

    def __init__(self, backbone_name, cfg):
        self.backbone_name = backbone_name
        self.backbone = cfg["backbones"][backbone_name]
        self.temperature = cfg["agent"]["temperature"]
        self.retries = cfg["agent"]["retries"]

    def decide(self, obs):
        """Nhận observation của ngày t, trả về dict có khoá "action". Agent con phải tự viết hàm này."""
        raise NotImplementedError  # báo lỗi nếu agent con quên viết decide

    def update(self, obs, action, realized_return):
        """
        Gọi SAU khi biết kết quả của quyết định (lợi nhuận từ t tới t+1).
        Dùng được ở giai đoạn eval: lúc ra quyết định ngày t+1, agent đã biết lợi nhuận t -> t+1.
        Mặc định không làm gì. InvestorAgent sẽ viết lại hàm này để ghi vào memory.
        """
        pass

    def warmup(self, obs):
        """
        Một ngày warm-up. obs CÓ trường "future" (giá ngày giao dịch kế tiếp): agent được thấy kết quả để học.
        Trả về dict (sẽ được ghi vào log), hoặc None. Mặc định không làm gì.
        """
        return None

    def pop_trace(self):
        """
        Trả về dict ghi lại chi tiết ngày vừa chạy (runner ghi ra <out>/traces/) rồi xoá nó khỏi agent.
        Mặc định None = không có trace, runner không ghi gì. TradeAgent viết lại hàm này.
        """
        return None

    def save_state(self, path):
        """Lưu trạng thái agent (vd memory) ra file, để chạy tiếp được khi bị ngắt. Mặc định: không có gì để lưu."""
        pass

    def load_state(self, path):
        """Đọc lại trạng thái đã lưu bằng save_state. Mặc định: không làm gì."""
        pass
