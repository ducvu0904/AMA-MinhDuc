"""
agents/trade/graph.py — trạng thái chung và thứ tự chạy 12 vai trò của TradeAgent trong một ngày.

Thay cho AgentState + GraphSetup + ConditionalLogic + Propagator của TradingAgents, viết bằng Python thuần:

    Market -> Sentiment -> News -> Fundamentals
    -> [Bull -> Bear] x max_debate_rounds -> Research Manager -> Trader
    -> [Risky -> Safe -> Neutral] x max_risk_rounds -> Risk Judge
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from agents.trade import roles
from agents.trade.roles import parse_trader_action

# Tên 12 vai trò theo thứ tự chạy; cũng là tham số `role` của ask()
ROLES = (
    "market",
    "sentiment",
    "news",
    "fundamentals",
    "bull",
    "bear",
    "research_manager",
    "trader",
    "risky",
    "safe",
    "neutral",
    "risk_judge",
)

# Năm vai trò có memory riêng
MEMORY_NAMES = ("bull", "bear", "trader", "research_manager", "risk_judge")

# __all__: những tên file này cung cấp cho nơi khác (parse_trader_action được viết ở roles.py)
__all__ = ["MEMORY_NAMES", "ROLES", "TradeState", "parse_trader_action", "run_graph"]


# @dataclass tự viết __init__ từ danh sách trường bên dưới: TradeState(obs, profile, history, position, embed)
@dataclass
class TradeState:
    """
    Mọi thứ của một ngày. Năm trường đầu là đầu vào, các trường còn lại được run_graph điền dần.
    Tạo một TradeState mới cho mỗi ngày.
    """

    obs: dict  # observation của AMA, KHÔNG có khoá "future"
    profile: str  # mô tả công ty, từ investor.profiles trong config
    history: list  # [{"date", "action"}], cũ trước mới sau
    position: int  # vị thế hiện tại: +1 / -1 / 0
    embed: Callable  # hàm: chuỗi -> vector 1 chiều

    market_report: str = ""
    sentiment_report: str = ""
    news_report: str = ""
    fundamentals_report: str = ""

    situation: str = ""  # 4 report nối lại, dùng để truy vấn và lưu memory
    situation_vector: object = None
    # Tên memory -> list {"date", "lesson", "similarity"}.
    # default_factory=dict: mỗi TradeState có một dict riêng, không dùng chung
    retrieved: dict = field(default_factory=dict)

    # Mỗi lượt nói có tiền tố tên người nói; last_* là lượt gần nhất của người đó
    debate_history: str = ""
    bull_history: str = ""
    bear_history: str = ""
    last_bull: str = ""
    last_bear: str = ""

    investment_plan: str = ""
    trader_plan: str = ""
    trader_action: str | None = None  # chỉ để ghi log

    risk_history: str = ""
    risky_history: str = ""
    safe_history: str = ""
    neutral_history: str = ""
    last_risky: str = ""
    last_safe: str = ""
    last_neutral: str = ""

    decision: dict = field(default_factory=dict)  # kết quả của ask_decision


def _retrieve(state, memories, k):
    """
    Nối 4 report thành tình huống, tính embedding MỘT lần, rồi truy vấn mỗi memory một lần.
    Tranh luận nhiều vòng vẫn dùng lại kết quả này.
    """
    state.situation = (
        f"{state.market_report}\n\n{state.sentiment_report}\n\n"
        f"{state.news_report}\n\n{state.fundamentals_report}"
    )
    state.situation_vector = state.embed(state.situation)
    state.retrieved = {
        name: memories[name].query(state.situation_vector, k) for name in MEMORY_NAMES
    }


def run_graph(state, view, memories, ask, decide, cfg):
    """
    Chạy đủ 12 vai trò cho một ngày.

    Tham số:
        state:    TradeState mới, chỉ có 5 trường đầu vào.
        view:     DataView đã observe(state.obs).
        memories: dict tên memory -> SituationMemory (đủ các tên trong MEMORY_NAMES). Chỉ đọc, không thêm bài học.
        ask:      hàm ask(role, system, user) -> str, dùng cho 11 vai trò đầu.
        decide:   hàm decide(system, user) -> dict của ask_decision, chỉ dùng cho Risk Judge.
        cfg:      mục "tradeagent" trong config.yaml.
    Trả về:
        chính state đó, đã được điền đủ.
    """
    assert "future" not in state.obs, "run_graph must not receive the future field"

    roles.market_analyst(state, view, ask, cfg)
    roles.sentiment_analyst(state, view, ask, cfg)
    roles.news_analyst(state, view, ask, cfg)
    roles.fundamentals_analyst(state, view, ask, cfg)

    _retrieve(state, memories, cfg["memory_top_k"])

    for _ in range(cfg["max_debate_rounds"]):
        roles.bull_researcher(state, view, ask, cfg)
        roles.bear_researcher(state, view, ask, cfg)
    roles.research_manager(state, view, ask, cfg)
    roles.trader(state, view, ask, cfg)

    for _ in range(cfg["max_risk_rounds"]):
        roles.risky_analyst(state, view, ask, cfg)
        roles.safe_analyst(state, view, ask, cfg)
        roles.neutral_analyst(state, view, ask, cfg)
    roles.risk_judge(state, view, decide, cfg)
    return state
