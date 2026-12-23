"""
agents/trade/roles.py — 12 vai trò của TradeAgent, mỗi vai trò một hàm.

Mọi hàm có cùng dạng fn(state, view, ask, cfg): đọc dữ liệu từ state/view, điền prompt, gọi LLM đúng một lần,
rồi ghi câu trả lời vào state (không trả về gì). Thứ tự gọi các hàm do graph.py quyết định.

    state: TradeState (graph.py), trạng thái chung của ngày đang chạy
    view:  DataView, giá + chỉ báo + tin mà agent đã nhận (chỉ 4 analyst dùng)
    ask:   hàm ask(role, system, user) -> str. Riêng Risk Judge nhận decide(system, user) -> dict
    cfg:   mục "tradeagent" trong config.yaml

File này không import graph.py (graph.py import file này), để tránh import vòng tròn.
"""

import re

from agents.trade import prompts as P
from core.base_agent import format_system

# Số ngày trong bảng giá và bảng chỉ báo của Market Analyst (plan 4.3)
TABLE_DAYS = 7


# ============================================================================
# HÀM PHỤ
# ============================================================================


def _context(state):
    """Hai chỗ trống của AMA_CONTEXT, có trong prompt của mọi vai trò: mã và ngày."""
    return {"symbol": state.obs["symbol"], "date": state.obs["date"]}


def _reports(state):
    """Bốn chỗ trống của phần 4 report, dùng cho Bull, Bear và ba vai risk."""
    return {
        "market_report": state.market_report,
        "sentiment_report": state.sentiment_report,
        "news_report": state.news_report,
        "fundamentals_report": state.fundamentals_report,
    }


def _lessons(state, name):
    """Phần bài học trong prompt, chỉ lấy từ memory mang tên `name`. Memory rỗng thì là ""."""
    return P.lessons_block(state.retrieved.get(name, []), name)


def _append(history, argument):
    """Nối thêm một lượt nói vào lịch sử, mỗi lượt một dòng mới; lượt đầu không có dòng trống phía trước."""
    return f"{history}\n{argument}" if history else argument


# ============================================================================
# BỐN ANALYST
# ============================================================================


def market_analyst(state, view, ask, cfg):
    """Market (Technical) Analyst: đọc bảng giá và bảng chỉ báo, ghi state.market_report."""
    # **dict: truyền từng cặp khoá/giá trị của dict thành tham số có tên
    system = P.MARKET_SYSTEM.format(**_context(state), report_words=cfg["report_words"])
    user = P.MARKET_USER.format(
        **_context(state),
        price_table=view.price_table(TABLE_DAYS),
        indicator_table=view.indicator_table(TABLE_DAYS),
    )
    state.market_report = ask("market", system, user)


def sentiment_analyst(state, view, ask, cfg):
    """Sentiment Analyst: suy ra tâm lý từ tin các ngày gần nhất, ghi state.sentiment_report."""
    system = P.SENTIMENT_SYSTEM.format(
        **_context(state), report_words=cfg["report_words"]
    )
    user = P.SENTIMENT_USER.format(
        **_context(state), news_block=view.news_block(cfg["news_days"])
    )
    state.sentiment_report = ask("sentiment", system, user)


def news_analyst(state, view, ask, cfg):
    """News Analyst: tin công ty và vĩ mô các ngày gần nhất, ghi state.news_report."""
    system = P.NEWS_SYSTEM.format(**_context(state), report_words=cfg["report_words"])
    user = P.NEWS_USER.format(
        **_context(state), news_block=view.news_block(cfg["news_days"])
    )
    state.news_report = ask("news", system, user)


def fundamentals_analyst(state, view, ask, cfg):
    """Fundamentals Analyst: profile công ty và sự kiện trong tin, ghi state.fundamentals_report."""
    system = P.FUNDAMENTALS_SYSTEM.format(
        **_context(state), report_words=cfg["report_words"]
    )
    user = P.FUNDAMENTALS_USER.format(
        **_context(state),
        profile=state.profile,
        news_block=view.news_block(cfg["news_days"]),
    )
    state.fundamentals_report = ask("fundamentals", system, user)


# ============================================================================
# BULL, BEAR, RESEARCH MANAGER, TRADER
# ============================================================================


def bull_researcher(state, view, ask, cfg):
    """Bull Researcher: một lượt lập luận mua, đáp lại lượt gần nhất của Bear."""
    system = P.BULL_SYSTEM.format(**_context(state), debate_words=cfg["debate_words"])
    user = P.BULL_USER.format(
        **_reports(state),
        debate_history=P.text_or_notice(state.debate_history),
        last_bear=P.text_or_notice(state.last_bear),
        lessons_block=_lessons(state, "bull"),
    )
    state.last_bull = f"Bull Analyst: {ask('bull', system, user)}"
    state.bull_history = _append(state.bull_history, state.last_bull)
    state.debate_history = _append(state.debate_history, state.last_bull)


def bear_researcher(state, view, ask, cfg):
    """Bear Researcher: một lượt lập luận bán, đáp lại lượt gần nhất của Bull."""
    system = P.BEAR_SYSTEM.format(**_context(state), debate_words=cfg["debate_words"])
    user = P.BEAR_USER.format(
        **_reports(state),
        debate_history=P.text_or_notice(state.debate_history),
        last_bull=P.text_or_notice(state.last_bull),
        lessons_block=_lessons(state, "bear"),
    )
    state.last_bear = f"Bear Analyst: {ask('bear', system, user)}"
    state.bear_history = _append(state.bear_history, state.last_bear)
    state.debate_history = _append(state.debate_history, state.last_bear)


def research_manager(state, view, ask, cfg):
    """Research Manager: chọn phe sau tranh luận, ghi state.investment_plan."""
    system = P.RESEARCH_MANAGER_SYSTEM.format(
        **_context(state), debate_words=cfg["debate_words"]
    )
    user = P.RESEARCH_MANAGER_USER.format(
        debate_history=P.text_or_notice(state.debate_history),
        lessons_block=_lessons(state, "research_manager"),
    )
    state.investment_plan = ask("research_manager", system, user)


def trader(state, view, ask, cfg):
    """Trader: biến investment_plan thành trader_plan. trader_action chỉ để ghi log, không phải quyết định."""
    system = P.TRADER_SYSTEM.format(
        **_context(state),
        debate_words=cfg["debate_words"],
        lessons_block=_lessons(state, "trader"),
    )
    user = P.TRADER_USER.format(
        symbol=state.obs["symbol"],
        investment_plan=state.investment_plan,
        trading_context=P.trading_context(state.obs, state.history, state.position),
    )
    state.trader_plan = ask("trader", system, user)
    state.trader_action = parse_trader_action(state.trader_plan)


# Cụm "FINAL TRANSACTION PROPOSAL" rồi tới một hành động. Ở giữa chỉ được có ký tự không phải chữ cái
# (dấu hai chấm, **, [ ], xuống dòng...) và có thể một chữ "is".
# (?![A-Za-z]) = sau hành động không được là chữ cái, để "Buying" không bị đọc thành BUY.
_PROPOSAL_RE = re.compile(
    r"final\s+transaction\s+proposal[^A-Za-z]*(?:is(?![A-Za-z])[^A-Za-z]*)?"
    r"(buy|sell|hold)(?![A-Za-z])",
    re.IGNORECASE,
)
_ACTION_RE = re.compile(r"(?<![A-Za-z])(buy|sell|hold)(?![A-Za-z])", re.IGNORECASE)
# Dòng chỉ gồm một hành động và các ký hiệu, vd "- **HOLD**"
_ACTION_ONLY_RE = re.compile(r"[^A-Za-z]*(?:buy|sell|hold)[^A-Za-z]*", re.IGNORECASE)


def parse_trader_action(text):
    """
    Đọc hành động ở dòng "FINAL TRANSACTION PROPOSAL: **X**" của Trader. Lấy dòng hợp lệ CUỐI cùng.

    Hành động phải đứng ngay sau cụm từ đó (cùng dòng hoặc dòng kế tiếp). Dòng có nhiều hành động khác nhau
    ("BUY/HOLD/SELL", hoặc liệt kê mỗi hành động một dòng) là model chép lại mẫu: bỏ qua, không đọc thành BUY.

    Trả về "BUY", "SELL", "HOLD", hoặc None nếu không có dòng nào hợp lệ.
    """
    text = text or ""
    result = None
    # finditer: duyệt mọi chỗ khớp từ đầu tới cuối; m.end() = vị trí ngay sau hành động
    for m in _PROPOSAL_RE.finditer(text):
        # partition cắt ở dấu xuống dòng đầu tiên: phần còn lại của dòng, và các dòng sau
        line, _, rest = text[m.end() :].partition("\n")
        others = _ACTION_RE.findall(line)
        # Dòng có chữ kế tiếp chỉ gồm một hành động -> đây là danh sách lựa chọn
        next_line = next((s for s in rest.splitlines() if s.strip()), "")
        if _ACTION_ONLY_RE.fullmatch(next_line):
            others += _ACTION_RE.findall(next_line)
        action = m.group(1).upper()
        if all(other.upper() == action for other in others):
            result = action
    return result


# ============================================================================
# RISKY, SAFE, NEUTRAL, RISK JUDGE
# ============================================================================


def risky_analyst(state, view, ask, cfg):
    """Risky Analyst: một lượt bảo vệ hướng mạo hiểm, đáp lại Safe và Neutral."""
    system = P.RISKY_SYSTEM.format(**_context(state), debate_words=cfg["debate_words"])
    user = P.RISKY_USER.format(
        **_reports(state),
        trader_plan=state.trader_plan,
        risk_history=P.text_or_notice(state.risk_history),
        last_safe=P.text_or_notice(state.last_safe),
        last_neutral=P.text_or_notice(state.last_neutral),
    )
    state.last_risky = f"Risky Analyst: {ask('risky', system, user)}"
    state.risky_history = _append(state.risky_history, state.last_risky)
    state.risk_history = _append(state.risk_history, state.last_risky)


def safe_analyst(state, view, ask, cfg):
    """Safe Analyst: một lượt bảo vệ hướng thận trọng, đáp lại Risky và Neutral."""
    system = P.SAFE_SYSTEM.format(**_context(state), debate_words=cfg["debate_words"])
    user = P.SAFE_USER.format(
        **_reports(state),
        trader_plan=state.trader_plan,
        risk_history=P.text_or_notice(state.risk_history),
        last_risky=P.text_or_notice(state.last_risky),
        last_neutral=P.text_or_notice(state.last_neutral),
    )
    state.last_safe = f"Safe Analyst: {ask('safe', system, user)}"
    state.safe_history = _append(state.safe_history, state.last_safe)
    state.risk_history = _append(state.risk_history, state.last_safe)


def neutral_analyst(state, view, ask, cfg):
    """Neutral Analyst: một lượt trung dung, đáp lại Risky và Safe."""
    system = P.NEUTRAL_SYSTEM.format(
        **_context(state), debate_words=cfg["debate_words"]
    )
    user = P.NEUTRAL_USER.format(
        **_reports(state),
        trader_plan=state.trader_plan,
        risk_history=P.text_or_notice(state.risk_history),
        last_risky=P.text_or_notice(state.last_risky),
        last_safe=P.text_or_notice(state.last_safe),
    )
    state.last_neutral = f"Neutral Analyst: {ask('neutral', system, user)}"
    state.neutral_history = _append(state.neutral_history, state.last_neutral)
    state.risk_history = _append(state.risk_history, state.last_neutral)


def risk_judge(state, view, decide, cfg):
    """
    Risk Judge: vai duy nhất ra quyết định được tính. System prompt là Appendix B, như InvestorAgent.
    Nhận decide(system, user) thay cho ask; state.decision là nguyên dict của ask_decision.
    """
    user = P.RISK_JUDGE_USER.format(
        **_context(state),
        debate_words=cfg["debate_words"],
        trader_plan=state.trader_plan,
        trading_context=P.trading_context(state.obs, state.history, state.position),
        risk_history=P.text_or_notice(state.risk_history),
        lessons_block=_lessons(state, "risk_judge"),
    )
    state.decision = decide(format_system(state.obs), user)
