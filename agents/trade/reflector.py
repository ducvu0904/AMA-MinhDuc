"""
agents/trade/reflector.py — viết bài học sau khi đã biết giá ngày giao dịch kế tiếp.

Thay cho Reflector của TradingAgents. Mỗi ngày có 5 lời gọi LLM, mỗi thành phần có memory một lời gọi:
bull, bear, trader, research_manager, risk_judge. File này chỉ viết bài học; TradeAgent (agent.py) lưu chúng
vào memory. Đây là phần DUY NHẤT của TradeAgent được dùng kết quả của ngày t -> t+1.
"""

from agents.trade.prompts import REFLECTION_SYSTEM, REFLECTION_USER

# Dùng thay câu trả lời của một vai trò khi LLM trả về rỗng ở mọi lần gọi
NO_REPORT_TEXT = "(no report available)"

# Hành động -> vị thế (+1 long, -1 short, 0 flat)
POSITION_OF = {"BUY": 1, "SELL": -1, "HOLD": 0}

# Tên memory -> tên thành phần ghi trong prompt (bản gốc quên đưa tên này vào prompt)
COMPONENTS = {
    "bull": "Bull Analyst",
    "bear": "Bear Analyst",
    "trader": "Trader",
    "research_manager": "Research Manager",
    "risk_judge": "Risk Judge",
}


def position_return(action, next_return):
    """
    Lợi nhuận của vị thế trong một ngày, chưa trừ phí = vị thế x % thay đổi giá.

    Tham số:
        action: "BUY" / "SELL" / "HOLD"; next_return: % thay đổi giá t -> t+1 (số thực, 0.01 = +1%).
    """
    # + 0.0: đổi số -0.0 (vd HOLD khi giá giảm: 0 x -0.02) thành 0.0, để prompt không ghi "-0.00%"
    return POSITION_OF[action] * next_return + 0.0


def reflect_all(state, action, next_return, ask, cfg):
    """
    Gọi LLM 5 lần để viết bài học cho 5 thành phần có memory.

    Tham số:
        state:       TradeState của ngày t sau khi run_graph chạy xong.
        action:      hành động cuối cùng của ngày t ("BUY" / "SELL" / "HOLD").
        next_return: % thay đổi giá t -> t+1 (số thực).
        ask:         hàm ask(role, system, user) -> str; trả "" khi LLM không trả lời.
        cfg:         mục "tradeagent" của config (dùng reflection_words).
    Trả về:
        dict {tên memory: bài học}, luôn đủ 5 khoá; bài học là "" nếu LLM không trả lời.
    """
    # Nội dung cần xét của từng thành phần
    texts = {
        "bull": state.bull_history,
        "bear": state.bear_history,
        "trader": state.trader_plan,
        "research_manager": state.investment_plan,
        # Risk Judge đi qua ask_decision nên câu trả lời có thể rỗng (các vai khác đã được thay từ trước)
        "risk_judge": state.decision["raw"] or NO_REPORT_TEXT,
    }
    system = REFLECTION_SYSTEM.format(
        symbol=state.obs["symbol"],
        date=state.obs["date"],
        reflection_words=cfg["reflection_words"],
    )
    lessons = {}
    for name, component in COMPONENTS.items():
        user = REFLECTION_USER.format(
            component=component,
            final_action=action,
            # :+.2% -> nhân 100, giữ 2 chữ số thập phân, luôn ghi dấu + hoặc -.
            # Phải có cả % thay đổi giá: khi HOLD, lợi nhuận của vị thế luôn bằng 0
            price_change=f"{next_return:+.2%}",
            position_return=f"{position_return(action, next_return):+.2%}",
            component_text=texts[name],
            market_report=state.market_report,
            sentiment_report=state.sentiment_report,
            news_report=state.news_report,
            fundamentals_report=state.fundamentals_report,
        )
        lessons[name] = ask(name, system, user)
    return lessons
