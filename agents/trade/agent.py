"""
agents/trade/agent.py — TradeAgent: các vai trò của TradingAgents (commit a438acd) chạy trong khung AMA.

Mỗi ngày giao dịch:
    1. _run_day: gom giá và tin vào DataView, chạy 12 vai trò (graph.py) -> BUY / SELL / HOLD.
    2. _learn:   khi đã biết giá ngày kế tiếp, viết 5 bài học (reflector.py), lưu vào 5 memory,
                 rồi cập nhật các hành động gần nhất (history) và vị thế (position).

Warm-up và eval đi cùng một đường. Ở warm-up agent cũng ra quyết định khi CHƯA thấy tương lai, nên history và
position được giữ nguyên khi sang eval (khác InvestorAgent).

Thiết kế chi tiết: TradeAgent_plan.md, mục 4.
"""

import os
import pickle  # pickle: lưu / đọc một object python ra file nhị phân

from agents.investor.embedder import make_embedder
from agents.trade.data_view import DataView
from agents.trade.graph import MEMORY_NAMES, TradeState, run_graph
from agents.trade.memory import SituationMemory
from agents.trade.reflector import (
    NO_REPORT_TEXT,
    POSITION_OF,
    position_return,
    reflect_all,
)
from core import llm_client
from core.base_agent import BaseAgent, ask_decision


class Usage:
    """
    Sổ đếm lời gọi LLM. Mỗi ngày có hai sổ riêng: một cho 12 vai trò, một cho 5 reflection.

    Thuộc tính:
        llm_calls:       số lần gọi, tính cả các lần gọi lại.
        reasoning_chars: tổng độ dài phần suy nghĩ.
        tokens:          dict {vai trò: tổng số token sinh ra}.
        empty_roles:     các vai trò vẫn trả lời rỗng sau mọi lần gọi.
        truncated_roles: các vai trò có ít nhất một lần gọi chạm max_tokens (câu trả lời có thể bị cắt).
    """

    def __init__(self):
        """Tạo sổ đếm rỗng."""
        self.llm_calls = 0
        self.reasoning_chars = 0
        self.tokens = {}
        self.empty_roles = []
        self.truncated_roles = []

    def add(self, role, calls, tokens, reasoning_chars):
        """
        Cộng thêm một hoặc nhiều lời gọi của một vai trò.

        Tham số:
            role: tên vai trò; calls: số lời gọi; tokens, reasoning_chars: số đếm (None được tính là 0).
        """
        self.llm_calls += calls
        self.reasoning_chars += reasoning_chars or 0
        self.tokens[role] = self.tokens.get(role, 0) + (tokens or 0)


class TradeAgent(BaseAgent):
    """
    Agent nhiều vai trò theo TradingAgents.

    Thuộc tính chính:
        view:      DataView, giá và tin đã nhận từ đầu warm-up.
        memories:  dict {tên: SituationMemory}, 5 bộ nhớ bài học.
        history:   list dict {"date", "action"} của các ngày gần nhất (tối đa decision_memory ngày).
        position:  +1 / -1 / 0 theo hành động gần nhất.
        _pending:  ngày đã quyết định và đang chờ kết quả, dict {"state", "usage", "out"}; None khi không chờ gì.
        last_date, last_out: ngày cuối đã xử lý xong và dict kết quả của nó (xem run_backtest.recover_last_record).
    """

    name = "TradeAgent"
    uses_warmup = True

    def __init__(self, backbone_name, cfg):
        """
        Tạo agent.

        Tham số:
            backbone_name: tên backbone trong config.yaml, dùng cho cả 12 vai trò và reflection.
            cfg:           dict config đầy đủ; dùng các mục "agent", "tradeagent" và "investor" (profiles, embedder).
        """
        super().__init__(backbone_name, cfg)  # gọi __init__ của lớp cha BaseAgent
        self.trade_cfg = cfg["tradeagent"]
        self.profiles = cfg["investor"]["profiles"]
        self.decision_memory = cfg["agent"]["decision_memory"]
        self.embedder = make_embedder(
            cfg["investor"]["embedder"],
            device=cfg["investor"].get("embedder_device"),
            # 4 report nối lại dài hơn mức mặc định 1024 token
            max_seq_length=self.trade_cfg["embed_max_tokens"],
        )
        self.view = DataView()
        self.memories = {name: SituationMemory() for name in MEMORY_NAMES}
        self.history = []
        self.position = 0
        self._pending = None
        self._trace = None
        self.last_date = None
        self.last_out = None

    # ------------------------------------------------------------------ gọi LLM và embedding

    def _embed(self, text):
        """Vector 1 chiều của một đoạn văn. Dùng encode() (không instruction) cho cả lưu lẫn truy vấn."""
        # encode nhận list và trả ma trận (số đoạn, số chiều); [0] lấy hàng đầu tiên
        return self.embedder.encode([text])[0]

    def _ask(self, usage, role, system, user):
        """
        Hỏi LLM một câu bằng backbone của agent. Trả lời rỗng thì hỏi lại, tối đa self.retries lần.

        Tham số:
            usage:  Usage để ghi số lời gọi, token, vai trò bị rỗng hoặc bị cắt.
            role:   tên vai trò; system, user: nội dung prompt.
        Trả về:
            str: câu trả lời, hoặc "" nếu lần nào cũng rỗng.
        """
        if self.backbone.get("no_think"):
            user += " /no_think"  # lệnh tắt suy nghĩ của Qwen3, giống ask_decision
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        max_tokens = self.trade_cfg["max_tokens"]
        for _ in range(self.retries):
            text = llm_client.chat(
                messages,
                model=self.backbone["model"],
                provider=self.backbone["provider"],
                temperature=self.temperature,
                max_tokens=max_tokens,
                reasoning_effort=self.backbone.get("reasoning_effort"),
            )
            # LAST_CALL bị ghi đè ở lần gọi kế tiếp nên phải đọc ngay
            tokens = llm_client.LAST_CALL["completion_tokens"]
            usage.add(role, 1, tokens, llm_client.LAST_CALL["reasoning_chars"])
            truncated = max_tokens and tokens is not None and tokens >= max_tokens
            if truncated and role not in usage.truncated_roles:
                usage.truncated_roles.append(role)
            if text and text.strip():
                return text
        if role not in usage.empty_roles:
            usage.empty_roles.append(role)
        return ""

    def _decide(self, usage, system, user):
        """
        Hỏi quyết định cuối cùng của Risk Judge bằng ask_decision (dùng chung với các agent khác).

        Tham số:
            usage: Usage để ghi số lời gọi và token; system, user: nội dung prompt.
        Trả về:
            dict của ask_decision.
        """
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        out = ask_decision(
            messages,
            self.backbone,
            self.temperature,
            self.retries,
            max_tokens=self.trade_cfg["max_tokens"],
        )
        usage.add(
            "risk_judge",
            out["attempts"],
            out["completion_tokens"],
            out["reasoning_chars"],
        )
        if not (out["raw"] or "").strip():
            usage.empty_roles.append("risk_judge")
        # pop: lấy ra rồi xoá khoá, vì truncated_roles đã ghi điều này. Khoá chỉ có khi max_tokens khác None
        if out.pop("truncated", False):
            usage.truncated_roles.append("risk_judge")
        return out

    # ------------------------------------------------------------------ một ngày giao dịch

    def _run_day(self, obs):
        """
        Ra quyết định cho ngày t và ghi lại vào self._pending để _learn dùng.

        Tham số:
            obs: observation KHÔNG có trường "future".
        Trả về:
            dict của ask_decision, trong đó completion_tokens và reasoning_chars là tổng của 12 vai trò, cộng thêm
            "memory" và "extra". "memory" là số bài học có sẵn LÚC RA QUYẾT ĐỊNH, chưa gồm bài học của chính ngày này:
            nhờ vậy dict trả về từ decide() không cần sửa lại sau update(), và last_out giống hệt nó.
        """
        assert "future" not in obs, (
            "Look-ahead leak: the observation still has a 'future' field"
        )
        self.view.observe(obs)
        usage = Usage()
        state = TradeState(
            obs=obs,
            # Mã không có profile thì dùng tên mã, giống InvestorAgent
            profile=self.profiles.get(obs["symbol"], obs["symbol"]),
            history=list(self.history),
            position=self.position,
            embed=self._embed,
        )

        # Hai hàm nhỏ gắn sẵn sổ đếm của ngày này, đúng dạng run_graph cần
        def ask(role, system, user):
            return self._ask(usage, role, system, user) or NO_REPORT_TEXT

        def decide(system, user):
            return self._decide(usage, system, user)

        state = run_graph(state, self.view, self.memories, ask, decide, self.trade_cfg)
        # Bỏ hàm embedding: nó giữ cả model, không được lọt vào file state khi pickle
        state.embed = None

        out = {
            **state.decision,
            "completion_tokens": sum(usage.tokens.values()),
            "reasoning_chars": usage.reasoning_chars,
            "memory": {name: len(memory) for name, memory in self.memories.items()},
            "extra": {
                "trader_action": state.trader_action,
                "llm_calls": usage.llm_calls,
                "empty_roles": usage.empty_roles,
                "truncated_roles": usage.truncated_roles,
            },
        }
        self._pending = {"state": state, "usage": usage, "out": out}
        return out

    def _learn(self, obs, action, next_return):
        """
        Học từ kết quả của ngày t: viết và lưu bài học, cập nhật history và position, dựng trace.

        Tham số:
            obs:         observation của ngày t.
            action:      hành động đã chọn ("BUY" / "SELL" / "HOLD").
            next_return: % thay đổi giá t -> t+1, hoặc None nếu chưa biết (khi đó không có bài học nào).
        Trả về:
            dict {tên memory: bài học} của reflect_all; {} khi next_return là None.
        """
        date = obs["date"]
        pending = self._pending
        assert pending is not None and pending["state"].obs["date"] == date, (
            f"no pending decision for {date}"
        )
        state = pending["state"]

        usage = Usage()  # sổ riêng: token của reflection chỉ ghi vào trace
        lessons = {}
        if next_return is not None:
            next_return = float(next_return)

            def ask(role, system, user):
                return self._ask(usage, role, system, user)

            lessons = reflect_all(state, action, next_return, ask, self.trade_cfg)
            for name, lesson in lessons.items():
                if lesson:
                    # Dùng lại vector đã tính khi ra quyết định, không tính embedding lần hai
                    self.memories[name].add(state.situation_vector, lesson, date)

        self.history.append({"date": date, "action": action})
        self.history = self.history[-self.decision_memory :]  # chỉ giữ n ngày cuối
        self.position = POSITION_OF[action]
        self._trace = self._make_trace(pending, action, next_return, lessons, usage)
        self._pending = None
        return lessons

    def _make_trace(self, pending, action, next_return, lessons, reflection_usage):
        """
        Gom mọi thứ của một ngày thành dict chỉ gồm kiểu JSON ghi được.

        Tham số:
            pending: dict từ _run_day; action, next_return: hành động và % thay đổi giá (hoặc None);
            lessons: dict bài học ({} nếu chưa biết kết quả); reflection_usage: Usage của 5 reflection.
        """
        state, usage = pending["state"], pending["usage"]
        return {
            "date": state.obs["date"],
            "symbol": state.obs["symbol"],
            "action": action,
            "parse_ok": state.decision["parse_ok"],
            "price_change": next_return,
            "position_return": None
            if next_return is None
            else position_return(action, next_return),
            "reports": {
                "market": state.market_report,
                "sentiment": state.sentiment_report,
                "news": state.news_report,
                "fundamentals": state.fundamentals_report,
            },
            "investment_debate": state.debate_history,
            "investment_plan": state.investment_plan,
            "trader_plan": state.trader_plan,
            "trader_action": state.trader_action,
            "risk_debate": state.risk_history,
            "risk_judge": state.decision["raw"],
            "retrieved": {
                name: [{"date": h["date"], "similarity": h["similarity"]} for h in hits]
                for name, hits in state.retrieved.items()
            },
            "tokens": usage.tokens,
            "llm_calls": usage.llm_calls,
            "empty_roles": usage.empty_roles,
            "truncated_roles": usage.truncated_roles,
            "reflections": lessons,
            "reflection_tokens": reflection_usage.tokens,
            "reflection_reasoning_chars": reflection_usage.reasoning_chars,
            "reflection_llm_calls": reflection_usage.llm_calls,
            "reflection_empty": reflection_usage.empty_roles,
            "reflection_truncated": reflection_usage.truncated_roles,
        }

    # ------------------------------------------------------------------ giao diện chính (BaseAgent)

    def warmup(self, obs):
        """
        Một ngày warm-up: ra quyết định khi chưa thấy tương lai, rồi mới học từ kết quả thật.

        Tham số:
            obs: observation CÓ trường "future" = {"next_date", "next_price", "next_return"}.
        Trả về:
            dict như decide(), thêm "reflection_ok" (True nếu cả 5 bài học đều có nội dung).
            Ngày trước tradeagent.warmup_start: {"action": None, "skipped": True}, chỉ nhớ giá và tin, không gọi LLM.
        """
        date = obs["date"]
        # Bản sao không có "future": từ đây tới hết _run_day không có cách nào đọc được giá ngày mai
        visible = {k: v for k, v in obs.items() if k != "future"}

        # str(...): --set đọc bằng YAML nên giá trị có thể là datetime.date; str của nó là "YYYY-MM-DD"
        start = self.trade_cfg.get("warmup_start")
        if start is not None and date < str(start):
            self.view.observe(visible)
            out = {"action": None, "skipped": True}
        else:
            out = self._run_day(visible)
            next_return = (obs.get("future") or {}).get("next_return")
            lessons = self._learn(visible, out["action"], next_return)
            # all(...) của dict rỗng là True, nên phải kiểm tra đủ số bài học
            reflection_ok = len(lessons) == len(self.memories) and all(lessons.values())
            out = {**out, "reflection_ok": reflection_ok}
        self.last_date, self.last_out = date, out
        return out

    def decide(self, obs):
        """
        Ra quyết định cho ngày t ở giai đoạn eval.

        Tham số:
            obs: observation của ngày t, KHÔNG có "future" (có thì báo lỗi, xem assert trong _run_day).
        Trả về:
            dict của _run_day.
        """
        return self._run_day(obs)

    def update(self, obs, action, realized_return):
        """
        Học từ kết quả của quyết định ngày t (gọi sau decide của cùng ngày).

        Tham số:
            obs: observation của ngày t; action: hành động đã chọn;
            realized_return: % thay đổi giá t -> t+1, hoặc None ở ngày cuối (bỏ qua reflection).
        """
        out = self._pending["out"] if self._pending else None
        self._learn(obs, action, realized_return)
        self.last_date, self.last_out = obs["date"], out

    def pop_trace(self):
        """Trả về trace của ngày vừa học xong rồi xoá khỏi agent; None nếu không có (vd ngày bị bỏ qua)."""
        trace, self._trace = self._trace, None
        return trace

    def save_state(self, path):
        """
        Lưu toàn bộ trạng thái ra file bằng pickle.

        Tham số:
            path: đường dẫn file .pkl; thư mục cha được tạo nếu chưa có.
        """
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)  # exist_ok=True: đã có thì không báo lỗi
        state = {
            # str(...): giá trị có thể là chuỗi hoặc datetime.date, xem warmup()
            "warmup_start": str(self.trade_cfg.get("warmup_start")),
            "view": self.view.state_dict(),
            "memories": {name: m.state_dict() for name, m in self.memories.items()},
            "history": self.history,
            "position": self.position,
            "_pending": self._pending,
            "last_date": self.last_date,
            "last_out": self.last_out,
        }
        # Ghi ra file tạm rồi os.replace (đổi tên trong một bước): bị ngắt giữa chừng thì file cũ vẫn nguyên vẹn
        tmp_path = path + ".tmp"
        with open(tmp_path, "wb") as f:  # "wb" = ghi nhị phân
            pickle.dump(state, f)
        os.replace(tmp_path, path)

    def load_state(self, path):
        """
        Đọc lại trạng thái đã lưu bằng save_state. Không làm gì nếu file không tồn tại.

        Báo lỗi nếu warmup_start khác với lần chạy trước: các ngày đã bỏ qua không được chạy bù,
        nên chạy tiếp sẽ trộn hai kiểu warm-up mà log vẫn trông đầy đủ.

        Tham số:
            path: đường dẫn file .pkl.
        """
        if not os.path.exists(path):
            return
        with open(path, "rb") as f:  # "rb" = đọc nhị phân
            state = pickle.load(f)
        saved, current = state["warmup_start"], str(self.trade_cfg.get("warmup_start"))
        if saved != current:
            raise ValueError(
                f"tradeagent.warmup_start was {saved} in the saved run but is {current} now. "
                "Use the same value, or another --out folder."
            )
        self.view.load_state_dict(state["view"])
        for name, memory in self.memories.items():
            memory.load_state_dict(state["memories"][name])
        self.history = state["history"]
        self.position = state["position"]
        self._pending = state["_pending"]
        self.last_date = state["last_date"]
        self.last_out = state["last_out"]
