"""
agents/investor/agent.py — InvestorAgent (InvestorBench / FinMem): LLM agent có memory 3 lớp.

Khác VanillaAgent ở chỗ:
    1. Có memory 3 lớp (shallow / intermediate / deep) lưu tin tức và bài học (reflection), xem memory.py.
    2. Giai đoạn warm-up: agent được thấy giá ngày hôm sau, nhờ LLM giải thích vì sao giá đi như vậy
       (reflection) rồi lưu bài học vào lớp deep; ký ức được LLM trích dẫn được cộng điểm.
    3. Giai đoạn eval: mỗi ngày lấy ký ức liên quan, dựng prompt, hỏi LLM; sau khi biết kết quả thì
       thưởng ký ức đã giúp quyết định có lãi và lưu một reflection ngắn (không gọi LLM).
    4. "Nhân vật rủi ro" tự đổi theo momentum giá (risk-seeking khi giá đang lên, risk-averse khi không).

Hợp đồng chi tiết: SPEC_investor.md.
"""

import os
import pickle  # pickle: lưu / đọc một object python bất kỳ ra file nhị phân
import re  # re: biểu thức chính quy (regex) để tìm mẫu chữ trong câu trả lời của LLM

from core import llm_client
from core.base_agent import BaseAgent, ask_decision, format_price_lines, format_system
from agents.investor.embedder import make_embedder
from agents.investor.memory import LayeredMemory
from agents.investor.prompts import (
    INVESTOR_DECISION_USER,
    INVESTOR_REFLECTION_USER,
    NO_HISTORY_TEXT,
    NO_MEMORY_TEXT,
    REFLECTION_FORMAT_REMINDER,
    REFLECTION_SYSTEM,
    RISK_AVERSE,
    RISK_SEEKING,
)

LAYERS = ("shallow", "intermediate", "deep")
POSITION_OF = {
    "BUY": 1,
    "SELL": -1,
    "HOLD": 0,
}  # hành động -> vị thế (+1 long, -1 short, 0 flat)

# ---------------------------------------------------------------------------
# Regex bóc các dòng có thẻ trong câu trả lời của LLM. Đều không phân biệt hoa/thường (re.IGNORECASE).
#
# _MEMORY_IDS_RE khớp "[Memory IDs]: 3, 17", "**[Memory IDs]:** 3", "Memory ID: [3, 17]", ...
#     \[?\s*memory\s*ids?\s*\]?   chữ "memory id(s)", có thể có [ ] bao quanh
#     \**\s*[:：]\s*\**           dấu hai chấm, có thể có ** của markdown trước/sau
#     ([^\n]*)                    phần cần lấy: mọi thứ tới hết dòng
_MEMORY_IDS_RE = re.compile(
    r"\[?\s*memory\s*ids?\s*\]?\s*\**\s*[:：]\s*\**([^\n]*)", re.IGNORECASE
)
#
# _REFLECTION_RE khớp "[Reflection]: ..." ở bất kỳ đâu, hoặc "Reflection: ..." ở ĐẦU dòng
# (re.MULTILINE: dấu ^ khớp đầu mỗi dòng, không chỉ đầu chuỗi).
#     [ \t*#>-]*   cho phép khoảng trắng, **, #, >, - đứng trước chữ ở đầu dòng (markdown)
_REFLECTION_RE = re.compile(
    r"(?:\[\s*reflection\s*\]|^[ \t*#>-]*reflection)\s*\**\s*[:：]\s*\**",
    re.IGNORECASE | re.MULTILINE,
)
#
# _NEXT_TAG_RE tìm chỗ bắt đầu thẻ kế tiếp ([Memory IDs] hoặc [Decision]) để cắt phần reflection tại đó.
# Giống _REFLECTION_RE: có ngoặc vuông thì khớp ở bất kỳ đâu, không có ngoặc thì phải ở đầu dòng
# (để câu bình thường như "the decision: ..." trong reflection không bị cắt nhầm).
_NEXT_TAG_RE = re.compile(
    r"(?:\[\s*(?:memory\s*ids?|decision)\s*\]|^[ \t*#>-]*(?:memory\s*ids?|decision))"
    r"\s*\**\s*[:：]",
    re.IGNORECASE | re.MULTILINE,
)


def parse_memory_ids(text, allowed_ids):
    """
    Bóc danh sách ID ký ức từ dòng "[Memory IDs]: 3, 17" (lấy lần xuất hiện CUỐI cùng trong câu trả lời).

    Tham số:
        text:        câu trả lời của LLM (chuỗi).
        allowed_ids: các ID vừa đưa cho LLM trong prompt; ID nào không nằm trong đây bị bỏ (LLM bịa ra).

    Trả về list các số nguyên (int của python), không trùng lặp, giữ thứ tự xuất hiện.
    """
    matches = _MEMORY_IDS_RE.findall(
        text or ""
    )  # findall: list mọi phần khớp nhóm (...) trong regex
    if not matches:
        return []
    line = matches[-1]
    # Nếu thẻ [Decision] nằm cùng dòng thì cắt bỏ phần từ đó trở đi (để không lẫn số khác vào)
    line = re.split(r"\[?\s*decision", line, flags=re.IGNORECASE)[
        0
    ]  # re.split: tách chuỗi tại chỗ khớp mẫu
    # Bỏ phần trong ngoặc tròn, vd "(2026-06-01, news)", để số trong ngày tháng không bị đọc thành ID
    line = re.sub(r"\([^)]*\)", " ", line)  # re.sub: thay mọi chỗ khớp mẫu bằng " "
    line = re.sub(r"[\[\]*`]", " ", line)  # bỏ ngoặc vuông, dấu * (in đậm), dấu `
    allowed = {int(i) for i in allowed_ids}  # set để kiểm tra "x in allowed" nhanh
    ids = []
    # Tách theo dấu phẩy / chấm phẩy; mỗi mảnh CHỈ được chứa ID dạng "12", "ID 12", "#12" (có thể vài cái cách nhau
    # bằng dấu cách). Mảnh có chữ khác (vd "none", "top 1 relevant", "2026-06-01") bị bỏ cả mảnh.
    for piece in re.split(r"[,;]", line):
        piece = piece.strip().rstrip(".")
        # re.fullmatch: cả chuỗi phải khớp mẫu (không chỉ một phần)
        if not re.fullmatch(r"(?:(?:id\s*)?#?\d+\s*)+", piece, flags=re.IGNORECASE):
            continue
        for token in re.findall(r"\d+", piece):  # \d+ = một dãy chữ số liền nhau
            i = int(token)
            if i in allowed and i not in ids:
                ids.append(i)
    return ids


def parse_reflection(text):
    """
    Bóc nội dung sau thẻ "[Reflection]:" (chịu được ** in đậm, thiếu ngoặc vuông, khoảng trắng thừa).
    Phần reflection kết thúc ở thẻ [Memory IDs] / [Decision] kế tiếp, hoặc hết câu trả lời.

    Tham số:
        text: câu trả lời của LLM.

    Trả về chuỗi reflection (đã bỏ khoảng trắng và dấu * ở hai đầu), hoặc None nếu không tìm thấy / rỗng.
    """
    found = list(
        _REFLECTION_RE.finditer(text or "")
    )  # finditer: lần lượt từng chỗ khớp (có vị trí .end())
    for m in reversed(
        found
    ):  # ưu tiên lần xuất hiện cuối (model có thể nhắc lại định dạng ở đầu bài)
        rest = text[m.end() :]
        nxt = _NEXT_TAG_RE.search(
            rest
        )  # search: tìm chỗ khớp ĐẦU TIÊN, trả về None nếu không có
        body = rest[: nxt.start()] if nxt else rest
        body = body.strip().strip("*").strip()
        if body:
            return body
    return None


def short_rationale(raw, max_chars=300):
    """
    Rút gọn câu trả lời của LLM thành một câu lập luận ngắn để ghi vào memory:
    bỏ các dòng có thẻ [Memory IDs] / [Decision], gộp xuống dòng thành dấu cách, cắt còn max_chars ký tự.

    Tham số:
        raw:       câu trả lời (có thể đã cắt) của LLM.
        max_chars: độ dài tối đa.

    Trả về chuỗi.
    """
    lines = [
        ln
        for ln in (raw or "").splitlines()
        if ln.strip() and not _NEXT_TAG_RE.search(ln)
    ]
    text = " ".join(
        " ".join(lines).split()
    )  # split() rồi join: gộp mọi khoảng trắng liên tiếp thành 1 dấu cách
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "..."
    return text or "(no rationale given)"


class InvestorAgent(BaseAgent):
    """
    Agent có memory 3 lớp và reflection (InvestorBench / FinMem). Xem SPEC_investor.md.

    Thuộc tính chính:
        memory:        LayeredMemory (3 lớp shallow / intermediate / deep)
        history:       list dict {date, price, action} của các ngày gần nhất (tối đa decision_memory ngày)
        position:      +1 / -1 / 0 theo hành động gần nhất (BUY / SELL / HOLD)
        cum_return:    lợi nhuận tích luỹ của agent (cộng đơn giản, không phí), chỉ để đưa vào prompt
        _pending:      quyết định đang chờ kết quả {date, action, cited, rationale}
    """

    name = "InvestorAgent"
    uses_warmup = True

    def __init__(self, backbone_name, cfg):
        """
        Tạo agent.

        Tham số:
            backbone_name: tên backbone trong config.yaml.
            cfg:           dict config đầy đủ (đọc từ config.yaml); dùng các mục "investor" và "agent".
        """
        super().__init__(
            backbone_name, cfg
        )  # super(): gọi __init__ của lớp cha BaseAgent
        self.cfg = cfg
        inv = cfg["investor"]
        self.top_k = inv["top_k"]
        self.memory_text_chars = inv[
            "memory_text_chars"
        ]  # max characters of each memory in the prompt
        self.momentum_days = inv["momentum_days"]
        self.profiles = inv["profiles"]
        self.reward_amount = inv["memory"]["reward"]
        self.decision_memory = cfg["agent"]["decision_memory"]

        # .get(key): khoá không có trong config thì trả None (config cũ vẫn chạy được)
        embedder = make_embedder(
            inv["embedder"],
            query_instruction=inv.get("embedder_query_instruction"),
            device=inv.get("embedder_device"),
        )
        self.memory = LayeredMemory(embedder, inv["memory"], seed=inv["seed"])

        self.history = []
        self.position = 0
        self.cum_return = 0.0
        self._pending = None
        self.eval_started = False  # đã bước sang giai đoạn eval chưa (để xoá history của warm-up một lần)
        # Ngày cuối cùng đã xử lý xong và kết quả của ngày đó. Được lưu CÙNG memory trong một file,
        # nên khi chạy tiếp run_backtest biết chắc state đã gồm ngày nào (xem run_backtest.recover_last_record).
        self.last_date = None
        self.last_out = None

    # ------------------------------------------------------------------ các hàm phụ dựng prompt

    def _momentum(self, obs):
        """
        % thay đổi giá trong momentum_days ngày giao dịch, tính từ obs["history_price"].
        Giá gốc = giá đứng trước giá cuối momentum_days vị trí; nếu lịch sử không đủ dài thì lấy giá đầu tiên.

        Tham số:
            obs: observation của ngày (dùng history_price, price).

        Trả về số thực (vd 0.034 = +3.4%). Không tính được thì trả về 0.0.
        """
        prices = [float(p) for _, p in obs.get("history_price") or []]
        if not prices:
            return 0.0
        base_idx = max(
            len(prices) - 1 - self.momentum_days, 0
        )  # max(..., 0): không để chỉ số âm
        base, last = prices[base_idx], prices[-1]
        if base == 0:
            return 0.0
        return last / base - 1.0

    def _query_memory(self, obs, news_id=None):
        """
        Lấy ký ức liên quan tới ngày hôm nay: truy vấn = profile của mã + "\\n" + tin hôm nay.

        Tham số:
            obs:     observation của ngày.
            news_id: ID của ký ức chứa tin hôm nay (None nếu không có tin). Tin này đã nằm ở mục News của prompt
                     nên bị bỏ khỏi lớp shallow, ký ức có điểm kế tiếp được lấy thay vào.

        Trả về (memories, shown_ids):
            memories:  dict {layer: [ký ức, ...]} do LayeredMemory.query trả về
            shown_ids: list ID của mọi ký ức sẽ được đưa vào prompt (gồm cả news_id)
        """
        query_text = (
            self.profiles.get(obs["symbol"], obs["symbol"])
            + "\n"
            + (obs.get("news") or "")
        )
        # Ask for one extra memory per layer, drop today's news, then keep the best top_k
        found = self.memory.query(query_text, obs["date"], self.top_k + 1)
        memories = {
            layer: [m for m in found.get(layer, []) if m["id"] != news_id][: self.top_k]
            for layer in LAYERS
        }
        shown_ids = [int(m["id"]) for layer in LAYERS for m in memories[layer]]
        if news_id is not None:
            shown_ids.append(
                int(news_id)
            )  # today's news is shown with its ID, so it can be cited
        return memories, shown_ids

    def _format_layer(self, items):
        """
        Biến list ký ức của một lớp thành các dòng "[ID 12] (2026-06-01, news) text".
        Text bị gộp thành một dòng và cắt còn memory_text_chars ký tự (config.yaml).

        Tham số:
            items: list dict ký ức (có id, date, kind, text).

        Trả về chuỗi nhiều dòng (hoặc NO_MEMORY_TEXT nếu list rỗng).
        """
        if not items:
            return NO_MEMORY_TEXT
        lines = []
        for m in items:
            text = " ".join(
                str(m["text"]).split()
            )  # gộp xuống dòng / nhiều dấu cách thành một dấu cách
            if len(text) > self.memory_text_chars:
                text = text[: self.memory_text_chars].rstrip() + "..."
            # Hiện ngày TẠO (created), không phải ngày đã đặt lại khi lên lớp
            lines.append(
                f"  [ID {int(m['id'])}] ({m.get('created', m['date'])}, {m['kind']}) {text}"
            )
        return "\n".join(lines)

    def _context_fields(self, obs, memories, news_id=None):
        """
        Dựng các trường chung cho prompt quyết định và prompt reflection (KHÔNG dùng trường "future").

        Tham số:
            obs:      observation của ngày.
            memories: kết quả của _query_memory.
            news_id:  ID của ký ức chứa tin hôm nay (None nếu không có tin), gắn vào mục News để LLM trích dẫn được.

        Trả về (fields, momentum): fields là dict để đưa vào str.format, momentum là số thực.
        """
        momentum = self._momentum(obs)
        recent = self.history[-self.decision_memory :]  # [-n:] = n phần tử cuối
        if recent:
            history_text = "\n".join(
                f"  {h['date']}: price {h['price']:.2f}, action {h['action']}"
                for h in recent
            )
        else:
            history_text = NO_HISTORY_TEXT
        position_text = {1: "long (+1)", -1: "short (-1)", 0: "flat (0)"}[self.position]
        news = obs.get("news") or "No news available."
        if news_id is not None:
            news = f"[ID {int(news_id)}] {news}"
        fields = {
            "symbol": obs["symbol"],
            "profile": self.profiles.get(obs["symbol"], obs["symbol"]),
            "risk_character": RISK_SEEKING if momentum > 0 else RISK_AVERSE,
            "date": obs["date"],
            "price": f"{float(obs['price']):.2f}",
            "price_lines": format_price_lines(obs),
            "momentum_days": self.momentum_days,
            "momentum": f"{momentum:+.2%}",  # :+.2% = có dấu, nhân 100, 2 chữ số thập phân, vd +3.40%
            "decision_history": history_text,
            "cum_return": f"{self.cum_return:+.2%}",
            "position": position_text,
            "shallow": self._format_layer(memories.get("shallow", [])),
            "intermediate": self._format_layer(memories.get("intermediate", [])),
            "deep": self._format_layer(memories.get("deep", [])),
            "news": news,
        }
        return fields, momentum

    def _record(self, obs, action, realized_return):
        """
        Cập nhật history / position / cum_return sau một ngày.

        Tham số:
            obs:             observation của ngày (dùng date, price).
            action:          "BUY" / "SELL" / "HOLD".
            realized_return: lợi nhuận GIÁ t -> t+1, hoặc None nếu chưa biết (khi đó không cộng lợi nhuận).
        """
        self.history.append(
            {"date": obs["date"], "price": float(obs["price"]), "action": action}
        )
        self.history = self.history[
            -self.decision_memory :
        ]  # chỉ giữ số ngày cần cho prompt
        self.position = POSITION_OF.get(action, 0)
        if realized_return is not None:
            self.cum_return += self.position * float(realized_return)

    def _stats(self):
        """Số ký ức trong mỗi lớp, ép về int của python để json ghi được."""
        return {layer: int(n) for layer, n in self.memory.stats().items()}

    def _ask_reflection(self, messages):
        """
        Gọi LLM cho prompt reflection, thử lại tối đa self.retries lần nếu không có dòng "[Reflection]:"
        (mỗi lần thử lại: đưa câu trả lời sai vào hội thoại và nhắc lại định dạng, giống ask_decision).

        Tham số:
            messages: list tin nhắn (system + user).

        Trả về dict {"reflection" (chuỗi hoặc None), "raw", "parse_ok", "attempts",
                     "completion_tokens", "reasoning_chars"} (hai khoá cuối là tổng của mọi lần gọi).
        """
        no_think = " /no_think" if self.backbone.get("no_think") else ""
        msgs = list(messages)  # bản sao, để thêm tin nhắn mà không sửa list gốc
        if no_think:
            msgs[-1] = {
                **msgs[-1],
                "content": msgs[-1]["content"] + no_think,
            }  # {**d, k: v}: copy d rồi sửa k
        raw, tokens, reasoning = "", 0, 0
        for attempt in range(1, self.retries + 1):
            raw = llm_client.chat(
                msgs,
                model=self.backbone["model"],
                provider=self.backbone["provider"],
                temperature=self.temperature,
                reasoning_effort=self.backbone.get("reasoning_effort"),
            )
            tokens += llm_client.LAST_CALL.get("completion_tokens") or 0
            reasoning += llm_client.LAST_CALL.get("reasoning_chars") or 0
            reflection = parse_reflection(raw)
            if reflection:
                return {
                    "reflection": reflection,
                    "raw": raw,
                    "parse_ok": True,
                    "attempts": attempt,
                    "completion_tokens": int(tokens),
                    "reasoning_chars": int(reasoning),
                }
            msgs = msgs + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": REFLECTION_FORMAT_REMINDER + no_think},
            ]
        return {
            "reflection": None,
            "raw": raw,
            "parse_ok": False,
            "attempts": self.retries,
            "completion_tokens": int(tokens),
            "reasoning_chars": int(reasoning),
        }

    # ------------------------------------------------------------------ giao diện chính (BaseAgent)

    def warmup(self, obs):
        """
        Một ngày warm-up (xem _warmup_day), rồi ghi nhớ ngày này là ngày cuối đã xử lý xong.

        Tham số:
            obs: observation của ngày t (có "future").

        Trả về dict kết quả của _warmup_day.
        """
        info = self._warmup_day(obs)
        self.last_date, self.last_out = obs["date"], info
        return info

    def _warmup_day(self, obs):
        """
        Một ngày warm-up: lưu tin, nhờ LLM giải thích vì sao giá ngày kế tiếp đi như vậy (reflection),
        lưu reflection vào lớp deep, thưởng ký ức được trích dẫn, cập nhật history / position / cum_return.

        Tham số:
            obs: observation CÓ trường "future" = {"next_date", "next_price", "next_return"}.

        Trả về dict (ghi vào log, json được): {"action" (hướng đúng), "cited", "reflection" (300 ký tự đầu),
            "reflection_ok", "attempts", "momentum", "memory" (số ký ức mỗi lớp),
            "completion_tokens", "reasoning_chars"}.
        """
        date = obs["date"]
        # 1. Lưu tin hôm nay (nếu có) vào lớp shallow, rồi xoá ký ức đã quá cũ / quá kém quan trọng
        news_id = None
        if obs.get("n_articles", 0) > 0:
            news_id = self.memory.add(obs["news"], date, "shallow", "news")
        self.memory.step(date)

        future = obs.get("future") or {}
        next_return = future.get("next_return")
        if next_return is None:
            # Không biết giá ngày kế tiếp (không nên xảy ra ở warm-up): không có gì để học, đứng ngoài
            self._record(obs, "HOLD", None)
            return {
                "action": "HOLD",
                "cited": [],
                "reflection": "",
                "reflection_ok": False,
                "attempts": 0,
                "momentum": round(float(self._momentum(obs)), 6),
                "memory": self._stats(),
                "completion_tokens": 0,
                "reasoning_chars": 0,
            }
        next_return = float(next_return)

        # 2. Truy vấn memory; hướng đúng theo dấu của lợi nhuận ngày kế tiếp
        #    (repo InvestorBench bị ngược dấu ở đây; ta làm đúng: giá lên -> BUY)
        memories, shown_ids = self._query_memory(obs, news_id)
        correct = "BUY" if next_return > 0 else "SELL"

        # 3. Gọi LLM xin reflection
        fields, momentum = self._context_fields(obs, memories, news_id)
        user = INVESTOR_REFLECTION_USER.format(
            **fields,
            next_date=future.get("next_date", "next trading day"),
            price_change=f"{next_return:+.2%}",
            correct_action=correct.capitalize(),
        )
        messages = [
            {"role": "system", "content": REFLECTION_SYSTEM},
            {"role": "user", "content": user},
        ]
        out = self._ask_reflection(messages)

        reflection = out["reflection"]
        if not reflection:
            # LLM không trả đúng định dạng sau mọi lần thử: dùng phần đầu câu trả lời thô làm reflection
            reflection = short_rationale(out["raw"], max_chars=1000)
        cited = parse_memory_ids(out["raw"], shown_ids)

        # 4. Lưu reflection vào lớp deep và thưởng các ký ức được trích dẫn
        text = f"Lesson from {date} (next-day price change {next_return:+.2%}): {reflection}"
        self.memory.add(text, date, "deep", "reflection")
        if cited:
            self.memory.reward(cited, self.reward_amount, date)

        # 5. Cập nhật history / position / cum_return như thể đã chọn hướng đúng
        self._record(obs, correct, next_return)

        return {
            "action": correct,
            "cited": cited,
            "reflection": reflection[:300],
            "reflection_ok": bool(out["parse_ok"]),
            "attempts": int(out["attempts"]),
            "momentum": round(float(momentum), 6),
            "memory": self._stats(),
            "completion_tokens": out["completion_tokens"],
            "reasoning_chars": out["reasoning_chars"],
        }

    def decide(self, obs):
        """
        Ra quyết định cho ngày t ở giai đoạn eval (agent KHÔNG được thấy trường "future").

        Tham số:
            obs: observation của ngày t, không có "future".

        Trả về dict của ask_decision ({"action", "raw", "parse_ok", "attempts", "completion_tokens",
            "reasoning_chars"}) cộng thêm {"cited", "momentum", "memory"}.
        """
        assert "future" not in obs, (
            "Look-ahead leak: decide() received an observation with a 'future' field"
        )
        date = obs["date"]

        # 0. Ngày eval đầu tiên: xoá history / position / cum_return của warm-up. Ở warm-up agent luôn "chọn đúng"
        #    nên các con số này (vd lợi nhuận tích luỹ +200%) sẽ làm LLM hiểu sai; evaluate.py cũng bắt đầu từ flat.
        #    Memory (tin + reflection) thì giữ nguyên.
        if not self.eval_started:
            self.history, self.position, self.cum_return = [], 0, 0.0
            self.eval_started = True

        # 1. Lưu tin hôm nay, dọn memory, truy vấn, dựng prompt, hỏi LLM
        news_id = None
        if obs.get("n_articles", 0) > 0:
            news_id = self.memory.add(obs["news"], date, "shallow", "news")
        self.memory.step(date)
        memories, shown_ids = self._query_memory(obs, news_id)
        fields, momentum = self._context_fields(obs, memories, news_id)
        messages = [
            {"role": "system", "content": format_system(obs)},
            {"role": "user", "content": INVESTOR_DECISION_USER.format(**fields)},
        ]
        out = ask_decision(messages, self.backbone, self.temperature, self.retries)

        # 2. Bóc các ID ký ức LLM trích dẫn (chỉ giữ ID vừa đưa cho nó)
        cited = parse_memory_ids(out["raw"], shown_ids)

        # 3. Ghi nhớ quyết định để update() dùng khi biết kết quả
        self._pending = {
            "date": date,
            "action": out["action"],
            "cited": cited,
            "rationale": (out["raw"] or "")[:500],
        }

        result = {
            **out,
            "cited": cited,
            "momentum": round(float(momentum), 6),
            "memory": self._stats(),
        }
        self._pending["out"] = (
            result  # để update() ghi lại kết quả hoàn chỉnh của ngày này (dùng khi chạy tiếp)
        )
        return result

    def update(self, obs, action, realized_return):
        """
        Học từ kết quả của quyết định ngày t (gọi sau decide).

        Tham số:
            obs:             observation của ngày t (không có "future").
            action:          hành động đã chọn ("BUY" / "SELL" / "HOLD").
            realized_return: lợi nhuận GIÁ t -> t+1 (số thực), hoặc None ở ngày cuối (chưa biết kết quả).
        """
        date = obs["date"]
        pending = (
            self._pending
            if (self._pending and self._pending.get("date") == date)
            else None
        )
        cited = pending["cited"] if pending else []
        rationale = short_rationale(pending["rationale"] if pending else "")

        if realized_return is not None:
            realized_return = float(realized_return)
            agent_ret = POSITION_OF.get(action, 0) * realized_return
            # 2. Quyết định có lãi -> thưởng các ký ức đã được trích dẫn
            if agent_ret > 0 and cited:
                self.memory.reward(cited, self.reward_amount, date)
            # 3. Lưu một reflection ngắn vào lớp deep (không gọi LLM)
            text = (
                f"On {date} I chose {action} because: {rationale}. "
                f"Next-day price change: {realized_return:+.2%}, my return: {agent_ret:+.2%}."
            )
            self.memory.add(text, date, "deep", "reflection")

        # 4. Cập nhật history / position / cum_return (bỏ qua phần lợi nhuận nếu realized_return là None)
        self._record(obs, action, realized_return)
        self.last_date = date
        self.last_out = pending.get("out") if pending else {"action": action}
        self._pending = None

    def save_state(self, path):
        """
        Lưu toàn bộ trạng thái (memory, history, position, cum_return, _pending) ra file bằng pickle.

        Tham số:
            path: đường dẫn file .pkl; thư mục cha được tạo nếu chưa có.
        """
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(
                folder, exist_ok=True
            )  # exist_ok=True: thư mục đã có thì không báo lỗi
        state = {
            "memory": self.memory.state_dict(),
            "history": self.history,
            "position": self.position,
            "cum_return": self.cum_return,
            "_pending": self._pending,
            "eval_started": self.eval_started,
            "last_date": self.last_date,
            "last_out": self.last_out,
        }
        # Ghi ra file tạm rồi mới đổi tên: nếu bị ngắt giữa chừng thì file cũ vẫn nguyên vẹn
        tmp_path = path + ".tmp"
        with open(
            tmp_path, "wb"
        ) as f:  # "wb" = ghi nhị phân (pickle cần chế độ nhị phân)
            pickle.dump(
                state, f
            )  # pickle.dump: chuyển object thành bytes rồi ghi vào file
        os.replace(
            tmp_path, path
        )  # os.replace: đổi tên file, thay file cũ trong một bước (atomic)

    def load_state(self, path):
        """
        Đọc lại trạng thái đã lưu bằng save_state. Không làm gì nếu file không tồn tại.

        Tham số:
            path: đường dẫn file .pkl.
        """
        if not os.path.exists(path):
            return
        with open(path, "rb") as f:  # "rb" = đọc nhị phân
            state = pickle.load(f)  # pickle.load: đọc bytes từ file và dựng lại object
        self.memory.load_state_dict(state["memory"])
        self.history = state["history"]
        self.position = state["position"]
        self.cum_return = state["cum_return"]
        self._pending = state.get("_pending")
        self.eval_started = state.get(
            "eval_started", False
        )  # .get(key, mặc định): state cũ chưa có khoá này
        self.last_date = state.get("last_date")
        self.last_out = state.get("last_out")
