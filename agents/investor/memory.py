"""
agents/investor/memory.py — memory 3 lớp (shallow / intermediate / deep) của InvestorAgent.

Theo Appendix A của paper InvestorBench (KHÔNG theo repo). Mỗi ký ức (event) có:
    id (int tăng dần), text, kind ("news" | "reflection"), layer, date (ngày tạo hoặc ngày reset gần nhất),
    value (importance gốc, cộng dồn phần thưởng), embedding (vector chuẩn hoá L2), access (số lần được thưởng).

Khi truy vấn ở ngày D, với δ = số ngày LỊCH từ `date` của event tới D:
    recency    = exp(-δ / Q[layer])
    relevancy  = cosine(embedding event, embedding truy vấn)  = tích vô hướng (vì đã chuẩn hoá)
    importance = value * alpha[layer] ** δ
    score      = recency + relevancy + min(importance / 100, 1.0)
Lấy top k theo score trong TỪNG lớp.

Ví dụ dùng:
    mem = LayeredMemory(make_embedder("hashing"), cfg["investor"]["memory"], seed=0)
    i = mem.add("Tesla deliveries beat estimates", "2026-06-01", "shallow", "news")
    hits = mem.query("Tesla deliveries", "2026-06-03", k=5)   # {"shallow": [...], "intermediate": [], "deep": []}
"""

import datetime

import numpy as np


def _days_between(start, end):
    """
    Số ngày LỊCH từ ngày start tới ngày end (không âm).

    Tham số:
        start, end: chuỗi "YYYY-MM-DD".
    Trả về:
        int >= 0. Nếu end trước start (không nên xảy ra) thì trả về 0.
    """
    # datetime.date.fromisoformat("2026-06-01"): đọc chuỗi ngày thành đối tượng date
    # (date - date) ra timedelta; .days là số ngày
    delta = (datetime.date.fromisoformat(end) - datetime.date.fromisoformat(start)).days
    return max(0, delta)


class LayeredMemory:
    """
    Memory 3 lớp. Lưu event trong một dict {id: event} và embedding trong một dict {id: vector}.

    Hàm chính: add, query, reward, step, stats, state_dict, load_state_dict.
    """

    LAYERS = ("shallow", "intermediate", "deep")
    # Lớp kế tiếp khi lên lớp; deep là lớp sâu nhất nên không có trong dict này
    NEXT_LAYER = {"shallow": "intermediate", "intermediate": "deep"}

    def __init__(self, embedder, params, seed=0):
        """
        Tham số:
            embedder: đối tượng có encode(list[str]) -> np.ndarray (n, dim) đã chuẩn hoá L2 (xem embedder.py).
            params: dict = cfg["investor"]["memory"] (Q, alpha, init_values, init_probs, promote, purge, ...).
            seed: hạt giống ngẫu nhiên cho việc chọn importance khởi tạo (để chạy lại ra y hệt).
        """
        self.embedder = embedder
        self.Q = {layer: float(params["Q"][layer]) for layer in self.LAYERS}
        self.alpha = {layer: float(params["alpha"][layer]) for layer in self.LAYERS}
        self.init_values = [float(v) for v in params["init_values"]]
        self.init_probs = {layer: [float(p) for p in params["init_probs"][layer]] for layer in self.LAYERS}
        # Ngưỡng lên lớp (chỉ có cho shallow và intermediate): SỐ LẦN được thưởng ở lớp hiện tại.
        # (Trước đây so importance với ngưỡng; bỏ vì khi đó việc lên lớp phụ thuộc giá trị khởi tạo ngẫu nhiên.)
        self.promote = {layer: int(v) for layer, v in params.get("promote", {}).items()}
        self.purge_recency = float(params["purge"]["recency"])
        self.purge_importance = float(params["purge"]["importance"])

        self.seed = seed
        # np.random.default_rng(seed): bộ sinh số ngẫu nhiên kiểu mới của numpy, cùng seed -> cùng dãy số
        self.rng = np.random.default_rng(seed)
        self.next_id = 0           # id cho event tiếp theo
        self.events = {}           # {id: {"id", "text", "kind", "layer", "date", "value", "access"}}
        self.embeddings = {}       # {id: np.ndarray (dim,)}

    # ------------------------------------------------------------------ các phép tính điểm

    def _recency(self, layer, delta):
        """
        Tính recency = exp(-δ / Q[layer]).

        Tham số:
            layer: tên lớp.
            delta: số ngày (int hoặc np.ndarray).
        Trả về:
            float hoặc np.ndarray cùng shape với delta.
        """
        # np.exp: hàm e mũ x, chạy được trên cả mảng
        return np.exp(-np.asarray(delta, dtype=np.float64) / self.Q[layer])

    def _importance(self, layer, value, delta):
        """
        Tính importance = value * alpha[layer] ** δ.

        Tham số:
            layer: tên lớp.
            value: importance gốc (float hoặc np.ndarray).
            delta: số ngày (int hoặc np.ndarray).
        Trả về:
            float hoặc np.ndarray.
        """
        # np.power(a, b): a mũ b, chạy được trên cả mảng
        return np.asarray(value, dtype=np.float64) * np.power(self.alpha[layer], np.asarray(delta, dtype=np.float64))

    def _check_layer(self, layer):
        """
        Báo lỗi nếu tên lớp không hợp lệ.

        Tham số:
            layer: chuỗi cần kiểm tra.
        Trả về:
            không có (raise ValueError nếu sai).
        """
        if layer not in self.LAYERS:
            raise ValueError(f"Unknown memory layer '{layer}', expected one of {self.LAYERS}")

    # ------------------------------------------------------------------ API

    def add(self, text, date, layer, kind):
        """
        Thêm một ký ức mới.

        Tham số:
            text: nội dung ký ức (tin tức hoặc reflection).
            date: ngày tạo "YYYY-MM-DD".
            layer: "shallow" | "intermediate" | "deep".
            kind: "news" | "reflection".
        Trả về:
            id (int) của ký ức vừa thêm.
        """
        self._check_layer(layer)
        # self.rng.choice(a, p=...): chọn ngẫu nhiên 1 phần tử của a theo xác suất p
        value = float(self.rng.choice(self.init_values, p=self.init_probs[layer]))
        # encode trả về ma trận (1, dim) -> lấy hàng đầu [0]
        vector = np.asarray(self.embedder.encode([text])[0], dtype=np.float32)

        event_id = self.next_id
        self.next_id += 1
        self.events[event_id] = {
            "id": event_id,
            "text": text,
            "kind": kind,
            "layer": layer,
            "date": date,        # ngày dùng để tính recency/importance (đặt lại khi lên lớp)
            "created": date,     # ngày tạo thật, chỉ để hiển thị trong prompt (không bao giờ đổi)
            "value": value,
            "access": 0,         # tổng số lần được thưởng
            "hits": 0,           # số lần được thưởng ở LỚP HIỆN TẠI (về 0 khi lên lớp)
        }
        self.embeddings[event_id] = vector
        return event_id

    def query(self, query_text, date, k):
        """
        Lấy tối đa k ký ức có score cao nhất trong TỪNG lớp.

        Tham số:
            query_text: câu truy vấn (vd profile công ty + tin hôm nay).
            date: ngày truy vấn "YYYY-MM-DD" (để tính δ).
            k: số ký ức tối đa mỗi lớp.
        Trả về:
            dict {layer: [ {id, text, kind, layer, date, score, recency, relevancy, importance}, ... ]},
            mỗi list giảm dần theo score (list rỗng nếu lớp không có ký ức).
        """
        result = {layer: [] for layer in self.LAYERS}
        if not self.events or k <= 0:
            return result

        # Câu truy vấn dùng encode_query nếu embedder có (để thêm instruction); không có thì dùng encode
        encode_query = getattr(self.embedder, "encode_query", self.embedder.encode)
        query_vector = np.asarray(encode_query([query_text])[0], dtype=np.float32)
        for layer in self.LAYERS:
            # Lấy các id thuộc lớp này, sắp tăng dần để thứ tự khi hoà điểm luôn cố định
            ids = sorted(i for i, e in self.events.items() if e["layer"] == layer)
            if not ids:
                continue
            # np.stack: ghép các vector (dim,) thành ma trận (n, dim)
            matrix = np.stack([self.embeddings[i] for i in ids])
            deltas = np.array([_days_between(self.events[i]["date"], date) for i in ids], dtype=np.float64)
            values = np.array([self.events[i]["value"] for i in ids], dtype=np.float64)

            recency = self._recency(layer, deltas)
            # matrix @ query_vector: nhân ma trận với vector = tích vô hướng của từng hàng với truy vấn
            relevancy = (matrix @ query_vector).astype(np.float64)
            importance = self._importance(layer, values, deltas)
            # np.minimum(x, 1.0): lấy min từng phần tử, đưa importance/100 về tối đa 1
            score = recency + relevancy + np.minimum(importance / 100.0, 1.0)

            # np.argsort(-score, kind="stable"): chỉ số sắp theo score giảm dần; "stable" giữ thứ tự id khi hoà
            order = np.argsort(-score, kind="stable")[:k]
            for j in order:
                event = self.events[ids[j]]
                result[layer].append({
                    "id": event["id"],
                    "text": event["text"],
                    "kind": event["kind"],
                    "layer": event["layer"],
                    "date": event["date"],
                    "created": event.get("created", event["date"]),
                    "score": round(float(score[j]), 4),
                    "recency": round(float(recency[j]), 4),
                    "relevancy": round(float(relevancy[j]), 4),
                    "importance": round(float(importance[j]), 4),
                })
        return result

    def reward(self, ids, amount, date):
        """
        Thưởng các ký ức được trích dẫn: value += amount, access += 1, hits += 1, rồi kiểm tra lên lớp.

        Lên lớp: nếu số lần được thưởng ở lớp hiện tại (hits) >= promote[layer] thì chuyển
        shallow -> intermediate hoặc intermediate -> deep (mỗi lần thưởng lên tối đa 1 lớp),
        đặt lại date = ngày thưởng (recency về 1, importance = value) và hits = 0. deep không lên lớp nữa.

        Tham số:
            ids: list id (int, hoặc chuỗi số như "12"); id không tồn tại / không đọc được thì bỏ qua.
                 Id lặp lại chỉ được thưởng một lần.
            amount: số điểm cộng vào value.
            date: ngày thưởng "YYYY-MM-DD".
        Trả về:
            không có.
        """
        seen = set()
        for raw_id in ids:
            try:
                event_id = int(raw_id)
            except (TypeError, ValueError):
                continue  # không phải số -> bỏ qua
            if event_id in seen or event_id not in self.events:
                continue
            seen.add(event_id)

            event = self.events[event_id]
            event["value"] = float(event["value"]) + float(amount)
            event["access"] += 1
            event["hits"] = event.get("hits", 0) + 1   # .get(..., 0): state cũ chưa có khoá "hits"

            layer = event["layer"]
            if layer in self.NEXT_LAYER and layer in self.promote:
                if event["hits"] >= self.promote[layer]:
                    event["layer"] = self.NEXT_LAYER[layer]
                    event["date"] = date
                    event["hits"] = 0

    def step(self, date):
        """
        Dọn memory ở ngày `date`: xoá event có recency < purge.recency hoặc importance < purge.importance.

        Tham số:
            date: ngày hiện tại "YYYY-MM-DD".
        Trả về:
            số event bị xoá (int).
        """
        to_remove = []
        for event_id, event in self.events.items():
            layer = event["layer"]
            delta = _days_between(event["date"], date)
            recency = float(self._recency(layer, delta))
            importance = float(self._importance(layer, event["value"], delta))
            if recency < self.purge_recency or importance < self.purge_importance:
                to_remove.append(event_id)
        for event_id in to_remove:
            del self.events[event_id]
            del self.embeddings[event_id]
        return len(to_remove)

    def stats(self):
        """
        Đếm số ký ức trong mỗi lớp.

        Trả về:
            dict {layer: số event}, vd {"shallow": 12, "intermediate": 3, "deep": 40}.
        """
        counts = {layer: 0 for layer in self.LAYERS}
        for event in self.events.values():
            counts[event["layer"]] += 1
        return counts

    def __len__(self):
        """
        Tổng số ký ức (mọi lớp), để dùng len(memory).

        Trả về:
            int.
        """
        return len(self.events)

    # ------------------------------------------------------------------ lưu / đọc trạng thái

    def state_dict(self):
        """
        Xuất toàn bộ trạng thái thành dict chỉ gồm kiểu Python cơ bản + mảng numpy (pickle được).

        Trả về:
            dict {
                "seed": int, "next_id": int,
                "rng_state": dict trạng thái bộ sinh ngẫu nhiên (để chạy tiếp ra đúng dãy số cũ),
                "events": list các dict event (sắp theo id, không có embedding),
                "embeddings": np.ndarray (n, dim) — hàng thứ i là embedding của events[i],
            }
        """
        ids = sorted(self.events)
        events = [dict(self.events[i]) for i in ids]  # dict(...): copy nông để caller sửa không ảnh hưởng memory
        if ids:
            embeddings = np.stack([self.embeddings[i] for i in ids]).astype(np.float32)
        else:
            embeddings = np.zeros((0, 0), dtype=np.float32)
        return {
            "seed": self.seed,
            "next_id": self.next_id,
            # rng.bit_generator.state: dict mô tả trạng thái bên trong bộ sinh số ngẫu nhiên
            "rng_state": self.rng.bit_generator.state,
            "events": events,
            "embeddings": embeddings,
        }

    def load_state_dict(self, d):
        """
        Nạp lại trạng thái từ dict do state_dict() tạo ra (ghi đè trạng thái hiện tại).

        Tham số:
            d: dict từ state_dict().
        Trả về:
            không có.
        """
        if len(d["events"]) != len(d["embeddings"]):
            raise ValueError("Memory state is corrupted: number of events and embeddings differ")
        self.seed = d.get("seed", self.seed)
        self.next_id = int(d["next_id"])
        self.rng = np.random.default_rng(self.seed)
        # Gán lại trạng thái để các lần chọn ngẫu nhiên tiếp theo giống hệt như chưa từng dừng
        self.rng.bit_generator.state = d["rng_state"]
        self.events = {}
        self.embeddings = {}
        for event, vector in zip(d["events"], d["embeddings"]):
            event = dict(event)
            self.events[int(event["id"])] = event
            self.embeddings[int(event["id"])] = np.asarray(vector, dtype=np.float32)
