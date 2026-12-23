"""
agents/trade/memory.py — memory của TradeAgent: nhớ bài học theo tình huống giống nhau.

Thay cho FinancialSituationMemory của TradingAgents (bản gốc dùng chromadb + embedding của OpenAI).
TradeAgent tạo 5 bộ nhớ riêng: bull, bear, trader, research_manager, risk_judge.

Mỗi mục gồm: vector của tình huống (4 report nối lại), bài học (lesson) và ngày rút ra bài học.
Khi truy vấn, mục nào có vector giống tình huống hôm nay nhất (cosine lớn nhất) được lấy ra trước.
Không có suy giảm theo thời gian, không chia lớp, không xoá (đúng bản gốc).

File này không tự tính embedding: TradeAgent tính một lần mỗi ngày rồi đưa vector vào add() và query().

Ví dụ dùng:
    mem = SituationMemory()
    mem.add(vector, "Do not short right before earnings.", "2026-06-01")
    mem.query(vector, k=2)   # [{"date": "2026-06-01", "lesson": "Do not ...", "similarity": 1.0}]
"""

import numpy as np


def _unit_vector(vector):
    """
    Chép vector thành mảng float64 mới và chuẩn hoá L2 (độ dài = 1), để cosine = tích vô hướng.

    Tham số:
        vector: dãy số 1 chiều (np.ndarray hoặc list).
    Trả về:
        np.ndarray float64 shape (dim,). Vector toàn số 0 được giữ nguyên (cosine với mọi vector = 0).
    """
    # np.array(...) luôn tạo bản sao, nên bên ngoài có sửa vector gốc thì memory cũng không đổi
    result = np.array(vector, dtype=np.float64)
    if result.ndim != 1:  # .ndim: số chiều của mảng
        raise ValueError(f"Expected a 1-D vector, got shape {result.shape}")
    # np.isfinite: False với NaN và vô cực; những số này làm hỏng thứ tự sắp xếp
    if not np.isfinite(result).all():
        raise ValueError("The vector contains NaN or infinite values")
    norm = np.linalg.norm(result)  # độ dài vector = căn của tổng bình phương
    return result / norm if norm > 0 else result


class SituationMemory:
    """Một bộ nhớ bài học. Hàm chính: add, query, state_dict, load_state_dict; len(memory) = số bài học."""

    def __init__(self):
        """Tạo bộ nhớ rỗng."""
        # Mỗi phần tử: {"date": str, "lesson": str, "vector": np.ndarray đã chuẩn hoá}, theo thứ tự thêm vào
        self.items = []

    def __len__(self):
        """Số bài học đang có. Python gọi hàm này khi viết len(memory)."""
        return len(self.items)

    def _check_dim(self, vector):
        """Báo lỗi nếu vector khác số chiều với các mục đã lưu (vd đổi embedder rồi chạy tiếp state cũ)."""
        if self.items and self.items[0]["vector"].shape != vector.shape:
            raise ValueError(
                f"Vector size {vector.shape[0]} does not match the memory "
                f"({self.items[0]['vector'].shape[0]}). Was the embedder changed?"
            )

    def add(self, vector, lesson, date):
        """
        Thêm một bài học.

        Tham số:
            vector: embedding 1 chiều của tình huống; lesson: chuỗi bài học; date: ngày "YYYY-MM-DD".
        """
        vector = _unit_vector(vector)
        self._check_dim(vector)
        self.items.append({"date": date, "lesson": lesson, "vector": vector})

    def query(self, vector, k):
        """
        Tìm k bài học có tình huống giống nhất.

        Tham số:
            vector: embedding 1 chiều của tình huống hôm nay; k: số bài học tối đa.
        Trả về:
            list dict {"date", "lesson", "similarity"}, similarity (cosine) giảm dần. Rỗng nếu chưa có gì.
            Bằng điểm nhau thì bài học thêm trước đứng trước.
        """
        if not self.items or k <= 0:
            return []
        vector = _unit_vector(vector)
        self._check_dim(vector)
        hits = [
            {
                "date": item["date"],
                "lesson": item["lesson"],
                # np.dot: tích vô hướng. float(...): đổi số numpy thành số Python để ghi được ra JSON.
                # Làm tròn 6 chữ số để sai số rất nhỏ của phép tính không quyết định thứ tự.
                "similarity": round(float(np.dot(item["vector"], vector)), 6),
            }
            for item in self.items
        ]
        # sorted giữ nguyên thứ tự cũ của các phần tử bằng nhau, kể cả khi reverse=True -> kết quả tất định
        return sorted(hits, key=lambda hit: hit["similarity"], reverse=True)[:k]

    def state_dict(self):
        """Trả về dict chứa bản sao mọi mục, để TradeAgent lưu ra file bằng pickle."""
        return {
            "items": [{**item, "vector": item["vector"].copy()} for item in self.items]
        }

    def load_state_dict(self, d):
        """
        Thay toàn bộ nội dung bộ nhớ bằng dữ liệu đã lưu.

        Tham số:
            d: dict do state_dict() trả về (được chép lại, không dùng chung với bộ nhớ).
        """
        self.items = [{**item, "vector": item["vector"].copy()} for item in d["items"]]
