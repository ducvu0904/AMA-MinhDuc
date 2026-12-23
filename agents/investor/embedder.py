"""
agents/investor/embedder.py — biến văn bản thành vector (embedding) để memory tìm ký ức "giống" câu truy vấn.

Hai loại:
    - HashingEmbedder: băm từng từ vào 256 ô rồi đếm. Tất định, không cần mạng, không cần tải model -> dùng cho test.
    - SentenceTransformerEmbedder: model thật (vd "BAAI/bge-small-en-v1.5") của thư viện sentence-transformers.

Cả hai đều có encode(texts) -> mảng numpy shape (n, dim), mỗi hàng đã chuẩn hoá L2 (độ dài = 1),
nên cosine giữa hai vector = tích vô hướng (dot product) của chúng.
"""

import hashlib
import re

import numpy as np


def _l2_normalize(matrix):
    """
    Chuẩn hoá L2 từng hàng của ma trận (chia mỗi hàng cho độ dài của nó).

    Tham số:
        matrix: np.ndarray shape (n, dim).
    Trả về:
        np.ndarray float32 cùng shape; hàng toàn số 0 được giữ nguyên là 0 (tránh chia cho 0).
    """
    matrix = np.asarray(matrix, dtype=np.float32)  # np.asarray: đổi sang mảng numpy (không copy nếu đã đúng kiểu)
    # np.linalg.norm(..., axis=1, keepdims=True): độ dài (căn tổng bình phương) của từng hàng, giữ shape (n, 1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # hàng rỗng: chia cho 1 để vẫn là vector 0
    return (matrix / norms).astype(np.float32)  # .astype: ép kiểu về float32


class HashingEmbedder:
    """
    Embedder "băm từ" (hashing trick): mỗi từ được băm thành một số ô trong [0, dim), rồi đếm số lần xuất hiện.

    Văn bản giống hệt nhau -> vector giống hệt nhau; hai văn bản có từ chung -> cosine > 0.
    Không hiểu nghĩa (chỉ so trùng từ), nên chỉ dùng cho test / chạy thử.
    """

    def __init__(self, dim=256):
        """
        Tham số:
            dim: số chiều của vector (số ô băm), mặc định 256.
        """
        self.dim = dim

    def _bucket(self, word):
        """
        Băm một từ thành chỉ số ô.

        Tham số:
            word: chuỗi (một từ, chữ thường).
        Trả về:
            int trong [0, dim).
        """
        # hashlib.md5(bytes).hexdigest(): mã băm MD5 dạng chuỗi hex; luôn giống nhau giữa các lần chạy
        # (khác hàm hash() có sẵn của Python, hàm đó đổi giá trị mỗi lần chạy chương trình)
        digest = hashlib.md5(word.encode("utf-8")).hexdigest()
        return int(digest, 16) % self.dim  # int(..., 16): đọc chuỗi hex thành số nguyên

    def encode_query(self, texts):
        """Embedding cho câu truy vấn. Với HashingEmbedder giống hệt encode (không có instruction)."""
        return self.encode(texts)

    def encode(self, texts):
        """
        Biến danh sách văn bản thành ma trận vector.

        Tham số:
            texts: list[str].
        Trả về:
            np.ndarray float32 shape (len(texts), dim), mỗi hàng đã chuẩn hoá L2.
        """
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)  # np.zeros: ma trận toàn số 0
        for row, text in enumerate(texts):
            # re.findall(r"[a-z0-9]+", ...): lấy mọi cụm chữ cái/số liên tiếp = tách từ
            words = re.findall(r"[a-z0-9]+", text.lower())
            for word in words:
                matrix[row, self._bucket(word)] += 1.0
        return _l2_normalize(matrix)


class SentenceTransformerEmbedder:
    """
    Embedder dùng model thật của thư viện sentence-transformers (vd "Qwen/Qwen3-Embedding-0.6B", "BAAI/bge-small-en-v1.5").

    Có hai hàm: encode() cho nội dung ký ức (tin, reflection) và encode_query() cho câu truy vấn. Một số model
    (họ Qwen3-Embedding) cần thêm một câu chỉ dẫn (instruction) TRƯỚC câu truy vấn, còn ký ức thì không.

    Thư viện được import BÊN TRONG __init__, nên các file khác (và test) không cần cài sentence-transformers
    nếu chỉ dùng HashingEmbedder.
    """

    def __init__(self, name, query_instruction=None, device=None, max_seq_length=1024):
        """
        Tham số:
            name: tên model trên HuggingFace hoặc đường dẫn thư mục model, vd "Qwen/Qwen3-Embedding-0.6B".
            query_instruction: chuỗi đặt trước câu truy vấn (None = không dùng). Với Qwen3-Embedding có dạng
                "Instruct: <mô tả nhiệm vụ>\nQuery:".
            device: "cuda", "cpu" hoặc None (tự chọn: có GPU thì dùng GPU).
            max_seq_length: số token tối đa mỗi đoạn văn (cắt bớt phần dài hơn, để tiết kiệm bộ nhớ).
        """
        try:
            # Import muộn: chỉ cần thư viện khi thật sự dùng model này
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise ImportError(
                "sentence-transformers is not installed. Install it with "
                "'pip install sentence-transformers' or set investor.embedder to 'hashing' for tests."
            ) from error
        self.name = name
        self.query_instruction = query_instruction
        if device is None:
            # torch.cuda.is_available(): True nếu có GPU NVIDIA dùng được
            device = "cuda" if torch.cuda.is_available() else "cpu"
        # Trên GPU nạp trọng số ở float16 (nhẹ gấp đôi float32); trên CPU giữ mặc định (float32) cho nhanh và ổn định
        model_kwargs = {"torch_dtype": torch.float16} if device.startswith("cuda") else {}
        # SentenceTransformer(name, ...): tải (lần đầu) và nạp model vào bộ nhớ
        self.model = SentenceTransformer(name, device=device, model_kwargs=model_kwargs)
        self.model.max_seq_length = max_seq_length
        # Số chiều vector model trả về (bge-small: 384, Qwen3-Embedding-0.6B: 1024).
        # Bản sentence-transformers mới đổi tên hàm -> dùng tên mới nếu có, không thì tên cũ.
        if hasattr(self.model, "get_embedding_dimension"):   # hasattr: object có thuộc tính/hàm này không
            self.dim = self.model.get_embedding_dimension()
        else:
            self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts):
        """
        Biến danh sách văn bản thành ma trận vector bằng model.

        Tham số:
            texts: list[str].
        Trả về:
            np.ndarray float32 shape (len(texts), dim), mỗi hàng đã chuẩn hoá L2.
        """
        return self._run(texts, prompt=None)

    def encode_query(self, texts):
        """
        Biến câu truy vấn thành vector; thêm query_instruction vào trước nếu có.

        Tham số:
            texts: list[str].
        Trả về:
            np.ndarray float32 shape (len(texts), dim), mỗi hàng đã chuẩn hoá L2.
        """
        return self._run(texts, prompt=self.query_instruction)

    def _run(self, texts, prompt):
        """
        Chạy model trên một list văn bản.

        Tham số:
            texts: list[str]; prompt: chuỗi đặt trước mỗi văn bản (None = không có).
        Trả về:
            np.ndarray float32 shape (len(texts), dim), mỗi hàng đã chuẩn hoá L2.
        """
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        # model.encode(...): chạy model; convert_to_numpy=True -> trả về mảng numpy;
        # normalize_embeddings=True -> thư viện tự chuẩn hoá L2 (ta vẫn chuẩn hoá lại cho chắc);
        # prompt=...: chuỗi được ghép vào TRƯỚC mỗi văn bản (instruction của Qwen3-Embedding)
        vectors = self.model.encode(
            list(texts), prompt=prompt, convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=False,
        )
        return _l2_normalize(np.asarray(vectors, dtype=np.float32))   # float16 trên GPU -> đổi về float32


def make_embedder(name, query_instruction=None, device=None, max_seq_length=1024):
    """
    Tạo embedder theo tên trong config (cfg["investor"]["embedder"]).

    Tham số:
        name: "hashing" -> HashingEmbedder(dim=256); tên khác -> SentenceTransformerEmbedder(name).
        query_instruction: instruction cho câu truy vấn (chỉ dùng với model thật; None = không có).
        device: "cuda" / "cpu" / None (tự chọn).
        max_seq_length: số token tối đa mỗi đoạn văn, phần dài hơn bị cắt (chỉ dùng với model thật).
    Trả về:
        đối tượng có hàm encode(texts) và encode_query(texts) -> np.ndarray (n, dim).
    """
    if name == "hashing":
        return HashingEmbedder(dim=256)
    return SentenceTransformerEmbedder(
        name, query_instruction=query_instruction, device=device, max_seq_length=max_seq_length
    )
