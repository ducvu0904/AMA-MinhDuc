"""
analysis/reflection_stats.py — đo chất lượng reflection và cách dùng memory của InvestorAgent từ file log.

Dùng để so hai lần chạy (vd embedder bge-small so với Qwen3-Embedding, hoặc prompt warm-up cũ so với mới).
Chỉ đọc log trong results/decisions/, không gọi LLM.

Cách chạy:
    python analysis/reflection_stats.py results/decisions/InvestorAgent__qwen3.5-9b__BMRN.jsonl
    python analysis/reflection_stats.py log_cu.jsonl log_moi.jsonl      # nhiều file -> in thành bảng so sánh

Các chỉ số (chỉ tính trên các ngày warm-up, trừ dòng cuối):
    reflections           số reflection đọc được
    distinct_cited        số ID ký ức khác nhau từng được trích dẫn
    top4_cite_share       tỉ lệ lượt trích dẫn rơi vào 4 ID được trích nhiều nhất (cao = tự lặp lại)
    momentum_as_outcome   số reflection lấy con số momentum 3 ngày làm kết quả (lỗi của prompt cũ)
    sign_contradicts      số reflection có con số % đầu tiên ngược dấu với hướng giá thật
    forward_wording       số reflection viết như đang dự đoán ("tomorrow", "hindsight", "expected to", "poised")
    near_duplicate        tỉ lệ reflection gần trùng (Jaccard theo tập từ >= 0.5) với một reflection trước đó
    mean_intermediate     số ký ức trung bình ở lớp intermediate qua các ngày warm-up
    end_layers            số ký ức mỗi lớp ở ngày warm-up cuối
    eval_hold_share       tỉ lệ HOLD ở giai đoạn eval
"""

import collections   # collections.Counter: đếm số lần xuất hiện
import json
import re            # re: tìm mẫu chữ (vd con số phần trăm)
import sys

FORWARD_RE = re.compile(r"hindsight|tomorrow|expected to|poised", re.IGNORECASE)
PERCENT_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)%")   # vd "+8.92%" -> nhóm 1 = "+8.92"


def load(path):
    """
    Đọc file log jsonl.

    Tham số:
        path: đường dẫn file .jsonl.
    Trả về list dict (mỗi dòng một dict), bỏ dòng trống.
    """
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def words(text):
    """Tập các từ (chữ thường) trong một đoạn văn, dùng để đo độ trùng giữa hai reflection."""
    return set(re.findall(r"[a-z]+", (text or "").lower()))


def jaccard(a, b):
    """Độ trùng Jaccard giữa hai tập: |giao| / |hợp| (0 = khác hẳn, 1 = giống hệt)."""
    return len(a & b) / len(a | b) if (a or b) else 0.0


def stats(records):
    """
    Tính các chỉ số mô tả ở đầu file.

    Tham số:
        records: list dict đọc từ log.
    Trả về dict {tên chỉ số: giá trị}.
    """
    warm = [r for r in records if r.get("stage") == "warmup" and r.get("reflection") is not None]
    evald = [r for r in records if r.get("stage") == "eval"]

    cites = collections.Counter(i for r in warm for i in (r.get("cited") or []))
    total_cites = sum(cites.values())
    top4 = sum(n for _, n in cites.most_common(4))   # most_common(4): 4 cặp (ID, số lần) lớn nhất

    momentum_as_outcome = sign_contradicts = 0
    for r in warm:
        m = PERCENT_RE.search(r["reflection"])   # search: chỗ khớp ĐẦU TIÊN (hoặc None)
        if not m:
            continue
        value = float(m.group(1)) / 100
        if r.get("momentum") is not None and abs(value - r["momentum"]) < 6e-5:
            momentum_as_outcome += 1
        if value != 0 and (value > 0) != (r.get("action") == "BUY"):
            sign_contradicts += 1

    seen, near_dup = [], 0
    for r in warm:
        w = words(r["reflection"])
        if any(jaccard(w, old) >= 0.5 for old in seen):   # any(...): True nếu ít nhất một phần tử đúng
            near_dup += 1
        seen.append(w)

    layers = [r.get("memory") or {} for r in warm]
    n = max(len(warm), 1)   # tránh chia cho 0 khi log rỗng
    return {
        "reflections": len(warm),
        "distinct_cited": len(cites),
        "top4_cite_share": round(top4 / total_cites, 3) if total_cites else 0.0,
        "momentum_as_outcome": momentum_as_outcome,
        "sign_contradicts": sign_contradicts,
        "forward_wording": sum(1 for r in warm if FORWARD_RE.search(r["reflection"])),
        "near_duplicate": round(near_dup / n, 3),
        "mean_intermediate": round(sum(m.get("intermediate", 0) for m in layers) / n, 2),
        "end_layers": layers[-1] if layers else {},
        "eval_hold_share": round(sum(r["action"] == "HOLD" for r in evald) / len(evald), 3) if evald else None,
    }


def main():
    """Đọc các file log từ dòng lệnh và in bảng chỉ số (mỗi file một cột)."""
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit("Usage: python analysis/reflection_stats.py LOG.jsonl [LOG2.jsonl ...]")
    results = [stats(load(p)) for p in paths]
    names = [p.rsplit("/", 1)[-1] for p in paths]   # rsplit("/", 1)[-1]: chỉ lấy tên file, bỏ thư mục
    print("metric".ljust(22) + "".join(name[:40].ljust(42) for name in names))
    for key in results[0]:
        print(key.ljust(22) + "".join(str(r[key]).ljust(42) for r in results))


if __name__ == "__main__":
    main()
