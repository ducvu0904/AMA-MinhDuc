"""
BƯỚC 9 — evaluate.py: đọc log quyết định, mô phỏng vốn, tính metric, so với Buy & Hold.

Mô phỏng (theo đặc tả get_return.py của repo AMA):
    - Vốn ban đầu = 1. Quyết định ngày t được khớp ở giá đóng cửa ngày t.
    - Vị thế: BUY = long, SELL = short, HOLD = flat (mặc định, "aggressive") hoặc giữ vị thế cũ (--hold-mode keep).
      --long-only: SELL = đóng về flat thay vì short.
    - Giá trị vị thế tính từ GIÁ VÀO LỆNH (không cân bằng lại mỗi ngày):
          long:  vốn_lúc_vào × P / P_vào
          short: vốn_lúc_vào × (2 − P / P_vào)
    - Phí: 0.05% trên giá trị vị thế mỗi lần ĐÓNG vị thế (cả khi đảo chiều long <-> short).
      Ngày cuối giai đoạn: đóng hết vị thế (có phí). Quyết định của ngày cuối vì thế không được dùng.
      Buy & Hold cũng bị trừ một lần phí đóng ở cuối, khớp cách Table 1 của paper tính (46.95% -> 46.88%).

Metric (trên chuỗi giá trị vốn từng ngày giao dịch của giai đoạn eval, T = số lợi nhuận ngày):
    CR  = vốn cuối − 1
    AR  = (1 + CR)^(252 / T) − 1
    AV  = độ lệch chuẩn lợi nhuận ngày × √252
    SR  = trung bình / độ lệch chuẩn lợi nhuận ngày × √252   (lãi suất phi rủi ro = 0)
    MDD = mức sụt lớn nhất từ đỉnh xuống đáy của vốn
    Mặc định tính trên MỌI ngày giao dịch (giữ cả ngày flat, lợi nhuận = 0).
    --drop-zero-days: bỏ các ngày lợi nhuận bằng 0 khi tính AR/AV/SR, giống repo (để đối chiếu).

Vote: với mỗi agent có từ 2 backbone trở lên, mỗi ngày lấy hành động được nhiều backbone chọn nhất
(hoà thì HOLD), rồi mô phỏng như một backbone tên "Vote".

Đầu vào:  data/processed/dataset/<MÃ>.json, results/decisions/<agent>__<backbone>__<mã>.jsonl
Đầu ra:   in bảng ra màn hình + results/metrics.csv

Cách chạy (đứng ở thư mục ama/):
    python evaluate.py
    python evaluate.py --hold-mode keep
    python evaluate.py --long-only --drop-zero-days
"""

import argparse
import glob
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

ANNUAL_DAYS = 252   # chỉ có cổ phiếu (TSLA, BMRN)


# ============================================================================
# 1. ĐỌC DỮ LIỆU
# ============================================================================
def load_eval_prices(symbol):
    """
    Từ dataset (bước 6), lấy danh sách ngày eval và giá đóng cửa: list (ngày, giá).
    Chỉ cần giá của chính các ngày eval: vị thế đóng ở ngày eval cuối cùng.
    """
    with open(f"data/processed/dataset/{symbol}.json", encoding="utf-8") as f:
        data = json.load(f)
    return [(o["date"], o["price"]) for o in data if o["stage"] == "eval"]


def load_decisions(path):
    """Đọc một file log -> dict {ngày: hành động} (chỉ giai đoạn eval)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("stage") == "eval":
                out[rec["date"]] = rec["action"]
    return out


def parse_log_name(path):
    """'results/decisions/Vanilla__qwen3.5-9b__TSLA.jsonl' -> ('Vanilla', 'qwen3.5-9b', 'TSLA')."""
    name = os.path.basename(path)[: -len(".jsonl")]   # bỏ phần đuôi ".jsonl"
    agent, backbone, symbol = name.split("__")
    return agent, backbone, symbol


# ============================================================================
# 2. MÔ PHỎNG VỐN
# ============================================================================
def target_position(action, prev_pos, hold_mode, long_only):
    """
    Đổi hành động thành vị thế mong muốn: +1 long, -1 short, 0 flat.
        hold_mode "flat": HOLD -> 0;  "keep": HOLD -> giữ prev_pos
        long_only: SELL -> 0 (không được short)
    """
    if action == "BUY":
        return 1
    if action == "SELL":
        return 0 if long_only else -1
    return prev_pos if hold_mode == "keep" else 0   # HOLD


def simulate(prices, actions, fee, hold_mode="flat", long_only=False):
    """
    Mô phỏng vốn qua các ngày eval.

    Tham số:
        prices:  list giá đóng cửa của các ngày eval, theo thứ tự.
        actions: list hành động cùng độ dài ("BUY"/"SELL"/"HOLD"); hành động ngày cuối bị bỏ qua.
        fee:     tỉ lệ phí mỗi lần đóng vị thế, vd 0.0005.

    Trả về: np.array giá trị vốn ở cuối mỗi ngày eval (độ dài = len(prices)), bắt đầu từ 1.
    """
    n = len(prices)
    equity = np.empty(n)   # mảng rỗng n phần tử, sẽ điền dần
    cash = 1.0             # vốn khi đang flat, hoặc vốn lúc vào lệnh khi đang có vị thế
    pos, entry_price = 0, None

    def position_value(p):
        """Giá trị hiện tại của vị thế đang mở (hoặc tiền mặt nếu flat) ở giá p."""
        if pos == 1:
            return cash * p / entry_price
        if pos == -1:
            return cash * (2 - p / entry_price)
        return cash

    for t in range(n):
        p = prices[t]
        value = position_value(p)   # đánh giá lại theo giá đóng cửa hôm nay
        # Ngày cuối: đóng hết; các ngày khác: theo quyết định
        new_pos = 0 if t == n - 1 else target_position(actions[t], pos, hold_mode, long_only)
        if new_pos != pos:
            if pos != 0:
                value *= (1 - fee)          # phí đóng vị thế cũ
            cash = value                    # vốn chuyển sang vị thế mới (hoặc tiền mặt)
            pos, entry_price = new_pos, (p if new_pos != 0 else None)
        equity[t] = value
    return equity


def majority_vote(action_lists):
    """
    Bỏ phiếu theo ngày. action_lists: list các list hành động (mỗi list của một backbone, cùng độ dài).
    zip(*action_lists) gom hành động của mọi backbone theo từng ngày.
    Hoà phiếu cao nhất -> HOLD.
    """
    out = []
    for day_actions in zip(*action_lists):
        top = Counter(day_actions).most_common()   # [(hành động, số phiếu), ...] giảm dần
        tied = [a for a, c in top if c == top[0][1]]
        out.append(tied[0] if len(tied) == 1 else "HOLD")
    return out


# ============================================================================
# 3. METRIC
# ============================================================================
def metrics(equity, drop_zero_days=False):
    """Tính CR, AR, AV, SR, MDD (đơn vị %, trừ SR) từ chuỗi giá trị vốn."""
    r = equity[1:] / equity[:-1] - 1        # lợi nhuận từng ngày
    cr = equity[-1] / equity[0] - 1
    r_used = r[r != 0] if drop_zero_days else r
    T = len(r_used)
    std = r_used.std(ddof=1) if T > 1 else 0.0
    ar = (1 + cr) ** (ANNUAL_DAYS / T) - 1 if T > 0 else 0.0
    sr = r_used.mean() / std * math.sqrt(ANNUAL_DAYS) if std > 0 else 0.0
    peak = np.maximum.accumulate(equity)    # đỉnh cao nhất tính tới từng ngày
    mdd = ((peak - equity) / peak).max()
    return {"CR%": cr * 100, "AR%": ar * 100, "AV%": std * math.sqrt(ANNUAL_DAYS) * 100,
            "SR": sr, "MDD%": mdd * 100, "T": T}


# ============================================================================
# 4. CHƯƠNG TRÌNH CHÍNH
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hold-mode", choices=["flat", "keep"], default="flat",
                        help="flat: HOLD closes the position (default, as in repo/App. B); keep: HOLD keeps it")
    parser.add_argument("--long-only", action="store_true", help="SELL goes flat instead of short")
    parser.add_argument("--fee", type=float, default=0.0005, help="fee per position close (default 0.05%%)")
    parser.add_argument("--drop-zero-days", action="store_true",
                        help="drop zero-return days from AR/AV/SR, like the repo")
    parser.add_argument("--out", default="results",
                        help="results folder to read decisions from and write metrics.csv to (default: results)")
    args = parser.parse_args()

    logs = sorted(glob.glob(f"{args.out}/decisions/*.jsonl"))
    if not logs:
        raise SystemExit(f"No logs found in {args.out}/decisions/. Run run_backtest.py first.")

    rows = []
    # actions_by[(agent, symbol)][backbone] = list hành động, để tính Vote
    actions_by = defaultdict(dict)   # defaultdict(dict): truy cập khoá chưa có thì tự tạo dict rỗng

    for path in logs:
        agent, backbone, symbol = parse_log_name(path)
        days = load_eval_prices(symbol)
        decided = load_decisions(path)
        if not decided:
            continue
        # Chỉ đánh giá tới ngày cuối cùng đã có quyết định (hỗ trợ lần chạy thử với --limit)
        last = max(decided)
        window = [(d, p) for d, p in days if d <= last]
        missing = [d for d, _ in window if d not in decided]
        if missing:
            print(f"WARNING {agent}/{backbone}/{symbol}: {len(missing)} days without a decision -> HOLD")
        acts = [decided.get(d, "HOLD") for d, _ in window]
        prices = [p for _, p in window]

        eq = simulate(prices, acts, args.fee, args.hold_mode, args.long_only)
        cnt = Counter(acts[:-1])   # hành động thực sự được dùng (bỏ ngày cuối)
        rows.append({"symbol": symbol, "agent": agent, "backbone": backbone,
                     "start": window[0][0], "end": window[-1][0],
                     **metrics(eq, args.drop_zero_days),
                     "BUY": cnt["BUY"], "SELL": cnt["SELL"], "HOLD": cnt["HOLD"]})
        actions_by[(agent, symbol)][backbone] = (window, acts)

    # ---- Vote (chỉ khi các backbone có cùng cửa sổ ngày) ----
    for (agent, symbol), by_bb in actions_by.items():
        if len(by_bb) < 2:
            continue
        windows = {tuple(d for d, _ in w) for w, _ in by_bb.values()}   # set các cửa sổ ngày
        if len(windows) > 1:
            print(f"WARNING {agent}/{symbol}: backbones cover different days -> skip Vote")
            continue
        window = next(iter(by_bb.values()))[0]
        acts = majority_vote([a for _, a in by_bb.values()])
        eq = simulate([p for _, p in window], acts, args.fee, args.hold_mode, args.long_only)
        cnt = Counter(acts[:-1])
        rows.append({"symbol": symbol, "agent": agent, "backbone": "Vote",
                     "start": window[0][0], "end": window[-1][0], **metrics(eq, args.drop_zero_days),
                     "BUY": cnt["BUY"], "SELL": cnt["SELL"], "HOLD": cnt["HOLD"]})

    # ---- Buy & Hold cho mỗi (mã, cửa sổ ngày) đã xuất hiện ----
    for symbol, start, end in {(r["symbol"], r["start"], r["end"]) for r in rows}:
        prices = [p for d, p in load_eval_prices(symbol) if start <= d <= end]
        acts = ["BUY"] * len(prices)
        eq = simulate(prices, acts, args.fee, "flat", False)
        rows.append({"symbol": symbol, "agent": "Buy&Hold", "backbone": "-", "start": start, "end": end,
                     **metrics(eq, args.drop_zero_days),
                     "BUY": len(prices) - 1, "SELL": 0, "HOLD": 0})

    df = pd.DataFrame(rows).sort_values(["symbol", "agent", "backbone"])
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(f"{args.out}/metrics.csv", index=False)

    settings = (f"hold_mode={args.hold_mode}, long_only={args.long_only}, fee={args.fee}, "
                f"drop_zero_days={args.drop_zero_days}")
    print(f"\nSettings: {settings}")
    for symbol, g in df.groupby("symbol"):
        print(f"\n===== {symbol} =====")
        print(g.drop(columns="symbol").round(2).to_string(index=False))
    print(f"\nSaved: {args.out}/metrics.csv")


if __name__ == "__main__":
    main()
