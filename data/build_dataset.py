"""
BƯỚC 6 — data/build_dataset.py: ghép giá + tin tóm tắt thành MỘT observation cho mỗi ngày giao dịch.

Observation là thứ agent "nhìn thấy" mỗi ngày. Mọi agent (Vanilla, InvestorAgent, TradeAgent)
đều đọc cùng file này, nên so sánh giữa các agent là công bằng.

Mỗi observation (một dict) gồm:
    date           ngày giao dịch t, "YYYY-MM-DD"
    symbol         mã, vd "TSLA"
    stage          "warmup" hoặc "eval"
    price          giá đóng cửa ngày t
    history_price  list [[ngày, giá], ...] của decision_memory ngày giao dịch gần nhất, KẾT THÚC ở ngày t
                   (Table 2 của paper: decision memory size = 7)
    news           bản tóm tắt tin của ngày t (bước 5)
    n_articles     số bài đã dùng để tóm tắt (0 = không có tin)
    future         THÔNG TIN TƯƠNG LAI: {"next_date", "next_price", "next_return"}
                   Chỉ được dùng ở giai đoạn warm-up (InvestorAgent học từ kết quả ngày hôm sau).
                   Runner (bước sau) PHẢI bỏ trường này trước khi đưa observation cho agent ở giai đoạn eval.

Không đưa nhãn tâm lý (bullish/bearish/neutral) vào observation: payload gửi agent của repo AMA cũng không có.
Không đưa 10-K/10-Q: phần mô tả input của agent trong paper (§3.2) không có báo cáo SEC
(repo có gửi, nhưng chỉ là dòng tên báo cáo, không có nội dung).

Chỉ dùng ngày giao dịch (sàn mở cửa). Repo AMA chạy cả cuối tuần cho cổ phiếu với giá không đổi;
những ngày đó lợi nhuận bằng 0 và bị bỏ khi tính metric, nên kết quả gần như tương đương. Ghi vào report.

Đầu vào:  config.yaml, data/processed/prices/<MÃ>.csv, data/processed/news_summary/<MÃ>.json
Đầu ra:   data/processed/dataset/<MÃ>.json   (list các observation, theo thứ tự ngày)

Cách chạy (đứng ở thư mục ama/):
    python data/build_dataset.py
"""

import json
import os

import pandas as pd
import yaml


def load_config(path="config.yaml"):
    """Đọc config.yaml thành dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_trading_prices(symbol):
    """
    Đọc file giá (bước 2) và chỉ giữ ngày giao dịch.
    Trả về pd.Series: index = ngày (Timestamp), giá trị = giá đóng cửa.
    """
    df = pd.read_csv(f"data/processed/prices/{symbol}.csv", parse_dates=["date"])
    df = df[df["is_trading_day"]].sort_values("date")
    # .set_index("date")["close"]: lấy cột close, dùng ngày làm index
    return df.set_index("date")["close"]


def build_symbol(symbol, cfg):
    """
    Tạo list observation cho một mã. Trả về (list observation, list cảnh báo).
    """
    prices = load_trading_prices(symbol)
    with open(f"data/processed/news_summary/{symbol}.json", encoding="utf-8") as f:
        summaries = json.load(f)

    d = cfg["dates"]
    n_hist = cfg["agent"]["decision_memory"]
    start, eval_start, end = (pd.Timestamp(d["warmup_start"]), pd.Timestamp(d["eval_start"]),
                              pd.Timestamp(d["eval_end"]))

    dates = list(prices.index)   # mọi ngày giao dịch có trong file giá (rộng hơn giai đoạn backtest)
    observations, warnings = [], []

    # enumerate cho cả vị trí i lẫn ngày t -> dùng i để lấy các ngày trước/sau
    for i, t in enumerate(dates):
        if t < start or t > end:
            continue
        date = t.strftime("%Y-%m-%d")

        # ---- Lịch sử giá: n_hist ngày giao dịch gần nhất, kết thúc ở t (gồm cả t) ----
        # dates[max(0, i - n_hist + 1): i + 1]: lát cắt list từ vị trí i-n_hist+1 tới i
        hist_dates = dates[max(0, i - n_hist + 1): i + 1]
        history = [[h.strftime("%Y-%m-%d"), round(float(prices[h]), 4)] for h in hist_dates]
        if len(history) < n_hist:
            warnings.append(f"{date}: chỉ có {len(history)}/{n_hist} ngày lịch sử giá")

        # ---- Tin tóm tắt ----
        s = summaries.get(date)
        if s is None:
            warnings.append(f"{date}: chưa có bản tóm tắt (chạy lại summarize_news.py)")

        # ---- Tương lai: giá ngày giao dịch kế tiếp (chỉ dùng ở warm-up) ----
        if i + 1 < len(dates):
            nxt = dates[i + 1]
            future = {"next_date": nxt.strftime("%Y-%m-%d"),
                      "next_price": round(float(prices[nxt]), 4),
                      "next_return": float(prices[nxt] / prices[t] - 1)}
        else:
            future = None
            warnings.append(f"{date}: không có giá ngày giao dịch kế tiếp")

        observations.append({
            "date": date,
            "symbol": symbol,
            "stage": "warmup" if t < eval_start else "eval",
            "price": round(float(prices[t]), 4),
            "history_price": history,
            "news": s["summary"] if s else None,
            "n_articles": s["n_articles"] if s else 0,
            "future": future,
        })
    return observations, warnings


if __name__ == "__main__":
    cfg = load_config()
    os.makedirs("data/processed/dataset", exist_ok=True)

    for sym in cfg["symbols"]:
        obs, warns = build_symbol(sym, cfg)
        with open(f"data/processed/dataset/{sym}.json", "w", encoding="utf-8") as f:
            json.dump(obs, f, ensure_ascii=False, indent=1)

        # ---- Tóm tắt để kiểm tra ----
        n_warm = sum(o["stage"] == "warmup" for o in obs)   # True tính là 1
        n_eval = len(obs) - n_warm
        n_news = sum(o["n_articles"] > 0 for o in obs)
        print(f"\n===== {sym} =====")
        print(f"Observation: {len(obs)} ({obs[0]['date']} -> {obs[-1]['date']})"
              f" | warm-up {n_warm} days, eval {n_eval} days")
        print(f"Days with news: {n_news}/{len(obs)} ({n_news / len(obs):.0%})")
        if warns:
            print(f"WARNINGS ({len(warns)}):")
            for w in warns[:10]:
                print("   " + w)
        else:
            print("No warnings.")
        print(f"Saved: data/processed/dataset/{sym}.json")