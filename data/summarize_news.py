"""
BƯỚC 5 — data/summarize_news.py: dùng LLM tóm tắt tin của từng ngày giao dịch (khối MIS trong paper).

Với mỗi (mã, ngày giao dịch):
    1. Ghép các bài đã chọn ở bước 4 thành một đoạn văn bản.
    2. Gọi LLM lần 1: viết bản tóm tắt (SUMMARY_PROMPT).
    3. Gọi LLM lần 2: gán nhãn tâm lý bullish / bearish / neutral cho bản tóm tắt (SENTIMENT_PROMPT).
    Ngày không có bài nào đúng công ty: KHÔNG gọi LLM, ghi câu "No relevant news ..." và nhãn neutral.

Đầu vào:  config.yaml, data/processed/news_by_day/<MÃ>.json (bước 4)
Đầu ra:   data/processed/news_summary/<MÃ>.json
              { "2026-04-23": {"summary": "...", "sentiment": "bullish", "n_articles": 50, "model": "..."}, ... }

Ghi file sau MỖI ngày -> bị ngắt thì chạy lại sẽ tiếp tục từ ngày chưa làm.
Ngày đã tóm tắt bằng model khác (đổi model trong config) sẽ được làm lại.

Cách chạy (đứng ở thư mục ama/; cần OPENAI_API_KEY trong .env, hoặc Ollama đang chạy nếu dùng Qwen3):
    python data/summarize_news.py --limit 3        # chạy thử 3 ngày đầu mỗi mã để xem chất lượng
    python data/summarize_news.py                  # chạy hết
    python data/summarize_news.py --symbols BMRN   # chỉ một mã
"""

import argparse   # thư viện có sẵn: đọc tham số dòng lệnh như --limit 3
import json
import os
import re
import sys
import time

# Thêm thư mục gốc ama/ vào danh sách nơi Python tìm module, để import được "core.llm_client"
# khi chạy file này bằng "python data/summarize_news.py".
#   __file__ = đường dẫn file hiện tại; os.path.dirname hai lần = lùi từ data/summarize_news.py lên ama/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402  (import sau dòng sys.path ở trên là cố ý)
from core import llm_client  # noqa: E402
from core.prompts import (NO_NEWS_SUMMARY, SENTIMENT_PROMPT, SENTIMENT_SYSTEM,  # noqa: E402
                          SUMMARY_PROMPT, SUMMARY_SYSTEM)


def load_config(path="config.yaml"):
    """Đọc config.yaml thành dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def articles_to_text(articles):
    """
    Ghép list bài thành một khối chữ để đưa vào prompt, mỗi bài 3 dòng:
        [1] 2026-06-01 09:30 | Yahoo
        Tiêu đề
        Tóm tắt
    enumerate(list, start=1) cho cả số thứ tự (bắt đầu từ 1) lẫn phần tử.
    "\n\n".join(list_chuỗi) nối các chuỗi, cách nhau một dòng trống.
    """
    blocks = []
    for i, a in enumerate(articles, start=1):
        blocks.append(f"[{i}] {a['time']} | {a['source']}\n{a['headline']}\n{a['summary']}")
    return "\n\n".join(blocks)


def parse_sentiment(text):
    """
    Tìm chữ bullish / bearish / neutral trong câu trả lời của LLM (không phân biệt hoa/thường).
    re.search trả về kết quả khớp ĐẦU TIÊN, hoặc None nếu không có.
    Không tìm thấy -> trả về None để chỗ gọi xử lý.
    """
    m = re.search(r"\b(bullish|bearish|neutral)\b", text, flags=re.IGNORECASE)
    return m.group(1).lower() if m else None   # m.group(1) = phần nằm trong ngoặc ( ) của mẫu


def call_llm(system, user, cfg):
    """
    Gọi LLM với các thiết lập trong mục summarizer của config.yaml.
    Với Qwen3 (no_think: true) thì thêm "/no_think" vào cuối để tắt phần suy nghĩ dài -> nhanh hơn nhiều.
    """
    s = cfg["summarizer"]
    if s.get("no_think"):   # .get: thiếu khoá thì trả về None thay vì báo lỗi
        user = user + " /no_think"
    return llm_client.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        model=s["model"], provider=s["provider"],
        temperature=s.get("temperature"), reasoning_effort=s.get("reasoning_effort"),
    )


def summarize_day(symbol, date, articles, cfg):
    """
    Tóm tắt tin của một (mã, ngày). Trả về dict {"summary", "sentiment", "n_articles", "model"}.
    """
    model = cfg["summarizer"]["model"]
    if not articles:
        return {"summary": NO_NEWS_SUMMARY.format(symbol=symbol), "sentiment": "neutral",
                "n_articles": 0, "model": model}

    text = articles_to_text(articles)
    prompt = SUMMARY_PROMPT.format(symbol=symbol, date=date, articles_text=text)

    # Ước lượng nhanh: 1 token ≈ 4 ký tự tiếng Anh. Prompt dài hơn context thì model sẽ bỏ bớt
    # hoặc báo lỗi -> cảnh báo để biết mà giảm max_articles_per_day.
    est_tokens = len(prompt) // 4
    if est_tokens > 0.8 * cfg["summarizer"]["context_tokens"]:
        print(f"   WARNING {symbol} {date}: prompt is about {est_tokens} tokens, near or over the context limit")

    summary = call_llm(SUMMARY_SYSTEM, prompt, cfg)

    sent_text = call_llm(SENTIMENT_SYSTEM, SENTIMENT_PROMPT.format(symbol=symbol, summary=summary), cfg)
    sentiment = parse_sentiment(sent_text)
    if sentiment is None:
        print(f"   WARNING {symbol} {date}: could not read a label from '{sent_text[:60]}' -> neutral")
        sentiment = "neutral"

    return {"summary": summary, "sentiment": sentiment, "n_articles": len(articles), "model": model}


# Giá API (USD cho 1 triệu token) để ước tính chi phí; model không có trong bảng thì coi như free (local).
PRICE_PER_M = {"gpt-5-nano": {"prompt": 0.05, "completion": 0.40}}


def print_usage():
    """In số token đã dùng trong lần chạy này và chi phí ước tính."""
    for model, u in llm_client.USAGE.items():
        p = PRICE_PER_M.get(model, {"prompt": 0, "completion": 0})
        cost = u["prompt"] / 1e6 * p["prompt"] + u["completion"] / 1e6 * p["completion"]   # 1e6 = 1 triệu
        print(f"Tokens used ({model}): input {u['prompt']:,}, output {u['completion']:,}"
              f" -> about {cost:.3f} USD")


def main():
    # argparse: khai báo các tham số dòng lệnh mà script nhận
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="*", help="only run these symbols (default: all symbols in config)")
    parser.add_argument("--limit", type=int, default=None, help="only summarize the first N days of each symbol (for testing)")
    args = parser.parse_args()

    cfg = load_config()
    model = cfg["summarizer"]["model"]
    os.makedirs("data/processed/news_summary", exist_ok=True)

    for sym in args.symbols or cfg["symbols"]:   # "a or b": dùng a nếu a có giá trị, không thì dùng b
        with open(f"data/processed/news_by_day/{sym}.json", encoding="utf-8") as f:
            by_day = json.load(f)

        out_path = f"data/processed/news_summary/{sym}.json"
        done = {}
        if os.path.exists(out_path):
            with open(out_path, encoding="utf-8") as f:
                done = json.load(f)

        dates = sorted(by_day)[: args.limit]   # [:None] = lấy hết; [:3] = 3 phần tử đầu
        print(f"\n===== {sym}: {len(dates)} days, model {model} =====")
        t0 = time.time()
        for i, date in enumerate(dates, start=1):
            if date in done and done[date].get("model") == model:
                continue   # đã làm bằng đúng model này -> bỏ qua

            articles = by_day[date]["articles"]
            t = time.time()
            done[date] = summarize_day(sym, date, articles, cfg)
            print(f"   [{i}/{len(dates)}] {date}: {len(articles)} articles -> {done[date]['sentiment']}"
                  f" ({time.time() - t:.1f}s)")

            # Ghi lại cả file sau mỗi ngày (file nhỏ nên ghi lại toàn bộ vẫn nhanh)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(done, f, ensure_ascii=False, indent=1)

        print(f"{sym}: done in {(time.time() - t0) / 60:.1f} min -> {out_path}")

    print_usage()


if __name__ == "__main__":
    main()