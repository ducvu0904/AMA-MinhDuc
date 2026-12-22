"""
BƯỚC 1c — news_coverage.py: đo xem mỗi mã có tin vào BAO NHIÊU ngày giao dịch
trong toàn bộ giai đoạn backtest (23/04/2026 → 30/11/2026), thay vì chỉ thử 3 ngày.

Vì sao cần:
    probe_news.py cho thấy BMRN chỉ có 2, 0, 2 tin ở 3 ngày thử. 3 ngày thì chưa đủ để kết luận.
    Script này lấy tin theo từng tuần, đếm số tin của mỗi ngày giao dịch, rồi tính:
        - bao nhiêu % ngày giao dịch có ít nhất 1 tin
        - bao nhiêu % ngày có ít nhất 1 tin THỰC SỰ nói về công ty (lọc theo từ khoá)
        - chuỗi ngày liên tiếp không có tin dài nhất

Cách chạy (đứng ở thư mục ama/):
    python scripts/news_coverage.py
Mất khoảng 1–2 phút (mỗi lần gọi Finnhub phải chờ 1.1 giây).
Kết quả chi tiết từng ngày được lưu vào data/probe/coverage_<MÃ>.csv để bạn mở xem.
"""

import os
import time
from datetime import datetime, timezone

import pandas as pd          # thư viện bảng dữ liệu (DataFrame), dùng để tạo dãy ngày và lưu CSV
import requests
from dotenv import load_dotenv

load_dotenv()
FINNHUB_KEY = os.getenv("FINNHUB_API_KEY")

START, END = "2026-04-23", "2026-11-30"   # warm-up + đánh giá

# Từ khoá để biết một bài có THỰC SỰ nói về công ty không (so sánh không phân biệt hoa/thường).
# Ví dụ bài "BridgeBio Pharma ... Upgrading To Buy" cũng được trả về cho BMRN nhưng không nói về BioMarin.
KEYWORDS = {
    "TSLA": ["tesla", "tsla"],
    "BMRN": ["biomarin", "bmrn", "voxzogo"],   # Voxzogo là thuốc chủ lực của BioMarin
}

# Ngày sàn Mỹ nghỉ trong giai đoạn này (ngoài thứ 7, chủ nhật)
NYSE_HOLIDAYS_2026 = ["2026-05-25",  # Memorial Day
                      "2026-06-19",  # Juneteenth
                      "2026-07-03",  # nghỉ bù Independence Day (04/07 là thứ 7)
                      "2026-09-07",  # Labor Day
                      "2026-11-26"]  # Thanksgiving


def fetch_news_range(symbol, start, end):
    """
    Lấy tất cả tin của một mã từ ngày start tới ngày end (cả hai đầu, dạng "YYYY-MM-DD").
    Giống finnhub_news ở bước 1, chỉ khác là from/to là một KHOẢNG ngày thay vì 1 ngày.
    Trả về list các dict bài báo (headline, summary, datetime, source, url, ...).
    """
    params = {"symbol": symbol, "from": start, "to": end, "token": FINNHUB_KEY}
    r = requests.get("https://finnhub.io/api/v1/company-news", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_all(symbol):
    """
    Lấy tin của cả giai đoạn START → END, chia thành từng đoạn 7 ngày.
    Lý do chia nhỏ: gọi một khoảng quá dài có thể bị server cắt bớt kết quả.
    Trả về một list gộp tất cả bài, đã bỏ bài trùng (cùng "id").
    """
    # pd.date_range(START, END, freq="7D") tạo dãy ngày cách nhau 7 ngày: 23/04, 30/04, 07/05, ...
    week_starts = pd.date_range(START, END, freq="7D")
    articles = {}  # dict: id bài -> bài. Dùng dict để tự loại bài trùng giữa các tuần.
    for ws in week_starts:
        # pd.Timedelta(days=6) = khoảng thời gian 6 ngày; min(...) để tuần cuối không vượt quá END
        we = min(ws + pd.Timedelta(days=6), pd.Timestamp(END))
        # .strftime("%Y-%m-%d") đổi Timestamp thành chuỗi "2026-04-23"
        batch = fetch_news_range(symbol, ws.strftime("%Y-%m-%d"), we.strftime("%Y-%m-%d"))
        for a in batch:
            articles[a["id"]] = a
        print(f"   {symbol} {ws.date()} -> {we.date()}: {len(batch)} articles")
        time.sleep(1.1)  # bản free: tối đa 60 lượt/phút
    return list(articles.values())


def is_relevant(article, keywords):
    """
    True nếu tiêu đề hoặc tóm tắt có chứa ít nhất một từ khoá.
    .lower() đưa chữ về chữ thường để "BioMarin" và "biomarin" đều khớp.
    any(...) trả về True nếu ít nhất một phần tử trong dãy là True.
    """
    text = (article.get("headline", "") + " " + article.get("summary", "")).lower()
    return any(k in text for k in keywords)


def trading_days():
    """
    Trả về danh sách ngày giao dịch của sàn Mỹ từ START tới END.
    pd.bdate_range = các ngày thứ 2 → thứ 6; sau đó bỏ các ngày lễ ở trên.
    """
    days = pd.bdate_range(START, END)
    return days[~days.isin(pd.to_datetime(NYSE_HOLIDAYS_2026))]   # ~ = phủ định (NOT)


def coverage(symbol, articles):
    """
    Đếm tin cho mỗi ngày giao dịch t.
    Quy ước: tin của ngày t gồm mọi tin đăng SAU ngày giao dịch trước đó và tới hết ngày t (giờ UTC).
    Như vậy tin đăng thứ 7, chủ nhật hay ngày lễ sẽ được tính cho ngày giao dịch kế tiếp,
    vì đó là ngày agent ra quyết định tiếp theo và sẽ đọc những tin này.

    Trả về một DataFrame: mỗi dòng là một ngày giao dịch, với cột n_all (mọi tin) và n_relevant (tin đúng công ty).
    """
    # Đổi thời điểm đăng (số giây Unix) thành ngày UTC cho từng bài
    rows = []
    for a in articles:
        d = datetime.fromtimestamp(a["datetime"], tz=timezone.utc).date()
        rows.append({"date": pd.Timestamp(d), "relevant": is_relevant(a, KEYWORDS[symbol])})
    df = pd.DataFrame(rows)

    tdays = trading_days()
    result = []
    prev = tdays[0] - pd.Timedelta(days=1)   # ngày giao dịch đầu: chỉ tính tin của chính ngày đó
    for t in tdays:
        # (df["date"] > prev) & (df["date"] <= t): chọn các bài có ngày nằm trong (prev, t]
        mask = (df["date"] > prev) & (df["date"] <= t) if len(df) else []
        sub = df[mask] if len(df) else df
        result.append({"date": t.date(),
                       "n_all": len(sub),
                       "n_relevant": int(sub["relevant"].sum()) if len(sub) else 0})
        prev = t
    return pd.DataFrame(result)


def longest_gap(flags):
    """
    Chuỗi dài nhất các giá trị False liên tiếp trong list flags.
    Ở đây flags[i] = True nếu ngày giao dịch thứ i có tin -> kết quả là số ngày giao dịch
    liên tiếp KHÔNG có tin dài nhất.
    """
    best = cur = 0
    for f in flags:
        cur = 0 if f else cur + 1   # gặp ngày có tin thì đếm lại từ 0
        best = max(best, cur)
    return best


if __name__ == "__main__":
    if not FINNHUB_KEY:
        raise SystemExit("No FINNHUB_API_KEY in .env")
    os.makedirs("data/probe", exist_ok=True)   # tạo thư mục nếu chưa có; exist_ok=True: có rồi thì thôi

    for sym in ["TSLA", "BMRN"]:
        print(f"\nFetching news for {sym} ...")
        arts = fetch_all(sym)
        cov = coverage(sym, arts)
        cov.to_csv(f"data/probe/coverage_{sym}.csv", index=False)   # lưu bảng từng ngày

        n = len(cov)
        has_all = (cov["n_all"] > 0)          # Series True/False cho từng ngày
        has_rel = (cov["n_relevant"] > 0)
        print(f"\n===== {sym}: {n} trading days, {len(arts)} articles in total =====")
        # .mean() của dãy True/False = tỉ lệ True (True tính là 1, False là 0)
        print(f"Days with >= 1 article         : {has_all.sum()}/{n} ({has_all.mean():.0%})")
        print(f"Days with >= 1 company article : {has_rel.sum()}/{n} ({has_rel.mean():.0%})")
        print(f"Median company articles per day: {cov['n_relevant'].median():.0f}")
        print(f"Longest run of days without company news: {longest_gap(has_rel.tolist())} days")