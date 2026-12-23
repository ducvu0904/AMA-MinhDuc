"""
agents/trade/data_view.py — dữ liệu thị trường mà các analyst của TradeAgent được xem.

Thay cho Toolkit + dataflows của TradingAgents: không gọi API, chỉ gom giá và tin từ observation của AMA.
Mỗi obs chỉ có 7 giá đóng cửa (tính cả hôm nay), nhưng DataView NHỚ mọi giá đã nhận từ đầu warm-up,
nên càng về sau càng đủ dữ liệu cho các chỉ báo dài (SMA50 cần 50 giá).

Ví dụ dùng:
    view = DataView()
    view.observe(obs)                # gọi mỗi ngày, theo đúng thứ tự thời gian
    print(view.price_table(7))
    print(view.indicator_table(7))
    print(view.news_block(5))
"""

import math

import pandas as pd
import stockstats

# Tên chỉ báo trong stockstats -> số giá đóng cửa tối thiểu để giá trị có nghĩa
INDICATORS = {
    "close_10_ema": 10,
    "close_50_sma": 50,
    "macd": 26,
    "macds": 34,
    "macdh": 34,
    "rsi": 15,
    "boll": 20,
    "boll_ub": 20,
    "boll_lb": 20,
}


class DataView:
    """
    Bộ nhớ giá và tin tức của một mã, chỉ gồm những gì agent đã được nhận tới hôm nay.

    Thuộc tính:
        prices: dict {ngày "YYYY-MM-DD": giá đóng cửa}, theo thứ tự thời gian.
        news: dict {ngày: bản tóm tắt tin hoặc None}. Chỉ có những ngày đã observe; các ngày cũ hơn
            (6 giá đầu tiên trong history_price của obs đầu tiên) có giá nhưng không có tin.
    """

    def __init__(self):
        """Tạo DataView rỗng."""
        self.prices = {}
        self.news = {}

    def observe(self, obs):
        """
        Gộp giá và tin của ngày obs["date"] vào bộ nhớ.

        Kiểm tra hết rồi mới ghi, nên khi assert báo lỗi thì bộ nhớ vẫn nguyên vẹn. Gọi lại cùng một ngày
        không đổi gì (bản đầu tiên được giữ). Giá của một ngày đã nhớ mà khác đi thì báo lỗi thay vì ghi đè:
        ghi đè sẽ lặng lẽ làm đổi chỉ báo của quá khứ.

        Tham số:
            obs: observation của AMA; chỉ đọc date, price, history_price, news (không đọc "future").
        """
        today = obs["date"]
        # history_price có dạng [[ngày, giá], ...]; thêm giá hôm nay (obs["price"]) để kiểm tra khớp nhau
        incoming = [(date, float(price)) for date, price in obs["history_price"]]
        incoming.append((today, float(obs["price"])))

        # Ngày dạng "YYYY-MM-DD" nên so sánh chuỗi cũng chính là so sánh thời gian
        last = max(self.prices, default="")
        assert last <= today, f"obs date {today} is before the last seen day {last}"

        merged = dict(self.prices)
        for date, price in sorted(incoming, key=lambda item: item[0]):
            assert date <= today, (
                f"history_price has a future day {date} (today is {today})"
            )
            assert math.isfinite(price) and price > 0, f"bad price for {date}: {price}"
            if date in merged:
                # math.isclose: bằng nhau với sai số rất nhỏ của số thực
                assert math.isclose(merged[date], price, rel_tol=1e-9), (
                    f"price for {date} changed from {merged[date]} to {price}"
                )
            else:
                assert date > last, f"history_price adds an old unseen day {date}"
                merged[date] = price

        self.prices = merged
        # setdefault: chỉ ghi khi ngày này chưa có trong dict
        self.news.setdefault(today, obs["news"])

    def price_table(self, n):
        """
        Bảng giá của n ngày giao dịch gần nhất, cũ nhất trước.

        Tham số:
            n: số ngày (>= 1). Chưa đủ n ngày thì in những ngày đang có.
        Trả về:
            str: các dòng "date | close | change vs previous day". Ngày đầu tiên được nhớ không có hôm trước
            nên % thay đổi là "n/a".
        """
        assert n >= 1, "n must be at least 1"
        days = list(self.prices.items())
        lines = ["date | close | change vs previous day"]
        for i in range(max(0, len(days) - n), len(days)):
            date, close = days[i]
            if i == 0:
                change = "n/a"
            else:
                # :+.2% -> nhân 100, giữ 2 chữ số thập phân, luôn ghi dấu + hoặc -
                change = f"{close / days[i - 1][1] - 1:+.2%}"
            lines.append(f"{date} | {close:.2f} | {change}")
        return "\n".join(lines)

    def _indicators(self):
        """
        Tính 9 chỉ báo trên TOÀN BỘ giá đã nhớ, rồi che những ô chưa đủ dữ liệu.

        Trả về:
            pd.DataFrame: mỗi hàng một ngày (cũ nhất trước), mỗi cột một chỉ báo; ô thiếu dữ liệu là NaN.
        """
        # stockstats cần cột "close"; các cột open/high/low/volume không cần cho 9 chỉ báo này
        frame = pd.DataFrame(
            {"close": list(self.prices.values())}, index=list(self.prices)
        )
        # wrap: biến DataFrame thường thành StockDataFrame; đọc cột "rsi" là thư viện tự tính RSI
        stock = stockstats.wrap(frame)
        result = pd.DataFrame(index=frame.index)
        for name, min_closes in INDICATORS.items():
            values = stock[name].to_numpy(dtype=float, copy=True)
            # Khi thiếu ngày, stockstats vẫn trả số (tính trên phần đang có) -> tự che.
            # Hàng thứ i (đếm từ 0) có i + 1 giá, nên đủ dữ liệu từ hàng min_closes - 1
            values[: min_closes - 1] = float("nan")
            result[name] = values
        return result

    def indicator_table(self, n):
        """
        Bảng 9 chỉ báo của n ngày giao dịch gần nhất, cũ nhất trước.

        Tham số:
            n: số ngày (>= 1). Chưa đủ n ngày thì in những ngày đang có.
        Trả về:
            str: dòng đầu là "date | <tên chỉ báo> | ...", mỗi dòng sau một ngày; thiếu dữ liệu ghi "n/a".
        """
        assert n >= 1, "n must be at least 1"
        lines = [" | ".join(["date", *INDICATORS])]
        if self.prices:
            # tail(n): n hàng cuối; iterrows(): duyệt từng hàng, cho ra (ngày, các giá trị)
            for date, row in self._indicators().tail(n).iterrows():
                # MACD nhỏ hơn giá nhiều lần nên giữ 3 chữ số thập phân, còn lại 2
                cells = [
                    "n/a"
                    if math.isnan(value)
                    else f"{value:.{3 if name.startswith('macd') else 2}f}"
                    for name, value in row.items()
                ]
                lines.append(" | ".join([date, *cells]))
        return "\n".join(lines)

    def news_block(self, n):
        """
        Tin của n ngày giao dịch gần nhất ĐÃ OBSERVE, mới nhất trước.

        Tham số:
            n: số ngày (>= 1). Ngày không có bản tóm tắt vẫn được liệt kê và tính vào n.
        Trả về:
            str: mỗi ngày một đoạn "[ngày]" + xuống dòng + nội dung, các đoạn cách nhau một dòng trống.
        """
        assert n >= 1, "n must be at least 1"
        if not self.news:
            return "No news available."
        # list(...)[-n:] lấy n ngày cuối; [::-1] đảo ngược để ngày mới nhất lên đầu
        recent = list(self.news.items())[-n:][::-1]
        return "\n\n".join(
            f"[{date}]\n{text or 'No news available.'}" for date, text in recent
        )

    def state_dict(self):
        """
        Trả về:
            dict {"prices", "news"} để lưu bằng pickle. Là bản sao, nên DataView đổi tiếp cũng không ảnh hưởng.
        """
        # Khoá và giá trị đều là str/float/None (không sửa được tại chỗ) nên dict(...) là đủ, không cần deepcopy
        return {"prices": dict(self.prices), "news": dict(self.news)}

    def load_state_dict(self, state):
        """
        Khôi phục bộ nhớ từ kết quả của state_dict().

        Tham số:
            state: dict {"prices", "news"}; được sao chép, không giữ tham chiếu tới dict gốc.
        """
        self.prices = dict(state["prices"])
        self.news = dict(state["news"])
