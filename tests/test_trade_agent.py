"""
Test của TradeAgent (mục 8 trong TradeAgent_plan.md). Không cần mạng, GPU hay model thật:
LLM được thay bằng hàm giả tất định, embedder là "hashing".

    A. DataView    B. SituationMemory    C. graph 12 vai trò    D. không lộ tương lai
    E. đọc quyết định, đếm lời gọi, lưu/đọc trạng thái    F. chạy qua run_backtest.py và evaluate.py

Cách chạy (đứng ở thư mục ama/):
    python tests/test_trade_agent.py
"""

import contextlib
import copy
import datetime
import hashlib
import io
import itertools
import json
import os
import pickle
import random
import re
import string
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

# Cho phép import agents/... khi chạy file này từ thư mục gốc của repo
sys.path.insert(0, os.getcwd())

import evaluate
import run_backtest
from agents.investor.embedder import make_embedder
from agents.trade import prompts as P
from agents.trade.agent import NO_REPORT_TEXT, TradeAgent
from agents.trade.data_view import INDICATORS, DataView
from agents.trade.graph import (
    MEMORY_NAMES,
    ROLES,
    TradeState,
    parse_trader_action,
    run_graph,
)
from agents.trade.memory import SituationMemory
from agents.trade.prompts import NOT_SPOKEN_TEXT
from agents.trade.reflector import COMPONENTS, POSITION_OF
from core import llm_client
from core.base_agent import ask_decision, format_system, parse_decision
from core.prompts import DECISION_SYSTEM

DATASETS = ["data/processed/dataset/BMRN.json", "data/processed/dataset/TSLA.json"]
# Ngày warm-up (đếm từ 1) đầu tiên có đủ dữ liệu, theo mục 4.3 của plan
FIRST_VALID_DAY = {
    "close_10_ema": 4,
    "rsi": 9,
    "boll": 14,
    "boll_ub": 14,
    "boll_lb": 14,
    "macd": 20,
    "macds": 28,
    "macdh": 28,
    "close_50_sma": 44,
}


def make_view_obs(n_days, seed=0):
    """Tự sinh n_days obs; mỗi obs có 7 giá tính cả hôm nay. Tin là None ở mỗi ngày thứ ba."""
    rng = random.Random(seed)
    price, closes = 100.0, []
    for i in range(n_days + 6):
        price *= 1 + rng.uniform(-0.03, 0.03)
        closes.append([f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}", round(price, 2)])
    return [
        {
            "date": closes[i][0],
            "symbol": "TEST",
            "price": closes[i][1],
            "history_price": closes[i - 6 : i + 1],
            "news": None if i % 3 == 0 else f"news of day {i}",
        }
        for i in range(6, n_days + 6)
    ]


def rows(table):
    """Đổi bảng chữ thành list dict {tên cột: ô}."""
    header, *body = [line.split(" | ") for line in table.split("\n")]
    return [dict(zip(header, cells, strict=True)) for cells in body]


def ema(values, span):
    """EMA có trọng số chuẩn hoá (kiểu adjust=True của pandas), viết tay để đối chiếu."""
    decay, top, bottom, out = 1 - 2 / (span + 1), 0.0, 0.0, []
    for value in values:
        top, bottom = top * decay + value, bottom * decay + 1
        out.append(top / bottom)
    return out


def expected_indicators(closes):
    """Tính 9 chỉ báo của ngày cuối bằng Python thuần, không qua stockstats."""
    last20 = closes[-20:]
    mean = sum(last20) / 20
    std = (sum((c - mean) ** 2 for c in last20) / 20) ** 0.5
    macd = [a - b for a, b in zip(ema(closes, 12), ema(closes, 26), strict=True)]
    signal = ema(macd, 9)[-1]
    # RSI: trung bình trượt kiểu Wilder (alpha = 1/14, tức span = 27); ngày đầu có thay đổi bằng 0
    moves = [0.0] + [b - a for a, b in itertools.pairwise(closes)]
    up = ema([max(m, 0) for m in moves], 27)[-1]
    down = ema([max(-m, 0) for m in moves], 27)[-1]
    return {
        "close_10_ema": ema(closes, 10)[-1],
        "close_50_sma": sum(closes[-50:]) / 50,
        "macd": macd[-1],
        "macds": signal,
        "macdh": macd[-1] - signal,
        "rsi": 100 * up / (up + down),
        "boll": mean,
        "boll_ub": mean + 2 * std,
        "boll_lb": mean - 2 * std,
    }


class TestDataView(unittest.TestCase):
    """Test A trong mục 8 của plan."""

    @classmethod
    def setUpClass(cls):
        """Chuẩn bị dữ liệu: một chuỗi tự sinh và các dataset thật (nếu có trên máy)."""
        cls.series = {"synthetic": make_view_obs(80)}
        for path in DATASETS:
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    cls.series[path] = json.load(f)

    def view_after(self, observations):
        """DataView đã observe lần lượt mọi obs."""
        view = DataView()
        for obs in observations:
            view.observe(obs)
        return view

    def test_all_indicators_match_hand_calculation(self):
        """Cả 9 chỉ báo khớp công thức viết tay; SMA50 bằng trung bình 50 giá cuối."""
        for name, series in self.series.items():
            with self.subTest(name):
                view = self.view_after(series)
                last = rows(view.indicator_table(1))[0]
                self.assertEqual(last["date"], series[-1]["date"])
                expected = expected_indicators(list(view.prices.values()))
                self.assertEqual(set(expected), set(INDICATORS))
                for key, value in expected.items():
                    # Bảng đã làm tròn 2 hoặc 3 chữ số thập phân
                    self.assertAlmostEqual(float(last[key]), value, delta=0.00501)

    def test_first_valid_day_and_masking(self):
        """Trước ngày đủ dữ liệu là "n/a", từ ngày đó trở đi là số."""
        for name, series in self.series.items():
            with self.subTest(name):
                view, first = DataView(), {}
                for day, obs in enumerate(series, start=1):
                    view.observe(obs)
                    self.assertEqual(len(view.prices), day + 6)
                    for key, cell in rows(view.indicator_table(1))[0].items():
                        if key == "date":
                            continue
                        if cell != "n/a":
                            first.setdefault(key, day)
                        self.assertEqual(cell == "n/a", day < FIRST_VALID_DAY[key])
                self.assertEqual(first, FIRST_VALID_DAY)

    def test_later_days_do_not_change_past_rows(self):
        """Hàng của ngày k giống hệt dù tính ngay hôm đó hay sau khi có thêm ngày."""
        for name, series in self.series.items():
            with self.subTest(name):
                view, prices, indicators = DataView(), {}, {}
                for obs in series:
                    view.observe(obs)
                    prices[obs["date"]] = rows(view.price_table(1))[0]
                    indicators[obs["date"]] = rows(view.indicator_table(1))[0]
                n = len(series)
                self.assertEqual(rows(view.price_table(n)), list(prices.values()))
                self.assertEqual(
                    rows(view.indicator_table(n)), list(indicators.values())
                )

    def test_observe_is_idempotent(self):
        """Observe lần hai cùng ngày không đổi gì; obs cũng không bị sửa."""
        for name, series in self.series.items():
            with self.subTest(name):
                view, original = self.view_after(series[:30]), copy.deepcopy(series[29])
                before = view.state_dict()
                view.observe(series[29])
                view.observe({**series[29], "news": "another text"})
                self.assertEqual(view.state_dict(), before)
                self.assertEqual(series[29], original)

    def test_bad_obs_fails_and_changes_nothing(self):
        """Ngày lùi, ngày tương lai, giá mâu thuẫn, giá hỏng: báo lỗi và bộ nhớ nguyên vẹn."""
        series = self.series["synthetic"]
        view = self.view_after(series[:20])
        before, today, tomorrow = view.state_dict(), series[19], series[20]
        changed = [[d, p + 1] for d, p in tomorrow["history_price"][:-1]]
        bad = {
            "out of order": series[18],
            "future day": {**today, "history_price": tomorrow["history_price"]},
            "changed past price": {
                **tomorrow,
                "history_price": changed + tomorrow["history_price"][-1:],
            },
            "price differs from history": {**tomorrow, "price": 1.0},
            "old unseen day": {
                **tomorrow,
                "history_price": [["2025-12-01", 90.0]] + tomorrow["history_price"],
            },
            "nan price": {
                **tomorrow,
                "price": float("nan"),
                "history_price": tomorrow["history_price"][:-1],
            },
        }
        for name, obs in bad.items():
            with self.subTest(name):
                with self.assertRaises(AssertionError):
                    view.observe(obs)
                self.assertEqual(view.state_dict(), before)

    def test_future_field_is_ignored(self):
        """Nội dung obs["future"] không bao giờ vào bộ nhớ."""
        obs = self.series["synthetic"][0]
        future = {"next_date": "2027-01-01", "next_price": 987.65, "next_return": 1.0}
        self.assertEqual(
            self.view_after([{**obs, "future": future}]).state_dict(),
            self.view_after([obs]).state_dict(),
        )

    def test_price_table(self):
        """% thay đổi so với hôm trước, kể cả khi hôm trước nằm ngoài bảng; ngày đầu là n/a."""
        view = DataView()
        history = [["2026-01-01", 100.0], ["2026-01-02", 110.0], ["2026-01-05", 99.0]]
        view.observe(
            {"date": "2026-01-05", "price": 99.0, "history_price": history, "news": ""}
        )
        header = "date | close | change vs previous day"
        self.assertEqual(
            view.price_table(2),
            f"{header}\n2026-01-02 | 110.00 | +10.00%\n2026-01-05 | 99.00 | -10.00%",
        )
        self.assertEqual(
            view.price_table(9).split("\n")[1], "2026-01-01 | 100.00 | n/a"
        )

    def test_news_block(self):
        """Mới nhất trước, đúng n ngày đã observe, None thành "No news available."."""
        series = self.series["synthetic"]
        # Ngày đầu: có 7 giá nhưng chỉ 1 ngày tin (tin là None)
        self.assertEqual(
            self.view_after(series[:1]).news_block(5),
            f"[{series[0]['date']}]\nNo news available.",
        )
        view = self.view_after(series[:10])
        expected = [
            f"[{obs['date']}]\n{obs['news'] or 'No news available.'}"
            for obs in series[9:4:-1]
        ]
        self.assertEqual(view.news_block(5), "\n\n".join(expected))

    def test_empty_view(self):
        """Chưa observe gì: bảng chỉ có tiêu đề, tin báo không có."""
        view = DataView()
        self.assertEqual(rows(view.price_table(7)), [])
        self.assertEqual(rows(view.indicator_table(7)), [])
        self.assertEqual(view.news_block(5), "No news available.")

    def test_state_round_trip(self):
        """Lưu bằng pickle rồi đọc lại, chạy tiếp cho kết quả giống hệt; không dùng chung dict."""
        for name, series in self.series.items():
            with self.subTest(name):
                view = self.view_after(series[:50])
                state = view.state_dict()
                saved = pickle.dumps(state)
                restored = DataView()
                restored.load_state_dict(state)
                view.observe(series[50])
                # view chạy tiếp: state đã lấy và bản khôi phục không được đổi theo
                self.assertEqual(state, pickle.loads(saved))
                self.assertEqual(restored.state_dict(), pickle.loads(saved))
                restored = DataView()
                restored.load_state_dict(pickle.loads(saved))
                restored.observe(series[50])
                self.assertEqual(restored.state_dict(), view.state_dict())
                self.assertEqual(restored.indicator_table(7), view.indicator_table(7))
                self.assertEqual(restored.news_block(5), view.news_block(5))


class TestSituationMemory(unittest.TestCase):
    """Test B: thứ tự top-k, memory rỗng, lưu/đọc lại, không dùng chung dữ liệu."""

    def make_memory(self):
        """Ba bài học có cosine với [1, 0] lần lượt là 0, 1 và 0.6."""
        memory = SituationMemory()
        memory.add(np.array([0.0, 2.0]), "far", "2026-06-01")
        memory.add(np.array([5.0, 0.0]), "same", "2026-06-02")
        memory.add(np.array([3.0, 4.0]), "near", "2026-06-03")
        return memory

    def test_top_k_order(self):
        """Lấy đúng k mục, cosine giảm dần, không phụ thuộc độ dài vector."""
        hits = self.make_memory().query(np.array([10.0, 0.0]), 2)
        self.assertEqual(
            hits,
            [
                {"date": "2026-06-02", "lesson": "same", "similarity": 1.0},
                {"date": "2026-06-03", "lesson": "near", "similarity": 0.6},
            ],
        )

    def test_similarity_is_python_float(self):
        """similarity là float của Python (không phải số numpy), kể cả với vector float32."""
        hit = self.make_memory().query(np.array([1.0, 0.0], dtype=np.float32), 1)[0]
        self.assertIs(type(hit["similarity"]), float)

    def test_empty_memory(self):
        """Chưa có bài học thì trả list rỗng; k = 0 cũng vậy."""
        self.assertEqual(SituationMemory().query(np.array([1.0, 0.0]), 2), [])
        self.assertEqual(self.make_memory().query(np.array([1.0, 0.0]), 0), [])

    def test_k_larger_than_size(self):
        """k lớn hơn số bài học thì trả tất cả."""
        hits = self.make_memory().query(np.array([1.0, 0.0]), 10)
        self.assertEqual([h["lesson"] for h in hits], ["same", "near", "far"])

    def test_ties_keep_insertion_order(self):
        """Bằng điểm nhau thì mục thêm trước đứng trước, mọi lần gọi như nhau."""
        memory = SituationMemory()
        vector = np.random.default_rng(0).normal(size=256)
        for i in range(20):
            memory.add(vector * (i + 1), f"lesson {i}", f"2026-06-{i + 1:02d}")
        for _ in range(3):
            hits = memory.query(vector, 5)
            self.assertEqual(
                [h["lesson"] for h in hits], [f"lesson {i}" for i in range(5)]
            )

    def test_state_round_trip(self):
        """Lưu bằng pickle rồi đọc lại: truy vấn và state giống hệt."""
        embedder = make_embedder("hashing")
        texts = ["tesla deliveries beat", "tesla recall news", "rates and inflation"]
        memory = SituationMemory()
        for i, vector in enumerate(embedder.encode(texts)):
            memory.add(vector, texts[i], f"2026-06-0{i + 1}")
        restored = SituationMemory()
        restored.add(np.ones(3), "old content must be replaced", "2026-01-01")
        restored.load_state_dict(pickle.loads(pickle.dumps(memory.state_dict())))

        query = embedder.encode(["tesla deliveries news"])[0]
        self.assertEqual(len(restored), 3)
        self.assertEqual(restored.query(query, 3), memory.query(query, 3))
        for a, b in zip(memory.items, restored.items):
            np.testing.assert_array_equal(a["vector"], b["vector"])

    def test_no_shared_references(self):
        """Sửa vector đầu vào, kết quả truy vấn hay state đã lưu đều không làm memory đổi."""
        query = np.array([1.0, 0.0])
        vector = np.array([1.0, 0.0])
        memory = SituationMemory()
        memory.add(vector, "original", "2026-06-01")
        expected = memory.query(query, 5)

        vector[:] = [0.0, 1.0]
        memory.query(query, 5)[0]["lesson"] = "changed"
        state = memory.state_dict()
        restored = SituationMemory()
        restored.load_state_dict(state)
        state["items"][0]["vector"][:] = 0.0
        state["items"][0]["lesson"] = "changed"
        state["items"].append("junk")

        self.assertEqual(memory.query(query, 5), expected)
        self.assertEqual(restored.query(query, 5), expected)
        restored.add(query, "second", "2026-06-02")
        self.assertEqual(len(memory), 1)
        self.assertEqual(len(SituationMemory()), 0)

    def test_bad_vectors(self):
        """Vector 0 cho cosine 0; sai số chiều hoặc có NaN thì báo lỗi."""
        memory = self.make_memory()
        self.assertEqual(memory.query(np.zeros(2), 1)[0]["similarity"], 0.0)
        for bad in (np.ones(3), np.ones((1, 2)), np.array([np.nan, 1.0])):
            with self.assertRaises(ValueError):
                memory.add(bad, "bad", "2026-06-04")
            with self.assertRaises(ValueError):
                memory.query(bad, 1)


REPORTS = {"market_report", "sentiment_report", "news_report", "fundamentals_report"}
BASE = {"symbol", "date"}
DEBATE = BASE | {"debate_words"}
RISK = REPORTS | {"trader_plan", "risk_history"}

# Tên mẫu -> đúng tập chỗ trống phải có
EXPECTED = {
    "MARKET_SYSTEM": BASE | {"report_words"},
    "MARKET_USER": BASE | {"price_table", "indicator_table"},
    "SENTIMENT_SYSTEM": BASE | {"report_words"},
    "SENTIMENT_USER": BASE | {"news_block"},
    "NEWS_SYSTEM": BASE | {"report_words"},
    "NEWS_USER": BASE | {"news_block"},
    "FUNDAMENTALS_SYSTEM": BASE | {"report_words"},
    "FUNDAMENTALS_USER": BASE | {"profile", "news_block"},
    "BULL_SYSTEM": DEBATE,
    "BULL_USER": REPORTS | {"debate_history", "last_bear", "lessons_block"},
    "BEAR_SYSTEM": DEBATE,
    "BEAR_USER": REPORTS | {"debate_history", "last_bull", "lessons_block"},
    "RESEARCH_MANAGER_SYSTEM": DEBATE,
    "RESEARCH_MANAGER_USER": {"debate_history", "lessons_block"},
    "TRADER_SYSTEM": DEBATE | {"lessons_block"},
    "TRADER_USER": {"symbol", "investment_plan", "trading_context"},
    "RISKY_SYSTEM": DEBATE,
    "RISKY_USER": RISK | {"last_safe", "last_neutral"},
    "SAFE_SYSTEM": DEBATE,
    "SAFE_USER": RISK | {"last_risky", "last_neutral"},
    "NEUTRAL_SYSTEM": DEBATE,
    "NEUTRAL_USER": RISK | {"last_risky", "last_safe"},
    "RISK_JUDGE_USER": DEBATE
    | {"trader_plan", "trading_context", "risk_history", "lessons_block"},
    "REFLECTION_SYSTEM": BASE | {"reflection_words"},
    "REFLECTION_USER": REPORTS
    | {
        "component",
        "final_action",
        "price_change",
        "position_return",
        "component_text",
    },
}
MEMORY_ROLES = {
    "bull": ("BULL_SYSTEM", "BULL_USER"),
    "bear": ("BEAR_SYSTEM", "BEAR_USER"),
    "research_manager": ("RESEARCH_MANAGER_SYSTEM", "RESEARCH_MANAGER_USER"),
    "trader": ("TRADER_SYSTEM", "TRADER_USER"),
    "risk_judge": ("RISK_JUDGE_USER",),
}
ANALYSTS = ("MARKET", "SENTIMENT", "NEWS", "FUNDAMENTALS")
FORBIDDEN = re.compile(
    r"eodhd|finnhub|reddit|yfin|simfin|stockstats|google|openai|\bget_\w+|\btools? (?:call|name)|"
    r"provided tools|following tools|close_200_sma|\batr\b|vwma|stochrsi",
    re.IGNORECASE,
)
MEMORY_WORDS = re.compile(
    r"\bpast\b|lesson|reflection|mistake|misjudg|\blearn", re.IGNORECASE
)
LESSONS = [
    {"date": "2026-08-03", "lesson": "Lesson: use {braces} safely.", "similarity": 0.9},
    {"date": "2026-08-04", "lesson": "Lesson: second one.", "similarity": 0.5},
]


def fields(template):
    """Tập tên chỗ trống của một mẫu. string.Formatter().parse tách mẫu thành các đoạn (chữ, tên chỗ trống, ...)."""
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


def fill(name, **overrides):
    """Điền một mẫu bằng giá trị giả <tên>, trừ các tên có trong overrides."""
    template = getattr(P, name)
    return template.format(**{f: overrides.get(f, f"<{f}>") for f in fields(template)})


class TestPrompts(unittest.TestCase):
    def test_all_templates_listed(self):
        found = {n for n in dir(P) if re.fullmatch(r"[A-Z][A-Z_]*_(SYSTEM|USER)", n)}
        self.assertEqual(found, set(EXPECTED))

    def test_placeholders(self):
        for name, expected in EXPECTED.items():
            with self.subTest(name):
                self.assertEqual(fields(getattr(P, name)), expected)
                text = fill(name)
                self.assertNotRegex(text, r"[{}]")
                for f in expected:
                    self.assertIn(f"<{f}>", text)

    def test_no_forbidden_words(self):
        for name in EXPECTED:
            with self.subTest(name):
                self.assertIsNone(FORBIDDEN.search(fill(name)))

    def test_shared_context(self):
        for name in EXPECTED:
            if name.endswith("_SYSTEM") or name == "RISK_JUDGE_USER":
                with self.subTest(name):
                    self.assertTrue(getattr(P, name).startswith(P.AMA_CONTEXT))
                    self.assertIn("Do not invent numbers", getattr(P, name))
        self.assertNotRegex(P.AMA_CONTEXT.lower(), r"\b(buy|sell|hold|long|short)\b")

    def test_action_definitions(self):
        self.assertIn(P.ACTION_DEFINITIONS, DECISION_SYSTEM)
        self.assertIn(P.ACTION_DEFINITIONS, P.RESEARCH_MANAGER_SYSTEM)
        self.assertIn(P.ACTION_DEFINITIONS, P.TRADER_SYSTEM)

    def test_analysts(self):
        for role in ANALYSTS:
            system = getattr(P, f"{role}_SYSTEM")
            self.assertNotIn("FINAL TRANSACTION", system + getattr(P, f"{role}_USER"))
            self.assertIn("Markdown table of at most 5 rows", system)
        listed = set(
            re.findall(
                r"^- (\w+): ", P.MARKET_SYSTEM.removeprefix(P.AMA_CONTEXT), re.MULTILINE
            )
        )
        self.assertEqual(
            listed,
            {
                "close_10_ema",
                "close_50_sma",
                "macd",
                "macds",
                "macdh",
                "rsi",
                "boll",
                "boll_ub",
                "boll_lb",
            },
        )
        self.assertIn('"n/a"', P.MARKET_SYSTEM)
        self.assertIn("no direct social media source", P.SENTIMENT_SYSTEM)
        self.assertIn("No data available for:", P.FUNDAMENTALS_SYSTEM)

    def test_final_lines(self):
        self.assertEqual(
            P.TRADER_USER.splitlines()[-1],
            "FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**",
        )
        last = P.RISK_JUDGE_USER.splitlines()[-1]
        self.assertEqual(last, DECISION_SYSTEM.splitlines()[-1])
        # Model chép nguyên mẫu thì không được đọc thành BUY
        self.assertIsNone(parse_decision(last))

    def test_empty_memory_leaves_no_trace(self):
        self.assertEqual(P.lessons_block([], "bull"), "")
        context = P.trading_context(
            {"date": "2026-08-05", "price": 1.0, "history_price": []}, [], 0
        )
        for role, names in MEMORY_ROLES.items():
            block = P.lessons_block([], role)
            for name in names:
                with self.subTest(name):
                    text = fill(name, lessons_block=block, trading_context=context)
                    self.assertIsNone(MEMORY_WORDS.search(text))
                    self.assertNotIn("4. **", text)

    def test_lessons_block(self):
        for role, names in MEMORY_ROLES.items():
            block = P.lessons_block(LESSONS, role)
            text = "\n".join(fill(n, lessons_block=block) for n in names)
            with self.subTest(role):
                self.assertRegex(block, r"past")
                self.assertLess(text.index("2026-08-03"), text.index("2026-08-04"))
                self.assertIn("use {braces} safely.", text)
        self.assertIn("4. **Learn", P.lessons_block(LESSONS, "risk_judge"))

    def test_first_speaker(self):
        for empty in ("", None, "  \n"):
            self.assertEqual(P.text_or_notice(empty), P.NOT_SPOKEN_TEXT)
        self.assertEqual(P.text_or_notice("Bear Analyst: x"), "Bear Analyst: x")
        for name in ("BULL", "BEAR"):
            self.assertIn("do not invent their", getattr(P, f"{name}_SYSTEM"))
        for name in ("RISKY", "SAFE", "NEUTRAL"):
            self.assertIn("do not hallucinate", getattr(P, f"{name}_SYSTEM"))

    def test_trading_context(self):
        days = [f"2026-08-{d:02d}" for d in range(1, 11)]
        obs = {
            "date": days[-1],
            "price": 109.0,
            "history_price": [[d, 100.0 + i] for i, d in enumerate(days)][-7:],
        }
        text = P.trading_context(obs, [], 0)
        self.assertIn(P.NO_ACTIONS_TEXT, text)
        self.assertIn("flat", text)
        self.assertIn("Closing price on 2026-08-10: 109.00", text)
        self.assertEqual(len(re.findall(r"^  2026-.*\d\.\d\d$", text, re.MULTILINE)), 7)

        history = [{"date": d, "action": "BUY"} for d in days[:8]]
        history.append({"date": days[8], "action": "SELL"})
        text = P.trading_context(obs, history, -1)
        shown = re.findall(r"^  (\S+): (?:BUY|SELL|HOLD)$", text, re.MULTILINE)
        self.assertEqual(shown, days[2:9])
        self.assertIn("short", text)

    def test_reflection(self):
        text = fill("REFLECTION_USER", component="Bear Analyst", price_change="-1.50%")
        self.assertIn("Component under review: Bear Analyst", text)
        self.assertIn("-1.50%", text)
        for part in ("1. Reasoning", "2. Improvement", "3. Summary", "4. Query"):
            self.assertIn(part, P.REFLECTION_SYSTEM)
        self.assertIn("A Hold earns zero return by design", P.REFLECTION_SYSTEM)
        self.assertNotIn("favored", P.REFLECTION_SYSTEM)
        self.assertIn(
            "If it recommended Hold, do not label it correct or incorrect.",
            P.REFLECTION_SYSTEM,
        )
        # Không còn câu nào chấm đúng/sai theo lợi nhuận, hoặc ví dụ đổi HOLD thành BUY
        for part in ("increase in returns", "maximize returns", "HOLD to BUY"):
            self.assertNotIn(
                part.lower(), (P.REFLECTION_SYSTEM + P.REFLECTION_USER).lower()
            )


class CountingMemory(SituationMemory):
    """SituationMemory ghi lại k của mỗi lần query, để đếm số lần truy vấn."""

    def __init__(self):
        super().__init__()
        self.queries = []

    def query(self, vector, k):
        self.queries.append(k)
        return super().query(vector, k)


class TestGraph(unittest.TestCase):
    """Test C: thứ tự, số lời gọi, memory riêng, nội dung mà từng vai trò nhận."""

    def run_day(self, rounds=1, with_lessons=False, obs_extra=None):
        """
        Chạy một ngày với LLM giả. Câu trả lời thứ n của vai X là "<X-reply-n>", nên tìm chuỗi này trong prompt
        là biết vai nào được đọc gì. Kết quả: self.calls = list (role, system, user), self.state, self.memories.
        """
        self.calls, self.embedded = [], []
        obs = {
            "symbol": "BMRN",
            "date": "2026-06-03",
            "price": 103.0,
            "history_price": [
                ["2026-06-01", 101.0],
                ["2026-06-02", 102.0],
                ["2026-06-03", 103.0],
            ],
            "news": "Drug {approved} news.",
            **(obs_extra or {}),
        }
        self.cfg = {
            "max_debate_rounds": rounds,
            "max_risk_rounds": rounds,
            "memory_top_k": 2,
            "news_days": 5,
            "report_words": 250,
            "debate_words": 150,
        }
        self.memories = {name: CountingMemory() for name in MEMORY_NAMES}
        if with_lessons:
            for name, memory in self.memories.items():
                for i in range(3):
                    memory.add([1.0, i], f"<{name}-lesson-{i}>", f"2026-05-0{i + 1}")

        def ask(role, system, user):
            self.calls.append((role, system, user))
            return f"<{role}-reply-{self.roles_called().count(role)}>"

        def decide(system, user):
            self.calls.append(("risk_judge", system, user))
            return {"action": "SELL", "raw": "[Decision]: Sell", "parse_ok": True}

        def embed(text):
            self.embedded.append(text)
            return np.array([1.0, 0.0])

        view = DataView()
        view.observe({k: v for k, v in obs.items() if k != "future"})
        history = [{"date": "2026-06-02", "action": "BUY"}]
        self.state = TradeState(obs, "Profile {of} BMRN.", history, 1, embed)
        result = run_graph(self.state, view, self.memories, ask, decide, self.cfg)
        self.assertIs(result, self.state)

    def roles_called(self):
        """Tên các vai trò theo thứ tự đã gọi."""
        return [role for role, _, _ in self.calls]

    def prompts_of(self, role):
        """Các prompt (system + user) của một vai trò, theo thứ tự gọi."""
        return [f"{s}\n{u}" for r, s, u in self.calls if r == role]

    def test_order_one_round(self):
        """Một vòng: 12 lời gọi, đúng thứ tự."""
        self.run_day()
        self.assertEqual(self.roles_called(), list(ROLES))
        self.assertEqual(len(self.calls), 12)

    def test_order_two_rounds(self):
        """Hai vòng mỗi cuộc tranh luận: 17 lời gọi."""
        self.run_day(rounds=2)
        expected = (
            list(ROLES[:4])
            + ["bull", "bear"] * 2
            + ["research_manager", "trader"]
            + ["risky", "safe", "neutral"] * 2
            + ["risk_judge"]
        )
        self.assertEqual(self.roles_called(), expected)
        self.assertEqual(len(self.calls), 17)

    def test_analyst_inputs(self):
        """Market nhận hai bảng; ba analyst còn lại nhận tin; chỉ Fundamentals nhận profile."""
        self.run_day()
        self.assertIn("2026-06-03 | 103.00 | +0.98%", self.prompts_of("market")[0])
        self.assertIn("date | close_10_ema", self.prompts_of("market")[0])
        for role in ("sentiment", "news", "fundamentals"):
            self.assertIn("Drug {approved} news.", self.prompts_of(role)[0])
        for role in ROLES[:4]:
            has_profile = "Profile {of} BMRN." in self.prompts_of(role)[0]
            self.assertEqual(has_profile, role == "fundamentals")

    def test_one_embedding_and_one_query_each(self):
        """Dù tranh luận hai vòng, mỗi ngày chỉ tính embedding một lần và hỏi mỗi memory một lần."""
        self.run_day(rounds=2, with_lessons=True)
        situation = "\n\n".join(f"<{role}-reply-1>" for role in ROLES[:4])
        self.assertEqual(self.embedded, [situation])
        self.assertEqual(self.state.situation, situation)
        for name, memory in self.memories.items():
            self.assertEqual(memory.queries, [2], name)
            self.assertEqual(
                self.state.retrieved[name],
                [
                    {
                        "date": "2026-05-01",
                        "lesson": f"<{name}-lesson-0>",
                        "similarity": 1.0,
                    },
                    {
                        "date": "2026-05-02",
                        "lesson": f"<{name}-lesson-1>",
                        "similarity": 0.707107,
                    },
                ],
            )

    def test_own_memory_only(self):
        """Mỗi vai trò có memory thấy đúng 2 bài học của mình ở mọi lượt, và không thấy của ai khác."""
        self.run_day(rounds=2, with_lessons=True)
        for role, system, user in self.calls:
            for name in MEMORY_NAMES:
                for i in range(3):
                    count = f"{system}\n{user}".count(f"<{name}-lesson-{i}>")
                    expected = 1 if role == name and i < 2 else 0
                    self.assertEqual(count, expected, (role, name, i))

    def test_empty_memory_has_no_lesson_text(self):
        """Memory rỗng: không prompt nào còn chữ nói về bài học hay sai lầm quá khứ."""
        self.run_day()
        self.assertEqual(self.state.retrieved, {name: [] for name in MEMORY_NAMES})
        for role, system, user in self.calls:
            text = f"{system}\n{user}".lower()
            for phrase in ("lesson", "reflections", "past mistakes", "mistakes you"):
                self.assertNotIn(phrase, text, role)

    def test_risk_judge_inputs(self):
        """Risk Judge nhận trader_plan thật (không phải investment_plan); tình huống có fundamentals thật."""
        self.run_day()
        _, system, user = self.calls[-1]
        self.assertEqual(system, format_system(self.state.obs))
        self.assertIn("**Trader's Original Plan:**\n<trader-reply-1>", user)
        self.assertNotIn("<research_manager-reply-1>", user)
        for name in ("Risky", "Safe", "Neutral"):
            self.assertIn(f"{name} Analyst: <{name.lower()}-reply-1>", user)
        self.assertEqual(self.state.fundamentals_report, "<fundamentals-reply-1>")
        self.assertIn("<fundamentals-reply-1>", self.state.situation)
        self.assertEqual(self.state.decision["action"], "SELL")

    def test_trading_context_only_for_trader_and_judge(self):
        """Chỉ Trader và Risk Judge thấy hành động gần nhất và vị thế."""
        self.run_day()
        for role in ROLES:
            text = self.prompts_of(role)[0]
            expected = role in ("trader", "risk_judge")
            self.assertEqual("Your current position: long (+1)" in text, expected, role)
            self.assertEqual("2026-06-02: BUY" in text, expected, role)

    def test_plans_flow(self):
        """Research Manager đọc tranh luận, Trader đọc investment_plan, ba vai risk đọc trader_plan."""
        self.run_day()
        self.assertIn(
            "Bull Analyst: <bull-reply-1>\nBear Analyst: <bear-reply-1>",
            self.prompts_of("research_manager")[0],
        )
        self.assertIn("<research_manager-reply-1>", self.prompts_of("trader")[0])
        for role in ("risky", "safe", "neutral"):
            self.assertIn("<trader-reply-1>", self.prompts_of(role)[0])

    def test_last_arguments(self):
        """last_* là lượt GẦN NHẤT của đối phương; người nói đầu tiên thấy câu báo chưa ai nói."""
        self.run_day(rounds=2)

        def check(role, turn, label, expected):
            self.assertIn(f"{label}: {expected}\n", self.prompts_of(role)[turn - 1])

        def said(name, turn):
            return f"{name} Analyst: <{name.lower()}-reply-{turn}>"

        check("bull", 1, "Last bear argument", NOT_SPOKEN_TEXT)
        check("bear", 1, "Last bull argument", said("Bull", 1))
        check("bull", 2, "Last bear argument", said("Bear", 1))
        check("bear", 2, "Last bull argument", said("Bull", 2))

        risky, safe, neutral = (
            "Here is the last response from the risky analyst",
            "Here is the last response from the safe analyst",
            "Here is the last response from the neutral analyst",
        )
        to_risky_safe = "Here are the last arguments from the conservative analyst"
        to_risky_neutral = "Here are the last arguments from the neutral analyst"
        check("risky", 1, to_risky_safe, NOT_SPOKEN_TEXT)
        check("risky", 1, to_risky_neutral, NOT_SPOKEN_TEXT)
        check("safe", 1, risky, said("Risky", 1))
        check("safe", 1, neutral, NOT_SPOKEN_TEXT)
        check("neutral", 1, risky, said("Risky", 1))
        check("neutral", 1, safe, said("Safe", 1))
        check("risky", 2, to_risky_safe, said("Safe", 1))
        check("risky", 2, to_risky_neutral, said("Neutral", 1))
        check("safe", 2, risky, said("Risky", 2))
        check("safe", 2, neutral, said("Neutral", 1))
        check("neutral", 2, risky, said("Risky", 2))
        check("neutral", 2, safe, said("Safe", 2))

    def test_histories(self):
        """Lịch sử đủ hai vòng, đúng thứ tự, có tiền tố, không có dòng trống ở đầu."""
        self.run_day(rounds=2)

        def lines(names):
            return "\n".join(
                f"{n} Analyst: <{n.lower()}-reply-{turn}>"
                for turn in (1, 2)
                for n in names
            )

        state = self.state
        self.assertEqual(state.debate_history, lines(["Bull", "Bear"]))
        self.assertEqual(state.bull_history, lines(["Bull"]))
        self.assertEqual(state.bear_history, lines(["Bear"]))
        self.assertEqual(state.risk_history, lines(["Risky", "Safe", "Neutral"]))
        self.assertEqual(state.risky_history, lines(["Risky"]))
        self.assertEqual(state.safe_history, lines(["Safe"]))
        self.assertEqual(state.neutral_history, lines(["Neutral"]))

    def test_future_is_rejected(self):
        """obs còn trường "future" thì dừng ngay, chưa gọi LLM lần nào."""
        with self.assertRaises(AssertionError):
            self.run_day(obs_extra={"future": {"next_return": 0.1}})
        self.assertEqual(self.calls, [])


class TestParseTraderAction(unittest.TestCase):
    """Test E, phần Trader: đọc dòng FINAL TRANSACTION PROPOSAL."""

    def test_valid(self):
        """Các cách viết hợp lệ."""
        cases = {
            "FINAL TRANSACTION PROPOSAL: **BUY**": "BUY",
            "FINAL TRANSACTION PROPOSAL: SELL": "SELL",
            "FINAL TRANSACTION PROPOSAL: [HOLD]": "HOLD",
            "final transaction proposal: **sell**.": "SELL",
            "**FINAL TRANSACTION PROPOSAL: BUY**": "BUY",
            "**FINAL TRANSACTION PROPOSAL:** Hold": "HOLD",
            "FINAL TRANSACTION PROPOSAL: __SELL__": "SELL",
            "My FINAL TRANSACTION PROPOSAL is **SELL**": "SELL",
            "FINAL TRANSACTION PROPOSAL:\n\n**SELL**": "SELL",
            "FINAL TRANSACTION PROPOSAL: SELL\nBuy volume is weak.": "SELL",
            # Lấy dòng cuối
            "FINAL TRANSACTION PROPOSAL: BUY\nWait.\nFINAL TRANSACTION PROPOSAL: SELL": "SELL",
            # Dòng chép mẫu bị bỏ qua, dù đứng trước hay sau
            "FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**\nFINAL TRANSACTION PROPOSAL: **SELL**": "SELL",
            "FINAL TRANSACTION PROPOSAL: **SELL**\nFINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**": "SELL",
        }
        for text, expected in cases.items():
            self.assertEqual(parse_trader_action(text), expected, text)

    def test_template_echo_and_missing(self):
        """Chép mẫu, liệt kê nhiều lựa chọn, hoặc không có dòng này thì trả None."""
        prefix = "FINAL TRANSACTION PROPOSAL: "
        cases = [
            prefix + "**BUY/HOLD/SELL**",
            prefix + "BUY/HOLD/SELL",
            prefix + "**SELL** / **HOLD** / **BUY**",
            prefix + "[BUY] | [SELL]",
            prefix + "Buy, Hold, or Sell",
            prefix + "BUY or SELL",
            prefix + "BUY_HOLD_SELL",
            prefix + "BUY-HOLD-SELL",
            prefix + "\n**BUY/HOLD/SELL**",
            prefix + "\n- BUY\n- HOLD\n- SELL",
            prefix + "BUY\nHOLD\nSELL",
            prefix + "Buying more",
            prefix + "I would not BUY",
            prefix,
            "I would buy here.",
            "(no report available)",
            "",
            None,
        ]
        for text in cases:
            self.assertIsNone(parse_trader_action(text), text)


BACKBONE = "qwen3.5-9b"
JUDGE_SYSTEM = "You are a professional financial decision-making agent"
TRADER_SYSTEM = "You are a trading agent analyzing market data"
REFLECTION = "Component under review: "


def make_agent_cfg(**trade):
    """Đọc config.yaml thật, đổi sang embedder "hashing" và ghi đè vài khoá của mục tradeagent."""
    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["investor"]["embedder"] = "hashing"
    cfg["tradeagent"].update(trade)
    return cfg


def make_agent_obs(n_days, seed=0):
    """Tự sinh n_days obs liên tiếp; obs nào cũng có "future" của ngày kế tiếp."""
    rng = random.Random(seed)
    start = datetime.date(2026, 5, 1)
    price, closes = 100.0, []
    for i in range(n_days + 7):
        price *= 1 + rng.uniform(-0.03, 0.03)
        closes.append([str(start + datetime.timedelta(days=i)), round(price, 2)])
    days = []
    for i in range(6, n_days + 6):
        (date, close), (next_date, next_close) = closes[i], closes[i + 1]
        days.append(
            {
                "date": date,
                "symbol": "BMRN",
                "price": close,
                "history_price": closes[i - 6 : i + 1],
                "news": f"news item number {i}",
                "future": {
                    "next_date": next_date,
                    "next_price": next_close,
                    "next_return": next_close / close - 1,
                },
            }
        )
    return days


def visible(obs):
    """Bản sao của obs không có "future"."""
    return {k: v for k, v in obs.items() if k != "future"}


class FakeChat:
    """
    LLM giả: câu trả lời chỉ phụ thuộc nội dung prompt. Lưu mọi lời gọi vào self.calls.

    override: hàm (system, user) -> None (trả lời bình thường) hoặc (câu trả lời, số token).
    """

    def __init__(self, override=None):
        self.calls = []
        self.override = override or (lambda system, user: None)

    def __call__(self, messages, **kwargs):
        system, user = messages[0]["content"], messages[-1]["content"]
        self.calls.append({"messages": copy.deepcopy(messages), "kwargs": kwargs})
        special = self.override(system, user)
        text, tokens = special or (self.answer(system, user), 10)
        llm_client.LAST_CALL.update(completion_tokens=tokens, reasoning_chars=1)
        return text

    @staticmethod
    def answer(system, user):
        """Câu trả lời mặc định, tất định theo prompt."""
        digest = hashlib.md5((system + user).encode()).hexdigest()
        pick = int(digest, 16) % 3
        if user.startswith(REFLECTION):
            component = user[len(REFLECTION) :].split("\n")[0]
            date = re.search(r"Trading day: (\S+)", system).group(1)
            return f"LESSON<{component}|{date}> {digest}"
        if system.startswith(JUDGE_SYSTEM):
            return f"why {digest}\n[Decision]: {('Buy', 'Sell', 'Hold')[pick]}"
        if TRADER_SYSTEM in system:
            action = ("BUY", "SELL", "HOLD")[pick]
            return f"plan {digest}\nFINAL TRANSACTION PROPOSAL: **{action}**"
        return f"text {digest}"


class AgentTestCase(unittest.TestCase):
    """Phần chung: giữ nguyên LAST_CALL sau mỗi test, chạy agent với FakeChat."""

    def setUp(self):
        # mock.patch.dict: trả dict về nội dung cũ khi test xong
        patcher = mock.patch.dict(llm_client.LAST_CALL)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_day(self, agent, obs, chat, stage="warmup"):
        """Chạy một ngày, trả (dict kết quả, list lời gọi LLM của ngày đó, trace)."""
        first = len(chat.calls)
        with mock.patch.object(llm_client, "chat", chat):
            if stage == "warmup":
                out = agent.warmup(obs)
            else:
                out = agent.decide(visible(obs))
                agent.update(visible(obs), out["action"], obs["future"]["next_return"])
        return out, chat.calls[first:], agent.pop_trace()


class TestNoLookAhead(AgentTestCase):
    """Test D: kết quả ngày t chỉ ảnh hưởng tới reflection của ngày t và các ngày sau."""

    def run_days(self, days, n_warmup, **trade):
        agent, chat = TradeAgent(BACKBONE, make_agent_cfg(**trade)), FakeChat()
        return [
            self.run_day(agent, obs, chat, "warmup" if i < n_warmup else "eval")
            for i, obs in enumerate(days)
        ]

    def test_changed_future_only_changes_reflections(self):
        days = make_agent_obs(8)
        for k in (3, 6):  # 3: warm-up, 6: eval
            changed = copy.deepcopy(days)
            changed[k]["future"] = {
                "next_date": "2099-01-01",
                "next_price": 98765.0,
                "next_return": 0.4321,
            }
            base = self.run_days(days, 5, memory_top_k=99)
            other = self.run_days(changed, 5, memory_top_k=99)
            for i in range(k):
                self.assertEqual(base[i], other[i])
            calls_a, calls_b = base[k][1], other[k][1]
            self.assertEqual(len(calls_a), 17)
            self.assertEqual(calls_a[:12], calls_b[:12])
            for a, b in zip(calls_a[12:], calls_b[12:], strict=True):
                self.assertNotEqual(a["messages"], b["messages"])
                # Chỉ có user prompt khác, và chỉ ở hai dòng kết quả
                self.assertEqual(a["messages"][0], b["messages"][0])
                self.assertIn("+43.21%", b["messages"][1]["content"])
                lines_a = a["messages"][1]["content"].split("\n")
                lines_b = b["messages"][1]["content"].split("\n")
                diff = [x for x, y in zip(lines_a, lines_b, strict=True) if x != y]
                self.assertLessEqual(len(diff), 2)
            # Không ngày nào có prompt chứa ngày kế tiếp hay giá kế tiếp giả
            for call in calls_b:
                text = json.dumps(call["messages"])
                self.assertNotIn("98765", text)
                self.assertNotIn("2099", text)
            # Ngày sau thì phải khác: bài học mới đã vào memory (top_k lớn nên chắc chắn được lấy ra)
            self.assertNotEqual(base[k + 1][1], other[k + 1][1])

    def test_lesson_appears_only_from_next_day(self):
        days = make_agent_obs(6)
        # top_k lớn: mọi bài học đã lưu đều phải có trong prompt
        results = self.run_days(days, 4, memory_top_k=99)
        for i, (_, calls, trace) in enumerate(results):
            seen = {}
            for call in calls[:12]:
                text = "".join(m["content"] for m in call["messages"])
                for component, date in re.findall(r"LESSON<(.+?)\|(.+?)>", text):
                    seen.setdefault(component, set()).add(date)
            past = {obs["date"] for obs in days[:i]}
            expected = {name: past for name in COMPONENTS.values()} if i else {}
            self.assertEqual(seen, expected)
            for hits in trace["retrieved"].values():
                self.assertEqual({hit["date"] for hit in hits}, past)

    def test_decide_rejects_future(self):
        agent, chat = TradeAgent(BACKBONE, make_agent_cfg()), FakeChat()
        with (
            mock.patch.object(llm_client, "chat", chat),
            self.assertRaises(AssertionError),
        ):
            agent.decide(make_agent_obs(1)[0])
        self.assertEqual(chat.calls, [])
        self.assertEqual(agent.view.prices, {})

    def test_warmup_does_not_change_obs(self):
        agent, chat = TradeAgent(BACKBONE, make_agent_cfg()), FakeChat()
        obs = make_agent_obs(1)[0]
        before = copy.deepcopy(obs)
        self.run_day(agent, obs, chat)
        self.assertEqual(obs, before)


class TestParse(AgentTestCase):
    """Test E: đọc quyết định của Trader và Risk Judge."""

    def test_trader_copies_template(self):
        def override(system, user):
            if TRADER_SYSTEM in system:
                return "FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**", 10

        agent, chat = TradeAgent(BACKBONE, make_agent_cfg()), FakeChat(override)
        out, _, trace = self.run_day(agent, make_agent_obs(1)[0], chat)
        self.assertIsNone(out["extra"]["trader_action"])
        self.assertIsNone(trace["trader_action"])
        self.assertTrue(out["parse_ok"])

    def test_trader_action_is_read(self):
        agent, chat = TradeAgent(BACKBONE, make_agent_cfg()), FakeChat()
        out, _, trace = self.run_day(agent, make_agent_obs(1)[0], chat)
        self.assertIn(f"**{out['extra']['trader_action']}**", trace["trader_plan"])

    def test_risk_judge_bad_format_becomes_hold(self):
        def override(system, user):
            if system.startswith(JUDGE_SYSTEM):
                return "[Decision]: Buy / Sell / Hold", 7

        agent, chat = TradeAgent(BACKBONE, make_agent_cfg()), FakeChat(override)
        out, calls, trace = self.run_day(agent, make_agent_obs(1)[0], chat)
        self.assertEqual(out["action"], "HOLD")
        self.assertFalse(out["parse_ok"])
        self.assertEqual(out["attempts"], 3)
        self.assertEqual(out["extra"]["llm_calls"], 14)
        self.assertEqual(out["completion_tokens"], 11 * 10 + 3 * 7)
        self.assertEqual(out["reasoning_chars"], 14)
        self.assertEqual(trace["tokens"]["risk_judge"], 21)
        self.assertEqual(len(calls), 14 + 5)
        self.assertEqual(agent.position, 0)


class TestAgentAccounting(AgentTestCase):
    """Đếm lời gọi, trả lời rỗng, bị cắt, và nội dung dict / trace."""

    def test_normal_day(self):
        agent, chat = TradeAgent(BACKBONE, make_agent_cfg()), FakeChat()
        obs = make_agent_obs(1)[0]
        out, calls, trace = self.run_day(agent, obs, chat)
        self.assertEqual(
            set(out),
            {
                "action",
                "raw",
                "parse_ok",
                "attempts",
                "completion_tokens",
                "reasoning_chars",
                "memory",
                "extra",
                "reflection_ok",
            },
        )
        self.assertEqual(out["completion_tokens"], 120)
        self.assertEqual(out["memory"], dict.fromkeys(MEMORY_NAMES, 0))
        self.assertEqual(out["extra"]["llm_calls"], 12)
        self.assertEqual(out["extra"]["empty_roles"], [])
        self.assertEqual(out["extra"]["truncated_roles"], [])
        self.assertIs(out["reflection_ok"], True)
        self.assertEqual(
            {n: len(m) for n, m in agent.memories.items()},
            dict.fromkeys(MEMORY_NAMES, 1),
        )
        self.assertEqual((agent.last_date, agent.last_out), (obs["date"], out))

        cfg = make_agent_cfg()
        for i, call in enumerate(calls):
            self.assertEqual(
                call["kwargs"]["model"], cfg["backbones"][BACKBONE]["model"]
            )
            self.assertEqual(call["kwargs"]["temperature"], 0.5)
            self.assertEqual(call["kwargs"]["reasoning_effort"], "none")
            # Mọi lời gọi đều có giới hạn, kể cả Risk Judge (ask_decision)
            self.assertEqual(call["kwargs"].get("max_tokens"), 2048)

        self.assertEqual(json.loads(json.dumps(trace)), trace)  # chỉ có kiểu JSON
        self.assertEqual(tuple(trace["tokens"]), tuple(ROLES))
        self.assertEqual(set(trace["reflections"]), set(MEMORY_NAMES))
        self.assertEqual(sum(trace["reflection_tokens"].values()), 50)
        ret = obs["future"]["next_return"]
        self.assertEqual(trace["price_change"], ret)
        self.assertAlmostEqual(
            trace["position_return"], POSITION_OF[out["action"]] * ret
        )
        for text in [
            *trace["reports"].values(),
            trace["investment_debate"],
            trace["investment_plan"],
            trace["risk_debate"],
            trace["risk_judge"],
        ]:
            self.assertTrue(text)
        self.assertIsNone(agent.pop_trace())  # chỉ trả một lần

    def test_empty_then_ok_and_none_tokens(self):
        seen = []

        def override(system, user):
            seen.append(user)
            if len(seen) == 1:
                return "", None

        agent, chat = TradeAgent(BACKBONE, make_agent_cfg()), FakeChat(override)
        out, _, trace = self.run_day(agent, make_agent_obs(1)[0], chat)
        self.assertEqual(out["extra"]["llm_calls"], 13)
        self.assertEqual(out["extra"]["empty_roles"], [])
        self.assertEqual(out["completion_tokens"], 120)
        self.assertEqual(trace["tokens"]["market"], 10)

    def test_always_empty_trader(self):
        def override(system, user):
            if TRADER_SYSTEM in system:
                return "", 2048

        agent, chat = TradeAgent(BACKBONE, make_agent_cfg()), FakeChat(override)
        out, _, trace = self.run_day(agent, make_agent_obs(1)[0], chat)
        self.assertEqual(trace["trader_plan"], NO_REPORT_TEXT)
        self.assertIsNone(out["extra"]["trader_action"])
        self.assertEqual(out["extra"]["empty_roles"], ["trader"])
        self.assertEqual(out["extra"]["truncated_roles"], ["trader"])  # không lặp lại
        self.assertEqual(out["extra"]["llm_calls"], 14)
        self.assertEqual(out["completion_tokens"], 110 + 3 * 2048)

    def test_empty_reflection_is_not_stored(self):
        def override(system, user):
            if user.startswith(REFLECTION + "Bull Analyst"):
                return "", 2048

        agent, chat = TradeAgent(BACKBONE, make_agent_cfg()), FakeChat(override)
        out, _, trace = self.run_day(agent, make_agent_obs(1)[0], chat)
        self.assertIs(out["reflection_ok"], False)
        self.assertEqual(len(agent.memories["bull"]), 0)
        self.assertEqual(len(agent.memories["bear"]), 1)
        self.assertEqual(trace["reflections"]["bull"], "")
        self.assertEqual(trace["reflection_empty"], ["bull"])
        self.assertEqual(trace["reflection_truncated"], ["bull"])
        # Không lẫn vào số đếm của 12 vai trò
        self.assertEqual(out["extra"]["llm_calls"], 12)
        self.assertEqual(out["extra"]["empty_roles"], [])
        self.assertEqual(out["extra"]["truncated_roles"], [])
        self.assertEqual(out["completion_tokens"], 120)

    def test_no_think(self):
        cfg = make_agent_cfg()
        cfg["backbones"][BACKBONE]["no_think"] = True
        agent, chat = TradeAgent(BACKBONE, cfg), FakeChat()
        _, calls, _ = self.run_day(agent, make_agent_obs(1)[0], chat)
        for call in calls:
            self.assertEqual(call["messages"][-1]["content"].count("/no_think"), 1)
            self.assertTrue(call["messages"][-1]["content"].endswith(" /no_think"))

    def test_one_embedding_per_day(self):
        agent, chat = TradeAgent(BACKBONE, make_agent_cfg()), FakeChat()
        with mock.patch.object(
            agent.embedder, "encode", wraps=agent.embedder.encode
        ) as encode:
            self.run_day(agent, make_agent_obs(1)[0], chat)
        self.assertEqual(encode.call_count, 1)

    def test_position_return_in_prompt(self):
        lines = {"Buy": "-2.00%", "Sell": "+2.00%", "Hold": "+0.00%"}
        for decision, expected in lines.items():

            def override(system, user, decision=decision):
                if system.startswith(JUDGE_SYSTEM):
                    return f"[Decision]: {decision}", 10

            agent, chat = TradeAgent(BACKBONE, make_agent_cfg()), FakeChat(override)
            obs = make_agent_obs(1)[0]
            obs["future"]["next_return"] = -0.02
            _, calls, _ = self.run_day(agent, obs, chat)
            for call, component in zip(calls[12:], COMPONENTS.values(), strict=True):
                user = call["messages"][1]["content"]
                self.assertTrue(user.startswith(REFLECTION + component))
                self.assertIn(f"Final action of the team: {decision.upper()}", user)
                self.assertIn("close: -2.00%", user)
                self.assertIn(f"(before fees): {expected}", user)
            self.assertEqual(agent.position, POSITION_OF[decision.upper()])


class TestAgentState(AgentTestCase):
    """History, position, ngày không có kết quả, ngày bị bỏ qua, lưu/đọc trạng thái."""

    def test_history_and_position_carry_into_eval(self):
        days = make_agent_obs(10)
        agent, chat = TradeAgent(BACKBONE, make_agent_cfg()), FakeChat()
        done = []
        for i, obs in enumerate(days):
            stage = "warmup" if i < 5 else "eval"
            out, calls, _ = self.run_day(agent, obs, chat, stage)
            judge = calls[11]["messages"][1]["content"]
            for old in done[-7:]:
                self.assertIn(f"  {old['date']}: {old['action']}", judge)
            done.append({"date": obs["date"], "action": out["action"]})
            self.assertEqual(agent.history, done[-7:])
            self.assertEqual(agent.position, POSITION_OF[out["action"]])
            self.assertEqual(out["memory"], dict.fromkeys(MEMORY_NAMES, i))
            self.assertEqual((agent.last_date, agent.last_out), (obs["date"], out))

    def test_none_return(self):
        for stage in ("warmup", "eval"):
            agent, chat = TradeAgent(BACKBONE, make_agent_cfg()), FakeChat()
            obs = make_agent_obs(1)[0]
            obs["future"]["next_return"] = None
            out, calls, trace = self.run_day(agent, obs, chat, stage)
            self.assertEqual(len(calls), 12)
            self.assertEqual({len(m) for m in agent.memories.values()}, {0})
            self.assertEqual(
                agent.history, [{"date": obs["date"], "action": out["action"]}]
            )
            self.assertEqual(agent.position, POSITION_OF[out["action"]])
            self.assertEqual((agent.last_date, agent.last_out), (obs["date"], out))
            self.assertEqual(
                out.get("reflection_ok"), False if stage == "warmup" else None
            )
            self.assertEqual(trace["reflections"], {})
            self.assertIsNone(trace["price_change"])
            self.assertTrue(trace["risk_judge"])
            self.assertEqual(json.loads(json.dumps(trace)), trace)

    def test_warmup_start(self):
        days = make_agent_obs(4)
        start = days[2]["date"]
        results = []
        for value in (start, datetime.date.fromisoformat(start)):
            agent = TradeAgent(BACKBONE, make_agent_cfg(warmup_start=value))
            chat = FakeChat()
            for obs in days[:2]:
                out, calls, trace = self.run_day(agent, obs, chat)
                self.assertEqual(out, {"action": None, "skipped": True})
                self.assertEqual(calls, [])
                self.assertIsNone(trace)
                self.assertEqual((agent.last_date, agent.last_out), (obs["date"], out))
            self.assertEqual(agent.history, [])
            results.append([self.run_day(agent, obs, chat) for obs in days[2:]])
            self.assertEqual(len(chat.calls), 34)
            # Ngày bị bỏ qua vẫn được nhớ giá và tin
            self.assertEqual(list(agent.view.news), [obs["date"] for obs in days])
        self.assertEqual(results[0], results[1])

    def test_save_load_round_trip(self):
        days = make_agent_obs(9)
        for cut in (3, 6):  # ngắt ở warm-up, ngắt ở eval
            whole, chat = TradeAgent(BACKBONE, make_agent_cfg()), FakeChat()
            with tempfile.TemporaryDirectory() as folder:
                path = f"{folder}/state/agent.pkl"
                for i, obs in enumerate(days[:cut]):
                    self.run_day(whole, obs, chat, "warmup" if i < 5 else "eval")
                whole.save_state(path)
                self.assertEqual(os.listdir(f"{folder}/state"), ["agent.pkl"])
                resumed = TradeAgent(BACKBONE, make_agent_cfg())
                resumed.load_state(path)
            self.assertEqual(
                (resumed.last_date, resumed.last_out), (whole.last_date, whole.last_out)
            )
            other = FakeChat()
            for i, obs in enumerate(days[cut:], start=cut):
                stage = "warmup" if i < 5 else "eval"
                self.assertEqual(
                    self.run_day(whole, obs, chat, stage),
                    self.run_day(resumed, obs, other, stage),
                )

    def test_pending_survives_save(self):
        """Lưu giữa decide và update: agent đọc lại vẫn học được như thường."""
        obs = make_agent_obs(1)[0]
        agent, chat = TradeAgent(BACKBONE, make_agent_cfg()), FakeChat()
        resumed = TradeAgent(BACKBONE, make_agent_cfg())
        with (
            mock.patch.object(llm_client, "chat", chat),
            tempfile.TemporaryDirectory() as folder,
        ):
            out = agent.decide(visible(obs))
            self.assertIsNone(agent.pop_trace())
            agent.save_state(f"{folder}/a.pkl")
            resumed.load_state(f"{folder}/a.pkl")
            for each in (agent, resumed):
                each.update(visible(obs), out["action"], 0.01)
                self.assertIsNone(each._pending)
        self.assertEqual(agent.last_out, resumed.last_out)
        self.assertEqual(agent.pop_trace(), resumed.pop_trace())
        self.assertEqual(
            pickle.dumps(agent.memories["bull"].items[0]["vector"]),
            pickle.dumps(resumed.memories["bull"].items[0]["vector"]),
        )

    def test_load_missing_file(self):
        agent = TradeAgent(BACKBONE, make_agent_cfg())
        agent.load_state("/nonexistent/agent.pkl")
        self.assertEqual(agent.history, [])

    def test_update_without_decide(self):
        agent = TradeAgent(BACKBONE, make_agent_cfg())
        with self.assertRaises(AssertionError):
            agent.update(visible(make_agent_obs(1)[0]), "BUY", 0.01)


class TestReviewFixes(AgentTestCase):
    """Các lỗi tìm thấy khi review."""

    def test_changed_warmup_start_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = f"{folder}/state.pkl"
            for saved, current in (("2026-05-10", None), (None, "2026-05-10")):
                agent = TradeAgent(BACKBONE, make_agent_cfg(warmup_start=saved))
                agent.save_state(path)
                other = TradeAgent(BACKBONE, make_agent_cfg(warmup_start=current))
                with self.assertRaisesRegex(ValueError, "warmup_start"):
                    other.load_state(path)
            # Cùng một ngày, viết dạng chuỗi hay dạng date đều chạy tiếp được
            same = make_agent_cfg(warmup_start="2026-05-10")
            TradeAgent(BACKBONE, same).save_state(path)
            as_date = make_agent_cfg(warmup_start=datetime.date(2026, 5, 10))
            TradeAgent(BACKBONE, as_date).load_state(path)

    def test_empty_risk_judge_is_reported(self):
        chat = FakeChat(lambda s, u: ("", 0) if s.startswith(JUDGE_SYSTEM) else None)
        agent = TradeAgent(BACKBONE, make_agent_cfg())
        out, calls, _ = self.run_day(agent, make_agent_obs(1)[0], chat)
        self.assertEqual((out["action"], out["parse_ok"]), ("HOLD", False))
        self.assertEqual(out["extra"]["empty_roles"], ["risk_judge"])
        self.assertIn(NO_REPORT_TEXT, calls[-1]["messages"][1]["content"])


class TestJudgeMaxTokens(AgentTestCase):
    """Giới hạn max_tokens của Risk Judge qua ask_decision."""

    GOOD, BAD = "ok\n[Decision]: Buy", "no decision here"

    def judge(self, answers):
        """Chạy một ngày; Risk Judge trả lần lượt các (câu trả lời, số token) trong answers."""
        left = iter(answers)
        chat = FakeChat(lambda s, u: next(left) if s.startswith(JUDGE_SYSTEM) else None)
        agent = TradeAgent(BACKBONE, make_agent_cfg(max_tokens=2048))
        out, calls, _ = self.run_day(agent, make_agent_obs(1)[0], chat)
        for call in calls:  # cả 12 vai trò và 5 reflection đều có giới hạn
            self.assertEqual(call["kwargs"]["max_tokens"], 2048)
        return out

    def test_none_sends_no_max_tokens(self):
        """(a) Kiểm tra ở yêu cầu thật gửi tới server, và dict trả về không có khoá mới."""
        client = mock.MagicMock()
        reply = client.chat.completions.create.return_value
        reply.usage.completion_tokens = reply.usage.prompt_tokens = 9999
        reply.choices[0].message.content = self.GOOD
        reply.choices[0].message.model_extra = {}
        messages = [{"role": "user", "content": "x"}]
        backbone = {"model": "m", "provider": "ollama"}
        with (
            mock.patch.object(llm_client, "get_client", return_value=client),
            mock.patch.dict(llm_client.USAGE),
        ):
            free = ask_decision(messages, backbone, 0.5, 3)
            capped = ask_decision(messages, backbone, 0.5, 3, max_tokens=2048)
        first, second = client.chat.completions.create.call_args_list
        self.assertEqual(set(first.kwargs), {"model", "messages", "temperature"})
        self.assertEqual(second.kwargs["max_tokens"], 2048)
        self.assertNotIn("truncated", free)
        self.assertIs(capped["truncated"], True)

    def test_total_over_the_limit_is_not_truncation(self):
        """(b) 3 lần x 700 token: tổng 2100 > 2048 nhưng không lần nào bị cắt."""
        out = self.judge([(self.BAD, 700), (self.BAD, 700), (self.GOOD, 700)])
        self.assertEqual((out["action"], out["parse_ok"]), ("BUY", True))
        self.assertEqual(out["extra"]["truncated_roles"], [])

    def test_one_truncated_call_is_reported(self):
        """(c) Một lần chạm 2048 thì báo, kể cả khi đọc được quyết định, ở lần đầu hay lần thử lại."""
        for answers in (
            [(self.GOOD, 2048)],
            [(self.BAD, 2048), (self.GOOD, 50)],
        ):
            out = self.judge(answers)
            self.assertEqual((out["action"], out["parse_ok"]), ("BUY", True))
            self.assertEqual(out["extra"]["truncated_roles"], ["risk_judge"])

    def test_all_calls_truncated(self):
        """(d) Cắt cả 3 lần: HOLD, parse_ok = False, tên vai trò chỉ ghi một lần."""
        out = self.judge([(self.BAD, 2048)] * 3)
        self.assertEqual((out["action"], out["parse_ok"]), ("HOLD", False))
        self.assertEqual(out["extra"]["truncated_roles"], ["risk_judge"])


class TestReflectionPromptIsFrozen(unittest.TestCase):
    """Prompt reflection đã khoá trước khi xem lợi nhuận: đổi một ký tự là test này báo lỗi."""

    def test_hash(self):
        text = P.REFLECTION_SYSTEM + P.REFLECTION_USER
        self.assertEqual(
            hashlib.sha256(text.encode()).hexdigest(),
            "b554b9988d2c6f79eb0b3e9fe22e97b401b6af1aade1d94820378ab1fcd57704",
        )


class Interrupted(Exception):
    """Giả làm việc chương trình bị ngắt (vd Ctrl+C, mất điện)."""


class TestRunner(AgentTestCase):
    """Test F: chạy đủ 153 ngày qua run_backtest.run_one, ngắt rồi chạy tiếp, và chấm điểm bằng evaluate.py."""

    WARMUP, EVAL = 90, 63

    def setUp(self):
        """Tạo thư mục tạm có dataset tự sinh và đứng ở đó (runner đọc dataset theo đường dẫn tương đối)."""
        super().setUp()
        self.cfg = make_agent_cfg()  # đọc config.yaml TRƯỚC khi đổi thư mục
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        # addCleanup chạy theo thứ tự ngược: quay về thư mục cũ trước, xoá thư mục tạm sau
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)

        self.days = make_agent_obs(self.WARMUP + self.EVAL)
        for i, obs in enumerate(self.days):
            obs["stage"] = "warmup" if i < self.WARMUP else "eval"
        os.makedirs("data/processed/dataset")
        with open("data/processed/dataset/BMRN.json", "w", encoding="utf-8") as f:
            json.dump(self.days, f)

    def backtest(self, out, chat, backbone=BACKBONE):
        """Gọi run_one như main() của run_backtest.py; trả về các dòng log (bỏ elapsed_s)."""
        for sub in ("decisions", "state"):
            os.makedirs(f"{out}/{sub}", exist_ok=True)
        # redirect_stdout: không in 153 dòng tiến độ ra màn hình
        with (
            mock.patch.object(llm_client, "chat", chat),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run_backtest.run_one(TradeAgent, backbone, "BMRN", self.cfg, out=out)
        return self.read_log(out, backbone)

    @staticmethod
    def read_log(out, backbone=BACKBONE):
        path = f"{out}/decisions/TradeAgent__{backbone}__BMRN.jsonl"
        with open(path, encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        for rec in records:
            del rec["elapsed_s"]  # thời gian chạy lần nào cũng khác
        return records

    @staticmethod
    def read_traces(out):
        folder = f"{out}/traces/TradeAgent__{BACKBONE}__BMRN"
        traces = {}
        for name in sorted(os.listdir(folder)):
            with open(f"{folder}/{name}", encoding="utf-8") as f:
                traces[name] = json.load(f)
        return traces

    def test_resume_gives_the_same_run(self):
        whole = self.backtest("whole", FakeChat())
        self.assertEqual([r["date"] for r in whole], [o["date"] for o in self.days])

        # Ngắt giữa lời gọi LLM: trong 12 vai trò và trong 5 reflection, ở cả warm-up lẫn eval (17 lời gọi mỗi ngày)
        for calls_left in (17 * 20 + 5, 17 * 30 + 14, 17 * 60 + 3, 17 * 10 + 15):
            chat = FakeChat()

            def stopping(messages, chat=chat, limit=calls_left, **kwargs):
                if len(chat.calls) >= limit:
                    raise Interrupted
                return chat(messages, **kwargs)

            with self.assertRaises(Interrupted):
                self.backtest("parts", stopping)

        # Ngắt sau trace, trước khi lưu state
        with (
            mock.patch.object(TradeAgent, "save_state", side_effect=Interrupted),
            self.assertRaises(Interrupted),
        ):
            self.backtest("parts", FakeChat())

        # Ngắt sau khi lưu state, trước khi ghi log: xoá dòng log cuối, ở cả eval và warm-up
        path = f"parts/decisions/TradeAgent__{BACKBONE}__BMRN.jsonl"
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(lines[:-1])

        self.assertEqual(self.backtest("parts", FakeChat()), whole)
        self.assertEqual(self.read_traces("parts"), self.read_traces("whole"))
        self.assertEqual(len(self.read_traces("whole")), len(self.days))

        # Chạy lại khi đã xong: không gọi LLM, log không đổi
        chat = FakeChat()
        self.assertEqual(self.backtest("whole", chat), whole)
        self.assertEqual(chat.calls, [])

    def test_lost_warmup_line_is_restored(self):
        whole = self.backtest("whole", FakeChat())
        chat = FakeChat()

        def stopping(messages, **kwargs):
            if len(chat.calls) >= 17 * 8:
                raise Interrupted
            return chat(messages, **kwargs)

        with self.assertRaises(Interrupted):
            self.backtest("parts", stopping)
        path = f"parts/decisions/TradeAgent__{BACKBONE}__BMRN.jsonl"
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(lines[:-1])
        self.assertEqual(self.backtest("parts", FakeChat()), whole)

    def test_evaluate_shows_trade_agent_and_vote(self):
        chat = FakeChat()

        def other(messages, **kwargs):
            # Backbone thứ hai trả lời khác đi (thêm một câu vào system prompt trước khi băm)
            first = {**messages[0], "content": messages[0]["content"] + " other"}
            return chat([first, *messages[1:]], **kwargs)

        self.backtest("out", FakeChat())
        self.backtest("out", other, backbone="gemma3-12b")
        screen = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["evaluate.py", "--out", "out"]),
            contextlib.redirect_stdout(screen),
        ):
            evaluate.main()
        self.assertNotIn("WARNING", screen.getvalue())
        with open("out/metrics.csv", encoding="utf-8") as f:
            text = f.read()
        for backbone in (BACKBONE, "gemma3-12b", "Vote"):
            self.assertIn(f"BMRN,TradeAgent,{backbone},", text)


if __name__ == "__main__":
    unittest.main()
