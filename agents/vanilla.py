"""
agents/vanilla.py — agent đơn giản nhất: mỗi ngày gọi LLM MỘT lần, không memory, không tool.

KHÔNG có trong paper AMA. Dùng làm:
    1. agent kiểm tra pipeline (chạy được Vanilla tức là dữ liệu, LLM, backtest, metric đều thông);
    2. baseline cho ablation: InvestorAgent khác Vanilla ở chỗ có memory -> so hai cái cho thấy memory đóng góp gì.

Chạy thử một ngày (đứng ở thư mục ama/, Ollama đang chạy):
    python agents/vanilla.py --symbol TSLA --date 2026-09-01
"""

import argparse
import json
import os
import sys

# Thêm thư mục gốc ama/ vào nơi Python tìm module, để import được "core..." khi chạy trực tiếp file này
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402
from core.base_agent import BaseAgent, ask_decision, format_obs, format_system  # noqa: E402


class VanillaAgent(BaseAgent):
    """Một lần gọi LLM mỗi ngày: system prompt định nghĩa Buy/Sell/Hold + dữ liệu của ngày đó."""

    name = "Vanilla"

    def decide(self, obs):
        messages = [
            {"role": "system", "content": format_system(obs)},
            {"role": "user", "content": format_obs(obs)},
        ]
        return ask_decision(messages, self.backbone, self.temperature, self.retries)

    # update(): dùng bản mặc định của BaseAgent (không làm gì) -> Vanilla không học


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="TSLA")
    parser.add_argument("--date", default="2026-09-01")
    parser.add_argument(
        "--backbone",
        default=None,
        help="backbone name in config.yaml (default: the first one)",
    )
    args = parser.parse_args()

    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    backbone = args.backbone or next(
        iter(cfg["backbones"])
    )  # next(iter(dict)) = khoá đầu tiên của dict

    with open(f"data/processed/dataset/{args.symbol}.json", encoding="utf-8") as f:
        dataset = json.load(f)
    # next(x for x in list if điều_kiện) = phần tử đầu tiên thoả điều kiện
    obs = next(o for o in dataset if o["date"] == args.date)

    agent = VanillaAgent(backbone, cfg)
    print("===== PROMPT (user part) =====")
    print(format_obs(obs))
    print("\n===== LLM ANSWER =====")
    out = agent.decide(obs)
    print(out["raw"])
    print(
        f"\n==> {out['action']}  (parse_ok={out['parse_ok']}, tries={out['attempts']})"
    )
