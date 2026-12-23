"""
BƯỚC 8 — run_backtest.py: chạy agent qua từng ngày và ghi lại mọi quyết định.

Với mỗi tổ hợp (agent, backbone, mã):
    1. Giai đoạn warm-up (chỉ với agent có uses_warmup = True, vd InvestorAgent):
           agent.warmup(obs)  với obs CÓ trường "future" -> agent học từ kết quả ngày hôm sau.
    2. Giai đoạn eval:
           obs_eval = obs BỎ trường "future"   <- chặn lộ tương lai, kiểm tra bằng assert
           out = agent.decide(obs_eval)         -> BUY / SELL / HOLD
           agent.update(obs_eval, action, lợi nhuận t -> t+1)   (agent học tiếp; Vanilla bỏ qua)
    3. Mỗi ngày ghi một dòng vào log, ngay sau khi có kết quả:
           results/decisions/<agent>__<backbone>__<mã>.jsonl
       Agent có trace (TradeAgent) ghi thêm chi tiết mỗi ngày vào results/traces/<agent>__<backbone>__<mã>/<ngày>.json

Chạy tiếp khi bị ngắt: ngày đã có trong log thì bỏ qua. Agent có trạng thái (memory) được lưu sau mỗi ngày
và đọc lại khi chạy tiếp (results/state/...). Muốn chạy lại từ đầu thì xoá file log và file state tương ứng.

Cách chạy (đứng ở thư mục ama/):
    python run_backtest.py --agents Vanilla --backbones qwen3.5-9b --limit 5      # thử 5 ngày
    python run_backtest.py --agents Vanilla --backbones qwen3.5-9b gemma3-12b     # chạy hết
    python run_backtest.py --agents Vanilla --backbones qwen3.5-9b --symbols BMRN
"""

import argparse
import json
import os
import time
from collections import Counter   # Counter: đếm số lần xuất hiện, vd Counter(["BUY","HOLD","BUY"]) -> {"BUY": 2, "HOLD": 1}

import yaml

from agents.vanilla import VanillaAgent
from agents.investor.agent import InvestorAgent
from agents.trade.agent import TradeAgent

# Bảng tra: tên agent (gõ ở dòng lệnh) -> class. Thêm agent mới chỉ cần thêm một dòng ở đây.
AGENTS = {
    "Vanilla": VanillaAgent,
    "InvestorAgent": InvestorAgent,
    "TradeAgent": TradeAgent,
}


def load_config(path="config.yaml"):
    """Đọc config.yaml thành dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_dataset(symbol):
    """Đọc list observation của một mã (bước 6)."""
    with open(f"data/processed/dataset/{symbol}.json", encoding="utf-8") as f:
        return json.load(f)


def without_future(obs):
    """
    Bản sao của obs KHÔNG có trường "future". Đây là thứ duy nhất agent được thấy ở giai đoạn eval.
    {k: v for k, v in obs.items() if k != "future"}: dict comprehension, chép mọi khoá trừ "future".
    """
    return {k: v for k, v in obs.items() if k != "future"}


def read_done_dates(log_path):
    """Đọc log (nếu có) và trả về set các ngày đã chạy xong (cả warm-up lẫn eval)."""
    done = set()   # set: tập hợp, kiểm tra "x in set" rất nhanh
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as f:
            for line in f:   # mỗi dòng là một JSON
                done.add(json.loads(line)["date"])
    return done


def warmup_record(obs, info, elapsed):
    """
    Tạo một dòng log cho ngày warm-up.

    Tham số:
        obs: observation của ngày đó; info: dict agent.warmup() trả về; elapsed: số giây (hoặc None).
    Trả về dict (sẽ được ghi thành một dòng JSON).
    """
    return {"date": obs["date"], "stage": "warmup", **(info or {}), "elapsed_s": elapsed}


def eval_record(obs, out, elapsed):
    """
    Tạo một dòng log cho ngày eval.

    Tham số:
        obs: observation của ngày đó; out: dict agent.decide() trả về; elapsed: số giây (hoặc None).
    Trả về dict (sẽ được ghi thành một dòng JSON).
    """
    return {"date": obs["date"], "stage": "eval", "action": out["action"],
            "parse_ok": out.get("parse_ok"), "attempts": out.get("attempts"),
            "elapsed_s": elapsed, "completion_tokens": out.get("completion_tokens"),
            "reasoning_chars": out.get("reasoning_chars"), "raw": out.get("raw"),
            "cited": out.get("cited"), "memory": out.get("memory"),   # memory: số ký ức mỗi lớp (InvestorAgent)
            "extra": out.get("extra")}   # extra: thông tin riêng của agent (TradeAgent), agent khác là None


def write_trace(out_dir, tag, date, trace):
    """
    Ghi trace (chi tiết một ngày) ra <out_dir>/traces/<tag>/<date>.json. Ngày chạy lại thì ghi đè file cũ.

    Tham số:
        out_dir: thư mục kết quả; tag: "<agent>__<backbone>__<mã>"; date: chuỗi "YYYY-MM-DD", dùng làm tên file;
        trace: dict từ agent.pop_trace(), hoặc None (Vanilla, InvestorAgent) -> không ghi và không tạo thư mục.
    """
    if trace is None:
        return
    folder = f"{out_dir}/traces/{tag}"
    os.makedirs(folder, exist_ok=True)
    path = f"{folder}/{date}.json"
    # Ghi ra file tạm rồi os.replace (đổi tên trong một bước): bị ngắt giữa chừng cũng không để lại file hỏng
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(trace, f, ensure_ascii=False, indent=2)
    os.replace(path + ".tmp", path)


def recover_last_record(agent, dataset, done, log_path):
    """
    Xử lý trường hợp bị ngắt SAU khi lưu state nhưng TRƯỚC khi ghi log: state đã gồm ngày agent.last_date
    nhưng log chưa có dòng của ngày đó. Ghi bù dòng log từ agent.last_out để ngày đó không bị chạy lại
    (chạy lại sẽ thêm tin / thưởng ký ức hai lần).

    Tham số:
        agent: agent đã load_state; dataset: list observation; done: set ngày đã có trong log (được cập nhật);
        log_path: đường dẫn file log.
    """
    # getattr(obj, tên, mặc định): đọc thuộc tính, không có thì trả mặc định (Vanilla không có last_date)
    last_date = getattr(agent, "last_date", None)
    last_out = getattr(agent, "last_out", None)
    if last_date is None or last_date in done or last_out is None:
        return
    obs = next((o for o in dataset if o["date"] == last_date), None)   # next(..., None): phần tử đầu tiên khớp
    if obs is None:
        return
    rec = warmup_record(obs, last_out, None) if obs["stage"] == "warmup" else eval_record(obs, last_out, None)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    done.add(last_date)
    print(f"   warning: state already contained {last_date} but the log did not; restored its log line")


def run_one(agent_cls, backbone, symbol, cfg, limit=None, out="results"):
    """
    Chạy một tổ hợp (agent, backbone, mã) qua toàn bộ giai đoạn. Trả về Counter các hành động ở giai đoạn eval.
    limit: chỉ chạy N ngày eval đầu tiên (để thử); None = chạy hết.
    """
    agent = agent_cls(backbone, cfg)
    tag = f"{agent.name}__{backbone}__{symbol}"
    log_path = f"{out}/decisions/{tag}.jsonl"   # out: thư mục kết quả (mặc định "results"; xem --out)
    state_path = f"{out}/state/{tag}.pkl"
    out_dir = out   # giữ lại thư mục kết quả: trong vòng lặp eval, "out" là kết quả của agent.decide()

    done = read_done_dates(log_path)
    if done:
        print(f"   chạy tiếp: đã có {len(done)} ngày trong log")

    dataset = load_dataset(symbol)
    if done or os.path.exists(state_path):
        agent.load_state(state_path)
        recover_last_record(agent, dataset, done, log_path)
    warm = [o for o in dataset if o["stage"] == "warmup"]
    evald = [o for o in dataset if o["stage"] == "eval"][:limit]   # [:None] = lấy hết

    counts = Counter()
    # "a" = mở file để GHI THÊM vào cuối (không xoá nội dung cũ)
    with open(log_path, "a", encoding="utf-8") as log:

        # ---------------- Giai đoạn warm-up ----------------
        if agent.uses_warmup:
            for i, obs in enumerate(warm, start=1):
                if obs["date"] in done:
                    continue
                t0 = time.time()
                info = agent.warmup(obs) or {}   # "x or {}": nếu x là None thì dùng dict rỗng
                rec = warmup_record(obs, info, round(time.time() - t0, 2))
                # Thứ tự: trace -> state -> log. State phải TRƯỚC log (xem recover_last_record);
                # trace trước state để ngày đã lưu state luôn có trace
                write_trace(out_dir, tag, obs["date"], agent.pop_trace())
                agent.save_state(state_path)
                log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log.flush()   # ghi ra đĩa ngay, để bị ngắt cũng không mất dòng vừa xong
                print(f"   [warm-up {i}/{len(warm)}] {obs['date']} ({rec['elapsed_s']}s)")

        # ---------------- Giai đoạn eval ----------------
        for i, obs in enumerate(evald, start=1):
            if obs["date"] in done:
                continue
            obs_eval = without_future(obs)
            assert "future" not in obs_eval, "LỘ TƯƠNG LAI: obs đưa cho agent vẫn còn trường future"

            t0 = time.time()
            out = agent.decide(obs_eval)
            elapsed = round(time.time() - t0, 2)

            # Lợi nhuận thị trường t -> t+1, chỉ dùng SAU khi đã có quyết định
            ret = obs["future"]["next_return"] if obs["future"] else None
            agent.update(obs_eval, out["action"], ret)

            rec = eval_record(obs, out, elapsed)
            write_trace(out_dir, tag, obs["date"], agent.pop_trace())
            agent.save_state(state_path)   # state trước, log sau (xem recover_last_record)
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()
            counts[out["action"]] += 1
            flag = "" if out.get("parse_ok") else "  (không đọc được quyết định -> HOLD)"
            print(f"   [eval {i}/{len(evald)}] {obs['date']}: {out['action']} ({elapsed}s, "
                  f"{out.get('completion_tokens')} tokens, reasoning {out.get('reasoning_chars')} chars){flag}")
    return counts


def apply_overrides(cfg, items):
    """
    Ghi đè vài giá trị của config từ dòng lệnh, vd --set investor.embedder=BAAI/bge-small-en-v1.5

    Tham số:
        cfg: dict config đã đọc từ config.yaml (bị sửa trực tiếp).
        items: list chuỗi "khoá.con=giá_trị"; giá trị được đọc bằng YAML (null -> None, 0.5 -> số, ...).
    """
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got '{item}'")
        key, raw = item.split("=", 1)           # split("=", 1): tách ở dấu "=" ĐẦU TIÊN
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:                 # đi xuống các tầng của dict, vd investor -> memory
            if part not in node or not isinstance(node[part], dict):
                raise SystemExit(f"--set: unknown config section '{part}' in '{key}'")
            node = node[part]
        node[parts[-1]] = yaml.safe_load(raw)   # yaml.safe_load("null") -> None, ("3") -> 3
        print(f"   config override: {key} = {node[parts[-1]]!r}")


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", nargs="+", default=["Vanilla"], choices=list(AGENTS))
    parser.add_argument("--backbones", nargs="+", default=[next(iter(cfg["backbones"]))],
                        help=f"chọn trong: {list(cfg['backbones'])}")
    parser.add_argument("--symbols", nargs="+", default=cfg["symbols"])
    parser.add_argument("--limit", type=int, default=None, help="chỉ chạy N ngày eval đầu (để thử)")
    parser.add_argument("--out", default="results",
                        help="results folder (default: results); use another folder for repeated runs")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. investor.embedder_device=cpu")
    args = parser.parse_args()

    for b in args.backbones:
        if b not in cfg["backbones"]:
            raise SystemExit(f"Backbone '{b}' không có trong config.yaml. Chọn trong: {list(cfg['backbones'])}")

    apply_overrides(cfg, args.set)
    os.makedirs(f"{args.out}/decisions", exist_ok=True)
    os.makedirs(f"{args.out}/state", exist_ok=True)

    t_all = time.time()
    for agent_name in args.agents:
        for backbone in args.backbones:
            for symbol in args.symbols:
                print(f"\n===== {agent_name} | {backbone} | {symbol} =====")
                counts = run_one(AGENTS[agent_name], backbone, symbol, cfg, args.limit, args.out)
                if counts:
                    print(f"   Hành động ở lần chạy này: {dict(counts)}")
    print(f"\nXong sau {(time.time() - t_all) / 60:.1f} phút. Log ở results/decisions/")


if __name__ == "__main__":
    main()
