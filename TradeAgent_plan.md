# SPEC_tradeagent.md: thêm TradeAgent (TradingAgents) vào AMA-MinhDuc

Bản ngày 23/12/2026. Người đọc: agent sẽ code. Thay cho hai ý cũ trong roadmap (21/12 bỏ TradeAgent; "bọc" package TradingAgents).

**Mục tiêu:** `TradeAgent` có đủ các vai trò và cơ chế của TradingAgents, nhưng nhận dữ liệu, ra quyết định và được chấm điểm đúng như mọi agent khác trong AMA.

**Tiêu chí xong:** `python run_backtest.py --agents TradeAgent ...` chạy hết 153 ngày (90 warm-up, 63 eval), ngắt giữa chừng chạy lại được, và `python evaluate.py` hiện dòng `TradeAgent` mà không phải sửa `evaluate.py`.

---

## 1. Nguồn phải bám

| Nguồn                                                                | Dùng làm gì                                                                                                                |
| -------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Paper AMA (`2026 AMA.pdf`): §3.2, §4, Appendix B, Table 2            | Luật chơi: input, output, prompt quyết định, siêu tham số, warm-up                                                         |
| Paper TradingAgents (`2025 TradingAgents.pdf`): §3, §4               | Vai trò và luồng làm việc                                                                                                  |
| Repo TauricResearch/TradingAgents, **commit `a438acd`** (03/07/2025) | Đặc tả prompt và thứ tự gọi. Đây là `main` từ 03/07 tới 05/10/2025, phủ trọn giai đoạn đánh giá của AMA (01/08–30/09/2025) |

**Không dùng `main` hiện tại.** Từ v1.0.0 (24/11/2026) repo đó là một CLI nghiên cứu viết bằng TypeScript, không còn bull/bear, trader hay risk team. Các bản Python sau cũng lệch paper: từ v0.2.2 dùng thang 5 mức, từ v0.2.4 bỏ 5 bộ memory.

```bash
# clone NGOÀI thư mục project, chỉ để đọc
git clone https://github.com/TauricResearch/TradingAgents ../TradingAgents-ref
git -C ../TradingAgents-ref checkout a438acd
```

**Điều không biết chắc:** AMA không công bố code TradeAgent, nên không rõ họ cấp dữ liệu cho 4 analyst thế nào. Spec này theo đúng chữ của §3.2: mọi agent nhận cùng một input mỗi ngày.

---

## 2. Danh sách module

### 2.1. Mười hai vai trò gọi LLM (theo thứ tự chạy)

| #   | Vai trò                        | File gốc (`tradingagents/agents/`)  | Nhận                                                          | Trả ra                |
| --- | ------------------------------ | ----------------------------------- | ------------------------------------------------------------- | --------------------- |
| 1   | Market (Technical) Analyst     | `analysts/market_analyst.py`        | Bảng giá + bảng chỉ báo                                       | `market_report`       |
| 2   | Sentiment (Social) Analyst     | `analysts/social_media_analyst.py`  | Tin 5 ngày giao dịch gần nhất                                 | `sentiment_report`    |
| 3   | News Analyst                   | `analysts/news_analyst.py`          | Tin 5 ngày giao dịch gần nhất                                 | `news_report`         |
| 4   | Fundamentals Analyst           | `analysts/fundamentals_analyst.py`  | Profile công ty + tin 5 ngày                                  | `fundamentals_report` |
| 5   | Bull Researcher                | `researchers/bull_researcher.py`    | 4 report + lịch sử tranh luận + memory                        | lập luận mua          |
| 6   | Bear Researcher                | `researchers/bear_researcher.py`    | như trên                                                      | lập luận bán          |
| 7   | Research Manager               | `managers/research_manager.py`      | Lịch sử tranh luận + memory                                   | `investment_plan`     |
| 8   | Trader                         | `trader/trader.py`                  | `investment_plan` + bối cảnh giao dịch + memory               | `trader_plan`         |
| 9   | Risky Analyst                  | `risk_mgmt/aggresive_debator.py`    | `trader_plan` + 4 report + lịch sử risk                       | lập luận mạo hiểm     |
| 10  | Safe Analyst                   | `risk_mgmt/conservative_debator.py` | như trên                                                      | lập luận thận trọng   |
| 11  | Neutral Analyst                | `risk_mgmt/neutral_debator.py`      | như trên                                                      | lập luận trung dung   |
| 12  | Risk Judge (Portfolio Manager) | `managers/risk_manager.py`          | Tranh luận risk + `trader_plan` + bối cảnh giao dịch + memory | **BUY / SELL / HOLD** |

### 2.2. Bảy module hỗ trợ

| Module gốc                                                                        | Vai trò                                | Trong AMA-MinhDuc                                                   |
| --------------------------------------------------------------------------------- | -------------------------------------- | ------------------------------------------------------------------- |
| `Toolkit` + `dataflows/`                                                          | Cấp dữ liệu cho analyst                | `agents/trade/data_view.py`: chỉ lấy từ observation của AMA         |
| `AgentState`, `InvestDebateState`, `RiskDebateState`                              | Trạng thái chung                       | dataclass `TradeState` trong `graph.py`                             |
| `GraphSetup` + `ConditionalLogic` + `Propagator`                                  | Thứ tự chạy, số vòng tranh luận        | `run_graph()` trong `graph.py`                                      |
| `FinancialSituationMemory` × 5 (bull, bear, trader, research manager, risk judge) | Nhớ bài học theo tình huống giống nhau | `agents/trade/memory.py`                                            |
| `Reflector` (5 thành phần)                                                        | Viết bài học sau khi biết lời/lỗ       | `agents/trade/reflector.py`                                         |
| `SignalProcessor`                                                                 | Rút BUY/SELL/HOLD                      | `ask_decision` + `parse_decision` có sẵn trong `core/base_agent.py` |
| `TradingAgentsGraph`                                                              | Lớp điều phối                          | `TradeAgent(BaseAgent)` trong `agent.py`                            |

Không mang sang: CLI, `Msg Clear` (mỗi lời gọi tự dựng messages nên không cần xoá).

---

## 3. Luật AMA áp vào TradeAgent

| Luật                                      | Nguồn       | Áp dụng                                                                                                                                      |
| ----------------------------------------- | ----------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| Mọi agent nhận cùng input mỗi ngày        | §3.2        | Chỉ đọc `obs` và `investor.profiles`. Không gọi API, không đọc `data/raw`, không dùng nhãn sentiment                                         |
| Một hành động mỗi ngày: BUY / SELL / HOLD | §3.2        | Chỉ quyết định của Risk Judge được tính                                                                                                      |
| System prompt của AMA                     | App. B      | Risk Judge dùng `DECISION_SYSTEM` trong `core/prompts.py`, y như InvestorAgent. Prompt này vốn viết cho vai "tổng hợp ý kiến các agent khác" |
| BUY = long, SELL = short, HOLD = flat     | App. B      | Trader, Research Manager và Risk Judge đều được nêu định nghĩa này                                                                           |
| Temperature 0.5, retry 3                  | Table 2     | Mọi vai trò dùng `self.temperature`, `self.retries`                                                                                          |
| Warm-up 90 ngày                           | Table 2, §4 | Mỗi ngày warm-up: quyết định **khi chưa thấy tương lai**, rồi mới reflection bằng kết quả thật                                               |
| Decision memory size 7                    | Table 2     | Trader và Risk Judge thấy 7 giá đóng cửa và 7 hành động gần nhất                                                                             |
| So sánh theo backbone                     | §4          | Cả 12 vai trò và Reflector dùng **cùng một backbone** (bản gốc tách quick/deep)                                                              |

---

## 4. Thiết kế

### 4.1. File

```
agents/trade/
  __init__.py
  data_view.py    gom giá + tin từ obs, tính chỉ báo
  memory.py       SituationMemory
  prompts.py      toàn bộ prompt
  roles.py        12 hàm, mỗi hàm một vai trò
  graph.py        TradeState, run_graph()
  reflector.py    5 reflection sau khi biết kết quả
  agent.py        TradeAgent(BaseAgent)
tests/test_trade_agent.py   (đặt cạnh các test đang có)
```

Sửa file cũ, càng ít càng tốt: `run_backtest.py`, `config.yaml`, `core/base_agent.py` (thêm một hàm), `agents/investor/embedder.py` (thêm một tham số), notebook Colab. **Không sửa** `evaluate.py`, `agents/vanilla.py`, `agents/investor/agent.py`, `memory.py`, `prompts.py`.

Viết bằng Python thuần, mọi lời gọi LLM đi qua `core/llm_client.chat`. Không dùng LangGraph, LangChain, chromadb. Thư viện mới duy nhất: `stockstats` (TradingAgents cũng dùng).

### 4.2. Không dùng tool calling

Code lấy sẵn dữ liệu và đưa thẳng vào prompt của analyst. Lý do: `gemma3:12b` trên Ollama không hỗ trợ tool calling, và 5 backbone phải chạy cùng một quy trình. Chính TradingAgents v0.7.1 cũng nạp sẵn dữ liệu cho sentiment analyst.

### 4.3. `data_view.py`

```python
INDICATORS = {"close_10_ema": 10, "close_50_sma": 50, "macd": 26, "macds": 34, "macdh": 34,
              "rsi": 15, "boll": 20, "boll_ub": 20, "boll_lb": 20}   # tên stockstats -> số giá đóng cửa tối thiểu

class DataView:
    def observe(self, obs): ...            # gộp history_price, price, news của ngày t; gọi lại cùng ngày không đổi gì
    def price_table(self, n) -> str        # n ngày: date, close, % thay đổi so với hôm trước
    def indicator_table(self, n) -> str    # n ngày x 9 chỉ báo, thiếu dữ liệu ghi "n/a"
    def news_block(self, n) -> str         # n ngày giao dịch gần nhất, mới nhất trước, ghi rõ ngày
    def state_dict(self) / load_state_dict(self, d)
```

- `obs` chỉ có 7 giá, nhưng agent **tự nhớ giá đã nhận** từ đầu warm-up. Tới ngày eval đầu tiên có 97 giá đóng cửa, đủ cho cả 9 chỉ báo. Input mỗi ngày vẫn y hệt agent khác.
- 3 trong 12 chỉ báo của prompt gốc bị bỏ: `atr` và `vwma` cần high/low/volume, `close_200_sma` cần 200 ngày.
- **Bẫy:** khi thiếu ngày, `stockstats` không báo lỗi mà trả số tính trên phần dữ liệu có sẵn (SMA50 ở ngày thứ 5 vẫn ra số). Phải tự che bằng "n/a" theo `INDICATORS`. Ngày warm-up đầu tiên có đủ dữ liệu: EMA10 ngày 4, RSI 9, Bollinger 14, MACD 20, MACD signal 28, SMA50 44.
- `assert` không có ngày nào lớn hơn `obs["date"]`.
- `obs["news"]` có thể là `None` (chưa có bản tóm tắt): hiển thị "No news available."

Tool gốc được thay thế như sau:

| Tool gốc                                                                                                 | Thay bằng                                                                         |
| -------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| `get_YFin_data*`                                                                                         | `price_table(7)`                                                                  |
| `get_stockstats_indicators_report*`                                                                      | `indicator_table(7)`                                                              |
| `get_reddit_*`, `get_stock_news_openai`, `get_finnhub_news`, `get_google_news`, `get_global_news_openai` | `news_block(5)`                                                                   |
| `get_fundamentals_openai`, `get_simfin_*`, `get_finnhub_company_insider_*`                               | `investor.profiles[symbol]` + `news_block(5)`. Không có 10-K/10-Q (đã chốt 21/12) |

### 4.4. `memory.py`

```python
class SituationMemory:                      # tạo 5 cái: bull, bear, trader, research_manager, risk_judge
    def add(self, vector, lesson, date): ...
    def query(self, vector, k) -> list      # [{"date", "lesson", "similarity"}], giảm dần theo cosine; rỗng nếu chưa có gì
    def state_dict(self) / load_state_dict(self, d)
```

- Tình huống (`situation`) = 4 report nối lại, như bản gốc. **Tính embedding một lần mỗi ngày**, dùng chung cho 5 lần truy vấn và 5 lần lưu.
- Dùng lại `make_embedder` với `investor.embedder`, `investor.embedder_device`. Dùng `encode()` cho cả lưu lẫn truy vấn (hai bên đều là tình huống nên không cần instruction).
- **Bẫy:** embedder đang cắt ở 1024 token, trong khi 4 report dài hơn thế, nên phần fundamentals sẽ bị mất. Thêm tham số `max_seq_length=1024` vào `make_embedder` (mặc định giữ nguyên để InvestorAgent không đổi); TradeAgent truyền 4096.
- Không có suy giảm, không chia lớp, không xoá (đúng bản gốc).

### 4.5. `graph.py`

```python
def run_graph(state: TradeState, view: DataView, memories, ask, decide, cfg) -> TradeState
```

```
Market -> Sentiment -> News -> Fundamentals
-> [Bull -> Bear] x max_debate_rounds -> Research Manager -> Trader
-> [Risky -> Safe -> Neutral] x max_risk_rounds -> Risk Judge
```

- `ask(role, system, user) -> str`: do `TradeAgent` cung cấp. Gọi `llm_client.chat` với đúng tham số backbone (`model`, `provider`, `temperature`, `reasoning_effort`, `no_think`) và `max_tokens`; cộng dồn token và `reasoning_chars`. Trả lời rỗng thì gọi lại, tối đa `retries` lần; vẫn rỗng thì dùng "(no report available)" và ghi tên vai trò vào `empty_roles`.
- `decide(system, user) -> dict`: gọi `ask_decision` có sẵn (tự parse, nhắc lại định dạng, hết 3 lần thì HOLD).
- Lập luận được gắn tiền tố `Bull Analyst: `, `Bear Analyst: `, `Risky Analyst: `, `Safe Analyst: `, `Neutral Analyst: ` như bản gốc.
- `trader_action`: đọc dòng `FINAL TRANSACTION PROPOSAL: **X**` của Trader, chỉ để ghi log. Model chép nguyên mẫu `BUY/HOLD/SELL` thì trả `None`, không được đọc thành BUY.

### 4.6. `agent.py`: khớp vào runner

```python
class TradeAgent(BaseAgent):
    name = "TradeAgent"
    uses_warmup = True

    def _run_day(self, obs):          # obs KHÔNG có "future"; observe -> run_graph -> lưu self._pending
    def _learn(self, obs, action, next_return):   # 5 reflection -> 5 memory; cập nhật history (7) và position
    def warmup(self, obs):            # bỏ "future" khỏi bản sao -> _run_day -> _learn(future["next_return"])
    def decide(self, obs):            # assert "future" not in obs -> _run_day
    def update(self, obs, action, realized_return):   # _learn; realized_return None thì bỏ qua reflection
    def pop_trace(self):              # trả dict toàn bộ ngày vừa xong rồi xoá
    def save_state / load_state       # ghi file tạm rồi os.replace, như InvestorAgent
```

- **Warm-up khác InvestorAgent:** TradeAgent ra quyết định thật rồi mới nhận kết quả, đúng luồng `propagate` rồi `reflect_and_remember` của bản gốc. Vì các hành động này không nhìn trước tương lai, `history` và `position` được giữ nguyên khi sang eval.
- State phải lưu: DataView, 5 memory, `history`, `position`, `_pending`, `last_date`, `last_out`. Hai trường cuối cần cho `recover_last_record`; `last_out` có cùng nội dung với dict trả về.
- `decide` trả các khoá của `ask_decision`, trong đó `completion_tokens` và `reasoning_chars` là **tổng của cả 12 vai trò**, cộng thêm `memory` (số bài học mỗi bộ nhớ) và `extra = {"trader_action", "llm_calls", "empty_roles", "truncated_roles"}`. `truncated_roles` là các vai trò có số token chạm `max_tokens`.
- Token của reflection ghi vào trace, không cộng vào `completion_tokens`.
- `warmup_start` (config): ngày trước mốc này chỉ `observe`, không gọi LLM, trả `{"action": None, "skipped": True}`. Đổi về `str` trước khi so sánh, vì `--set` đọc bằng YAML nên ra kiểu `date`.

### 4.7. `reflector.py`

Năm lời gọi mỗi ngày, mỗi thành phần một lần: bull (`bull_history`), bear (`bear_history`), trader (`trader_plan`), research manager (`investment_plan`), risk judge (câu trả lời cuối).

User prompt gồm: tên thành phần đang được xét; hành động cuối cùng; % thay đổi giá t → t+1; lợi nhuận của vị thế (vị thế × % thay đổi, chưa trừ phí); nội dung của thành phần đó; 4 report. Phải đưa cả % thay đổi giá, vì khi HOLD thì lợi nhuận luôn bằng 0 và model không biết mình đúng hay sai.

---

## 5. Prompt

Chuyển từ file gốc sang `agents/trade/prompts.py`. Đầu file ghi: `Adapted from TauricResearch/TradingAgents (Apache-2.0), commit a438acd; modified for AMA.`

**Áp dụng cho cả 12 vai trò**

1. Mở đầu bằng một đoạn chung `AMA_CONTEXT`: mã, ngày, mỗi ngày một quyết định, vị thế mở ở giá đóng cửa hôm nay và được đánh giá ở giá đóng cửa ngày giao dịch kế tiếp. Viết trung tính, không gợi ý mua hay bán.
2. Chỉ dùng dữ liệu trong prompt, không bịa số, thiếu thì nói thiếu.
3. Memory rỗng thì bỏ hẳn phần bài học quá khứ. Bản gốc vẫn yêu cầu "rút kinh nghiệm" khi chưa có gì, khiến model tự bịa bài học (TradingAgents đã sửa lỗi này ở v0.2.4).
4. Giới hạn độ dài bằng lời: report 250 từ, tranh luận và kế hoạch 150 từ, reflection 150 từ (lấy từ config).

**Sửa riêng từng vai trò**

| Vai trò              | Giữ                                                                  | Sửa                                                                                          |
| -------------------- | -------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| Market               | Danh sách chỉ báo kèm cách dùng, chọn tối đa 8, viết report chi tiết | Còn 9 chỉ báo; bỏ hướng dẫn gọi tool                                                         |
| Sentiment            | Phân tích tâm lý theo ngày trong tuần                                | Nói rõ không có nguồn mạng xã hội trực tiếp, suy ra từ bản tóm tắt tin                       |
| News                 | Tin tuần qua, vĩ mô và công ty                                       | Bỏ tên nguồn (EODHD, Finnhub)                                                                |
| Fundamentals         | Hồ sơ, tình hình tài chính, giao dịch nội bộ                         | Chỉ dùng profile và sự kiện nêu trong tin; phải liệt kê mục nào không có dữ liệu             |
| 4 analyst            | Bảng Markdown cuối report                                            | Tối đa 5 dòng; bỏ câu về tool và `FINAL TRANSACTION PROPOSAL`                                |
| Bull, Bear           | Toàn bộ khung lập luận, memory                                       | Chỉ theo các quy tắc chung ở trên                                                            |
| Research Manager     | Chọn phe, tránh HOLD cho có, lập kế hoạch                            | Thêm định nghĩa hành động của AMA                                                            |
| Trader               | Dòng cuối `FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**`, memory    | Thêm định nghĩa hành động + bối cảnh giao dịch                                               |
| Risky, Safe, Neutral | Toàn bộ khung lập luận                                               | Chỉ theo các quy tắc chung ở trên                                                            |
| Risk Judge           | Hướng dẫn 4 điểm của bản gốc, đặt trong user prompt                  | System = `DECISION_SYSTEM`; thêm bối cảnh giao dịch; dòng cuối `[Decision]: ...` theo App. B |
| Reflector            | 4 phần: lập luận, cải thiện, tóm tắt, câu cô đọng                    | Rút còn 150 từ, kết bằng một bài học cụ thể                                                  |

**Bối cảnh giao dịch** (hàm dùng chung cho Trader và Risk Judge): giá đóng cửa hôm nay, 7 giá gần nhất, 7 hành động gần nhất kèm ngày, vị thế hiện tại.

**Lỗi của bản gốc, không được chép lại**

| Chỗ                                                        | Lỗi                                                        | Làm đúng                       |
| ---------------------------------------------------------- | ---------------------------------------------------------- | ------------------------------ |
| `risk_manager.py` 14                                       | `fundamentals_report` lấy nhầm `news_report`               | Lấy đúng `fundamentals_report` |
| `risk_manager.py` 16                                       | "Kế hoạch của trader" lại là kế hoạch của Research Manager | Dùng `trader_plan`             |
| `trading_graph.py` 86                                      | Không truyền số vòng tranh luận từ config                  | Đọc từ config                  |
| `reflection.py` 59                                         | Nhận `component_type` nhưng không đưa vào prompt           | Ghi tên thành phần             |
| `fundamentals_analyst.py` 25, `social_media_analyst.py` 21 | Dấu phẩy thừa biến prompt thành tuple                      | Dùng chuỗi thường              |

---

## 6. Config và runner

Thêm vào `config.yaml`:

```yaml
tradeagent:
  max_debate_rounds: 1 # mặc định của TradingAgents
  max_risk_rounds: 1 # mặc định của TradingAgents
  memory_top_k: 2 # bản gốc: n_matches=2
  news_days: 5 # bản gốc: 7 ngày lịch = khoảng 5 ngày giao dịch
  report_words: 250 # lựa chọn của ta, để vừa context 16k
  debate_words: 150 # lựa chọn của ta
  reflection_words: 150 # lựa chọn của ta
  max_tokens: 2048 # chặn model viết không dừng; bình thường không chạm tới
  embed_max_tokens: 4096
  warmup_start: null # null = đủ 90 ngày; đặt ngày để chạy thử hoặc rút ngắn
```

Sửa `run_backtest.py`:

1. Import `TradeAgent`, thêm một dòng vào `AGENTS`.
2. `eval_record`: thêm `"extra": out.get("extra")`.
3. Thêm `write_trace(out_dir, tag, date, trace)`, ghi `<out>/traces/<tag>/<date>.json`. Gọi sau `agent.warmup()` và sau `agent.update()`. Thứ tự: **trace → save_state → log**.

`core/base_agent.py`: thêm `pop_trace()` mặc định trả `None`, để Vanilla và InvestorAgent không đổi.

Trace mỗi ngày: 4 report, hai cuộc tranh luận, kế hoạch, trader, risk judge, ký ức được lấy ra (ngày + similarity), 5 reflection, token từng vai trò.

---

## 7. Các bước làm

Làm lần lượt, bước nào cũng phải qua phần kiểm tra rồi mới sang bước sau.

| Bước | Việc                                                                                                            | Kiểm tra                                                                    |
| ---- | --------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| 0    | Lấy đúng code **v2** của Duc (xem dưới). Tạo nhánh `tradeagent`. Clone bản tham chiếu. `pip install stockstats` | Test cũ và `check_prompts.py` vẫn qua                                       |
| 1    | `data_view.py`                                                                                                  | Test A                                                                      |
| 2    | `memory.py` + tham số `max_seq_length`                                                                          | Test B; InvestorAgent chạy như cũ                                           |
| 3    | `prompts.py`                                                                                                    | Mọi `.format` chạy được; không còn chữ `EODHD`, `get_YFin` hay tên tool nào |
| 4    | `roles.py`, `graph.py`                                                                                          | Test C                                                                      |
| 5    | `reflector.py`, `agent.py`                                                                                      | Test D, E                                                                   |
| 6    | `config.yaml`, `run_backtest.py`, `pop_trace`                                                                   | Test F                                                                      |
| 7    | Chạy thử với model thật                                                                                         | Mục 7.1                                                                     |
| 8    | Notebook Colab: thêm `stockstats` vào cell 2, đổi tên agent ở cell 5 và 7                                       | Smoke test 2 ngày trên vLLM                                                 |

**Bước 0, kiểm tra phiên bản.** Code trên GitHub (`4a0378d`, 22/12 22:00) vẫn là v1, kết quả chính của report là v2. Lệnh sau phải in `None`; nếu in `BUY` thì đang ở v1, dừng lại và hỏi Duc:

```bash
python -c "from core.base_agent import parse_decision; print(parse_decision('[Decision]: Buy / Sell / Hold'))"
```

Xem `agents/vanilla.py` bản v2 dựng system message thế nào (nếu `DECISION_SYSTEM` có chỗ điền mã hoặc giá) rồi làm y như vậy cho Risk Judge.

### 7.1. Chạy thử với model thật

```bash
python run_backtest.py --agents TradeAgent --backbones qwen3.5-9b --symbols BMRN --limit 2 \
    --out results_smoke --set tradeagent.warmup_start=2026-08-27
```

Chạy đủ 12 vai trò cho 3 ngày warm-up và 2 ngày eval. Phải đạt:

- `parse_ok` đúng ở mọi ngày; `reasoning_chars` = 0; `empty_roles` và `truncated_roles` rỗng.
- `llm_calls` = 12 (nhiều hơn chỉ khi có gọi lại).
- Mở một file trace, đọc bằng mắt: số trong `market_report` khớp bảng giá; fundamentals không bịa P/E hay doanh thu; bear thật sự phản bác bull; reflection nói đúng chiều giá.
- Ghi lại số giây mỗi ngày để tính thời gian cho cả lần chạy.

Sau đó mới chạy hết:

```bash
python run_backtest.py --agents TradeAgent --backbones qwen3.5-9b gemma3-12b gemma4-e4b --out <thư mục>
python evaluate.py --out <thư mục>
```

`<thư mục>` là nơi đang chứa log v2 của Vanilla và InvestorAgent, để cả ba agent nằm chung một bảng.

### 7.2. Thời gian chạy (ước tính, phải đo lại ở 7.1)

Mỗi ngày 17 lời gọi (12 vai trò + 5 reflection), tức 2.601 lời gọi cho mỗi cặp mã × backbone. Với khoảng 330 token mỗi câu trả lời và tốc độ khoảng 70 token/giây (suy từ log của qwen3.5-9b trong roadmap), cộng thời gian đọc prompt, ước tính 1.5–2.5 phút mỗi ngày giao dịch:

| Phạm vi                             | Thời gian |
| ----------------------------------- | --------- |
| 1 mã × 1 backbone                   | 4–6.5 giờ |
| 2 mã × 1 backbone                   | 8–13 giờ  |
| 2 mã × 3 backbone local, 1 lần chạy | 24–38 giờ |

Nếu không kịp, cắt theo thứ tự: (1) chạy 1 lần thay vì 3; (2) `warmup_start: "2026-07-21"` để còn 30 ngày warm-up, ghi rõ trong report; (3) bớt backbone. **Không cắt vai trò nào.**

---

## 8. Test

Dùng LLM giả (thay `llm_client.chat` bằng hàm tất định theo nội dung prompt), `embedder: "hashing"`, dataset tự sinh. Không cần mạng hay GPU.

| Test                      | Nội dung                                                                                                                                                                                             |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A. DataView               | SMA50 bằng trung bình 50 giá cuối; thiếu ngày thì "n/a"; `observe` hai lần cùng ngày không đổi gì; giá trị ngày k không đổi khi có thêm ngày sau                                                     |
| B. Memory                 | Top-k đúng thứ tự; memory rỗng trả list rỗng; lưu rồi đọc lại giống hệt                                                                                                                              |
| C. Graph                  | Đúng thứ tự 12 vai trò; 12 lời gọi khi 1 vòng, 17 khi `max_debate_rounds=2` và `max_risk_rounds=2`; mỗi vai trò chỉ đọc memory của mình; Risk Judge nhận `trader_plan` và `fundamentals_report` thật |
| D. **Không lộ tương lai** | Đổi `future["next_return"]` của một ngày warm-up: 12 prompt của ngày đó phải **giống hệt từng ký tự**, chỉ 5 prompt reflection khác. Bài học ngày t chỉ xuất hiện từ ngày t+1                        |
| E. Parse                  | Trader chép nguyên `BUY/HOLD/SELL` → `None`; Risk Judge sai định dạng 3 lần → HOLD, `parse_ok=False`                                                                                                 |
| F. Runner                 | Ngắt giữa chừng rồi chạy tiếp: chuỗi hành động giống hệt chạy một mạch; log đủ 153 dòng, không trùng ngày; `evaluate.py` có dòng TradeAgent và Vote                                                  |

Thiết kế ở mục 4.6 và 6 đã được dựng nháp và chạy qua runner của repo với LLM giả, dữ liệu tự sinh: đủ 153 ngày, ngắt rồi chạy tiếp cho kết quả giống hệt, `evaluate.py` không cần sửa. Chưa thử phần ghi trace và chưa thử với model thật.

---

## 9. Khác bản gốc: ghi vào report

1. Bốn analyst chỉ dùng input của AMA, không có Reddit, báo cáo tài chính hay giao dịch nội bộ. Fundamentals analyst vì vậy ít dữ liệu nhất.
2. 9/12 chỉ báo kỹ thuật, tính từ giá đóng cửa agent tự nhớ.
3. Dữ liệu nạp sẵn vào prompt, không tool calling.
4. Một backbone cho mọi vai trò; temperature 0.5.
5. Risk Judge dùng system prompt Appendix B; HOLD = flat.
6. Thêm khung thời gian một ngày và 7 hành động gần nhất.
7. Reflection chạy tự động mỗi ngày (ở bản gốc người dùng phải tự gọi), kèm % thay đổi giá.
8. Giới hạn độ dài câu trả lời.
9. Embedding Qwen3-Embedding-0.6B thay cho model của OpenAI.
10. Sửa 5 lỗi ở mục 5.

---

## 10. Quy ước và giới hạn

- Docstring và chú thích bằng **tiếng Việt**, giải thích hàm làm gì và các lời gọi thư viện (Duc còn mới với kiểu code này). `print`, `raise`, `assert`, `argparse help` bằng **tiếng Anh**. Prompt bằng tiếng Anh.
- Không thêm nguồn dữ liệu, vai trò hay lựa chọn config ngoài spec.
- Không sửa prompt sau khi đã nhìn lợi nhuận. Chỉ sửa khi mục 7.1 không đạt.
- Không sửa kết quả hay hành vi của Vanilla và InvestorAgent.
- Gặp chỗ spec không khớp với code v2 thì dừng và hỏi Duc, không tự đoán.
