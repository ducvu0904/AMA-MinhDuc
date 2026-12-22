"""
core/llm_client.py — NƠI DUY NHẤT trong project gọi LLM.

Mọi file khác (tóm tắt tin, các agent) chỉ gọi hàm chat() ở đây.
Dùng chuẩn "OpenAI-compatible": Ollama, vLLM và OpenAI nhận cùng định dạng yêu cầu,
nên cùng một đoạn code gọi được cả model trên máy bạn lẫn model trên API.

Mỗi lần gọi chỉ rõ "provider" (gọi tới đâu) và "model" (model nào), đọc từ config.yaml.
Nhờ vậy bước tóm tắt có thể dùng gpt-5-nano trên OpenAI, trong khi agent dùng Qwen3 trên Ollama.

Cấu hình trong .env:
    OPENAI_API_KEY=sk-...                        # bắt buộc nếu dùng provider "openai"
    OLLAMA_BASE_URL=http://localhost:11434/v1    # không bắt buộc; đây là giá trị mặc định
    VLLM_BASE_URL=http://<ip>:8000/v1            # chỉ cần nếu dùng provider "vllm" (vd trên Colab)
"""

import os
import re
import time

from dotenv import load_dotenv
from openai import OpenAI   # thư viện chính thức của OpenAI; dùng được cho mọi server chuẩn OpenAI. Cài: pip install openai

load_dotenv()

# Mỗi provider: (địa chỉ server, API key). None ở địa chỉ = dùng địa chỉ mặc định của OpenAI.
PROVIDERS = {
    "openai": (None, os.getenv("OPENAI_API_KEY")),
    "ollama": (os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"), "ollama"),  # Ollama không kiểm tra key
    "vllm": (os.getenv("VLLM_BASE_URL"), "vllm"),
}

_clients = {}   # mỗi provider chỉ tạo client một lần, lần sau lấy lại từ dict này

# Cộng dồn số token đã dùng theo từng model, để in ra cuối mỗi lần chạy (ước tính chi phí API).
# Ví dụ: {"gpt-5-nano": {"prompt": 120000, "completion": 30000}}
USAGE = {}

# Thông tin của lần gọi GẦN NHẤT, để agent/runner ghi vào log:
#   completion_tokens: số token model sinh ra (gồm cả phần suy nghĩ nếu có)
#   reasoning_chars:   độ dài phần suy nghĩ mà server trả về riêng (Ollama: trường "reasoning").
#                      Lớn hơn 0 nghĩa là model vẫn đang suy nghĩ -> chậm.
LAST_CALL = {"completion_tokens": None, "reasoning_chars": 0}


def get_client(provider):
    """Trả về client OpenAI cho provider đã cho; tạo mới nếu chưa có."""
    if provider not in PROVIDERS:
        raise ValueError(f"Provider '{provider}' không hợp lệ. Chọn một trong: {list(PROVIDERS)}")
    if provider not in _clients:
        base_url, api_key = PROVIDERS[provider]
        if not api_key:
            raise RuntimeError(f"Chưa có API key cho provider '{provider}' trong .env")
        _clients[provider] = OpenAI(base_url=base_url, api_key=api_key)
    return _clients[provider]


def strip_think(text):
    """
    Qwen3 có thể trả về phần suy nghĩ "<think> ... </think>" trước câu trả lời. Xoá phần đó đi.
    re.sub(mẫu, chuỗi_thay, text, flags=re.DOTALL):
        mẫu "<think>.*?</think>" = từ <think> tới </think> gần nhất; ".*?" = mọi ký tự, ít nhất có thể
        re.DOTALL để "." khớp cả ký tự xuống dòng (phần suy nghĩ thường dài nhiều dòng)
    """
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def chat(messages, model, provider="ollama", temperature=None, max_tokens=None,
         reasoning_effort=None, retries=3):
    """
    Gửi một cuộc hội thoại tới LLM và trả về CHUỖI câu trả lời (đã bỏ phần <think>).

    Tham số:
        messages:         list các dict {"role": "system"/"user"/"assistant", "content": "..."}.
        model:            tên model, vd "gpt-5-nano" hoặc "qwen3-8b-16k".
        provider:         "openai", "ollama" hoặc "vllm".
        temperature:      độ ngẫu nhiên. None = KHÔNG gửi, để model dùng mặc định.
                          (Dòng gpt-5 chỉ chấp nhận giá trị mặc định, gửi số khác sẽ bị báo lỗi.)
        max_tokens:       giới hạn độ dài câu trả lời; None = không giới hạn.
        reasoning_effort: chỉ dùng cho model có suy luận như dòng gpt-5 ("minimal", "low", "medium", "high").
                          None = không gửi (mặc định của model).
        retries:          số lần thử khi lỗi.

    Ném lỗi nếu thử hết số lần vẫn hỏng.
    """
    # Chỉ đưa vào yêu cầu những tham số có giá trị; tham số None thì bỏ hẳn.
    kwargs = {"model": model, "messages": messages}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort

    client = get_client(provider)
    for attempt in range(1, retries + 1):
        try:
            # **kwargs "trải" dict ra thành các tham số có tên: model=..., messages=..., ...
            resp = client.chat.completions.create(**kwargs)
            if resp.usage:   # ghi lại số token (server nào không trả về usage thì bỏ qua)
                u = USAGE.setdefault(model, {"prompt": 0, "completion": 0})   # setdefault: chưa có khoá thì tạo
                u["prompt"] += resp.usage.prompt_tokens
                u["completion"] += resp.usage.completion_tokens   # với gpt-5: đã gồm cả token suy luận
            msg = resp.choices[0].message
            # Các trường ngoài chuẩn OpenAI (vd "reasoning" của Ollama) nằm trong msg.model_extra (một dict)
            extra = getattr(msg, "model_extra", None) or {}
            reasoning = extra.get("reasoning") or extra.get("reasoning_content") or ""
            LAST_CALL["completion_tokens"] = resp.usage.completion_tokens if resp.usage else None
            LAST_CALL["reasoning_chars"] = len(reasoning)
            return strip_think(msg.content)
        except Exception as e:
            if attempt == retries:
                raise
            wait = 2 ** attempt   # chờ 2, 4, 8 giây...
            print(f"   [llm_client] lỗi: {e!r} -> thử lại sau {wait}s ({attempt}/{retries})")
            time.sleep(wait)