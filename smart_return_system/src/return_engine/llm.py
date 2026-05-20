import json

from langchain_ollama import ChatOllama


def get_default_llm():
    """返回默认的本地 Ollama 模型。"""
    return ChatOllama(model="qwen3:0.6b", temperature=0, base_url="http://127.0.0.1:11434")


def get_json_llm():
    """返回要求 JSON 输出的本地 Ollama 模型。"""
    return ChatOllama(model="qwen3:0.6b", temperature=0, base_url="http://127.0.0.1:11434", format="json")


def extract_json_block(text: str) -> dict:
    """从模型输出里提取 JSON。"""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and start < end:
        return json.loads(text[start : end + 1])

    raise ValueError(f"未找到有效 JSON: {text}")
