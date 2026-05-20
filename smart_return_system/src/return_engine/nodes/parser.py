import re

from langchain_core.messages import AIMessage

from return_engine.llm import extract_json_block, get_json_llm
from return_engine.state import ReturnState


EMPTY_REASON_TEXTS = {"我要退货", "申请退货", "我要退款", "帮我退货", "退货", "退款"}


def extract_order_id_by_rule(text: str) -> str:
    """优先用规则提取订单号。
    """
    for pattern in (r"订单(?:号)?[:：]?\s*([A-Za-z0-9_-]+)", r"\b([0-9]{3,})\b"):
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
    return ""


def extract_reason_by_rule(text: str) -> str:
    """优先用规则提取退货原因。
    """
    text = text.strip()
    if not text or text in EMPTY_REASON_TEXTS:
        return ""

    if any(word in text for word in ("损坏", "故障", "质量", "破损", "不喜欢", "不想要", "买错", "不合适")):
        return text

    cleaned = re.sub(r"订单(?:号)?[:：]?\s*[A-Za-z0-9_-]+", "", text).strip("，。；; ")
    if cleaned in EMPTY_REASON_TEXTS or len(cleaned) < 4:
        return ""
    return cleaned


def parse_with_llm(user_query: str, known_order_id: str, known_reason: str) -> tuple[str, str]:
    """规则不够时，再交给模型补充提取。
    """
    prompt = f"""
你是退货助手的信息提取器。请只输出 JSON，不要解释。

已知信息：
{{
  "known_order_id": "{known_order_id}",
  "known_return_reason": "{known_reason}"
}}

请从本轮输入中提取：
1. order_id：本轮新出现的订单号，没有就返回空字符串
2. return_reason：本轮新出现的退货原因，没有就返回空字符串

用户输入：
{user_query}
""".strip()

    response = get_json_llm().invoke(prompt)
    data = extract_json_block(response.content)
    order_id = str(data.get("order_id", "")).strip()
    reason = str(data.get("return_reason", "")).strip()
    return order_id, reason


def parse_return_request_node(state: ReturnState):
    """提取订单号和退货原因。

    这个节点支持多轮补充：
    - 这一轮提到了订单号，就更新订单号
    - 这一轮提到了退货原因，就更新退货原因
    - 某一项没提到时，保留之前已经拿到的信息
    """
    user_query = state.get("user_query", "").strip()
    known_order_id = state.get("order_id", "").strip()
    known_reason = state.get("return_reason", "").strip()

    order_id = extract_order_id_by_rule(user_query)
    reason = extract_reason_by_rule(user_query)

    if not order_id or not reason:
        try:
            llm_order_id, llm_reason = parse_with_llm(user_query, known_order_id, known_reason)
            order_id = order_id or llm_order_id
            reason = reason or llm_reason
        except Exception:
            pass

    order_id = order_id or known_order_id
    reason = reason or known_reason

    if not order_id and not reason:
        reply = "我还没有拿到订单号和退货原因。"
    elif not order_id:
        reply = "我已经记录了退货原因，请再告诉我订单号。"
    elif not reason:
        reply = f"我已经识别到订单号 {order_id}，请再说一下退货原因。"
    else:
        reply = "好的，我已经拿到退货需要的信息，开始为你处理。"

    return {
        "order_id": order_id,
        "return_reason": reason,
        "messages": [AIMessage(content=reply)],
    }
