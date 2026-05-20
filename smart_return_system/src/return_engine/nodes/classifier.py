from langchain_core.messages import AIMessage

from return_engine.llm import extract_json_block, get_json_llm
from return_engine.state import ReturnState


def classify_by_rule(reason: str) -> tuple[str, str]:
    """先用简单规则分类。"""
    if not reason:
        return "manual_review", "没有拿到明确的退货原因，转人工审核。"
    if any(word in reason for word in ("损坏", "故障", "质量", "破损")):
        return "quality_issue", "系统识别为质量问题退货。"
    if any(word in reason for word in ("不喜欢", "不想要", "买错", "不合适")):
        return "standard_return", "系统识别为普通退货。"
    return "manual_review", "原因比较复杂，转人工审核。"


def classify_with_llm(reason: str) -> tuple[str, str]:
    """规则无法覆盖时，再使用模型分类。"""
    prompt = f"""
你是退货原因分类器。请只输出 JSON，不要解释。

分类只能是：
- quality_issue
- standard_return
- manual_review

输出格式：
{{
  "reason_type": "quality_issue | standard_return | manual_review",
  "reply": "给用户的一句中文说明"
}}

退货原因：
{reason}
""".strip()

    response = get_json_llm().invoke(prompt)
    data = extract_json_block(response.content)
    reason_type = str(data.get("reason_type", "")).strip()
    reply = str(data.get("reply", "")).strip()

    if reason_type not in {"quality_issue", "standard_return", "manual_review"} or not reply:
        raise ValueError("invalid classifier result")
    return reason_type, reply


def classify_return_node(state: ReturnState):
    """给退货原因分类。"""
    reason = state.get("return_reason", "").strip()
    reason_type, reply = classify_by_rule(reason)

    if reason_type == "manual_review" and reason:
        try:
            reason_type, reply = classify_with_llm(reason)
        except Exception:
            pass

    return {"reason_type": reason_type, "messages": [AIMessage(content=reply)]}
