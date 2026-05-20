import sys
from pathlib import Path


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage

from return_engine.graph import build_graph
from return_engine.tools.policy_tools import RETURN_POLICIES


RETURN_HINTS = ("退货", "退款", "换货", "售后", "订单", "损坏", "破损", "不喜欢", "不合适")
POLICY_QUERY_KEYWORDS = ("退货期", "退货政策", "退货天数", "支持多少天退货", "多久退货")


def configure_console_encoding():
    """尽量保证 Windows 控制台使用 UTF-8。"""
    for name in ("stdin", "stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def export_graph_png(output_path: str = "smart_return.png"):
    """在程序结束后导出流程图。"""
    graph_png = build_graph().get_graph().draw_mermaid_png()
    output_file = Path(output_path)
    output_file.write_bytes(graph_png)
    return output_file.resolve()


def is_return_request(user_query: str, session_state: dict) -> bool:
    """判断当前输入是否应该进入退货流程。"""
    text = user_query.strip()
    if any(word in text for word in POLICY_QUERY_KEYWORDS):
        return False
    if any(word in text for word in RETURN_HINTS):
        return True
    if any(state_key in session_state for state_key in ("order_id", "return_reason")):
        return True
    return False


def query_return_policy(user_query: str) -> str | None:
    """尝试从用户输入中匹配品类并返回退货政策。"""
    text = user_query.strip()
    for category in RETURN_POLICIES.keys():
        if category in text:
            days = RETURN_POLICIES[category]
            return f"{category}支持{days}天退货。"
    for alias, category in [("衣服", "服饰"), ("衣服", "服饰"), ("电子产品", "电子产品"), ("电子", "电子产品"), ("家电", "家居"), ("家具", "家居")]:
        if alias in text:
            days = RETURN_POLICIES[category]
            return f"{category}支持{days}天退货。"
    return None


def build_chat_reply(user_query: str) -> str:
    """处理简单闲聊。"""
    text = user_query.strip()
    if text in {"你好", "您好", "hi", "hello"}:
        return "你好，我是 Smart-Return 退货助手。你可以直接告诉我订单号和退货原因，我来帮你处理。"
    if text in {"谢谢", "thanks", "thank you"}:
        return "不客气。需要退货、退款或查询订单问题时，直接告诉我就可以。"
    return "我是一个退货助手。你可以直接说“我要退订单123”或者描述一下退货原因。"


def run_return_case(user_query: str, session_state: dict) -> dict:
    """运行一轮退货流程。"""
    app = build_graph()
    history = list(session_state.get("messages", []))
    history.append(HumanMessage(content=user_query))

    state = dict(session_state)
    state.update(
        {
            "messages": history,
            "user_query": user_query,
            "approval_status": state.get("approval_status", "pending"),
        }
    )
    return app.invoke(state)


def run_chat_case(user_query: str, session_state: dict) -> dict:
    """运行一轮闲聊回复。"""
    history = list(session_state.get("messages", []))
    history.append(HumanMessage(content=user_query))
    history.append(AIMessage(content=build_chat_reply(user_query)))

    state = dict(session_state)
    state.update({"messages": history, "user_query": user_query})
    return state


def run_case(user_query: str, session_state: dict | None = None) -> dict:
    """根据输入类型选择闲聊、退货流程或政策查询。"""
    state = dict(session_state or {})
    policy_reply = query_return_policy(user_query)
    if policy_reply:
        history = list(session_state.get("messages", []))
        history.append(HumanMessage(content=user_query))
        history.append(AIMessage(content=policy_reply))
        state.update({"messages": history, "user_query": user_query})
        return state
    if is_return_request(user_query, state):
        return run_return_case(user_query, state)
    return run_chat_case(user_query, state)


def get_latest_ai_message(state: dict) -> str:
    """取最后一条助手消息。"""
    for message in reversed(state.get("messages", [])):
        if isinstance(message, AIMessage):
            return str(message.content)
    return ""


def format_result(state: dict) -> str:
    """把状态整理成适合命令行显示的结果。"""
    if not state.get("order_id") or not state.get("return_reason"):
        return get_latest_ai_message(state) or "请继续补充退货信息。"

    status_map = {
        "approved": "已通过",
        "rejected": "已拒绝",
        "pending": "待人工处理",
    }

    lines = [
        "处理结果：",
        f"- 订单号：{state.get('order_id', '未识别')}",
        f"- 商品品类：{state.get('item_category', '未知')}",
        f"- 原因分类：{state.get('reason_type', 'unknown')}",
        f"- 审批状态：{status_map.get(state.get('approval_status'), state.get('approval_status', 'unknown'))}",
    ]

    if state.get("refund_amount") is not None:
        lines.append(f"- 退款金额：{state['refund_amount']} 元")
    if state.get("return_code"):
        lines.append(f"- 退货码：{state['return_code']}")
    if state.get("approval_status") != "approved":
        latest = get_latest_ai_message(state)
        if latest:
            lines.append(f"- 系统说明：{latest}")

    return "\n".join(lines)


def should_reset_session(state: dict) -> bool:
    """审批结束后清空当前退货会话。"""
    if state.get("approval_status") in {"approved", "rejected"}:
        return True
    latest = get_latest_ai_message(state)
    return "人工" in latest


def interactive_chat():
    """启动命令行交互。"""
    print("Smart-Return AI 已启动。")
    print("你可以先打招呼，也可以直接说退货需求。")
    print("例如：你好 / 我要退订单123 / 订单123屏幕坏了想退货")
    print("输入 reset 重置会话，输入 exit 或 quit 结束。")

    session_state: dict = {}

    while True:
        user_query = input("\n你：").strip()
        if user_query.lower() in {"exit", "quit"}:
            print("助手：本次会话结束。")
            break
        if user_query.lower() == "reset":
            session_state = {}
            print("助手：当前会话已重置。")
            continue
        if not user_query:
            print("助手：请输入你的问题，或者直接描述退货需求。")
            continue

        session_state = run_case(user_query, session_state)
        print(f"\n助手：{format_result(session_state)}")

        if should_reset_session(session_state):
            session_state = {}


if __name__ == "__main__":
    configure_console_encoding()
    try:
        interactive_chat()
    finally:
        try:
            path = export_graph_png()
            print(f"已生成流程图：{path}")
        except Exception as exc:
            print(f"流程图生成失败：{exc}")
