from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from return_engine.edges.router import route_approval
from return_engine.nodes.classifier import classify_return_node
from return_engine.nodes.executor import execute_return_node
from return_engine.nodes.parser import parse_return_request_node
from return_engine.nodes.validator import validate_order_node
from return_engine.state import ReturnState


def ask_for_missing_info_node(state: ReturnState):
    """缺少必要信息时给用户提示。

    这个节点本身不做业务判断，只负责追问。
    这样图结构会更清楚：解析失败时，不是报错，而是回到“补信息”。
    """

    order_id = state.get("order_id", "").strip()
    return_reason = state.get("return_reason", "").strip()

    if not order_id and not return_reason:
        reply = "我还需要订单号和退货原因，请一起告诉我。"
    elif not order_id:
        reply = "我已经记录了退货原因，请再补充一下订单号。"
    else:
        reply = f"我已经识别到订单号 {order_id}，请再说一下退货原因。"

    return {"approval_status": "pending", "messages": [AIMessage(content=reply)]}


def approve_return_node(state: ReturnState):
    """根据路由结果写入审批状态。

    `route_approval()` 只负责返回一条路径。
    这个节点再把路径转换成真正写入状态的字段和回复文本。
    """

    route = route_approval(state)
    replies = {
        "approved": "审批通过，开始为你生成退货记录。",
        "manual_review": "这个退货原因需要人工审核，流程先暂停在这里。",
        "rejected": "审批未通过，本次退货申请结束。",
    }
    status_map = {
        "approved": "approved",
        "manual_review": "pending",
        "rejected": "rejected",
    }
    return {
        "approval_status": status_map[route],
        "messages": [AIMessage(content=replies[route])],
    }


def finish_node(state: ReturnState):
    """退货流程完成后返回确认信息。"""
    return_code = state.get("return_code", "")
    return {
        "messages": [AIMessage(content=f"退货流程已完成，请保留退货单号 {return_code}。如有需要可随时联系我们。")],
    }


def parse_router(state: ReturnState):
    """解析后判断信息是否已经齐全。"""
    if state.get("order_id") and state.get("return_reason"):
        return "continue"
    return "need_more_info"


def validation_router(state: ReturnState):
    """订单校验通过才继续往下走。"""
    if state.get("is_valid_order") and state.get("within_return_window"):
        return "continue"
    return "end"


def approval_router(state: ReturnState):
    """审批通过才进入执行节点。"""
    if state.get("approval_status") == "approved":
        return "execute"
    return "end"


def build_graph():
    """构建退货流程图。

    1. 解析用户输入
    2. 追问信息
    3. 校验订单
    4. 分类原因
    5. 审批退货
    6. 执行退货
    7. 确认完成
    """

    graph = StateGraph(ReturnState)

    graph.add_node("parse_request", parse_return_request_node)
    graph.add_node("ask_for_missing_info", ask_for_missing_info_node)
    graph.add_node("validate_order", validate_order_node)
    graph.add_node("classify_reason", classify_return_node)
    graph.add_node("approve_return", approve_return_node)
    graph.add_node("execute_return", execute_return_node)
    graph.add_node("finish", finish_node)

    # 先解析用户输入，尝试拿到订单号和退货原因。
    graph.add_edge(START, "parse_request")
    graph.add_conditional_edges(
        "parse_request",
        parse_router,
        {"continue": "validate_order", "need_more_info": "ask_for_missing_info"},
    )

    # 信息不够时，结束当前这一轮，等待用户下一次补充输入。
    graph.add_edge("ask_for_missing_info", END)
    graph.add_conditional_edges(
        "validate_order",
        validation_router,
        {"continue": "classify_reason", "end": END},
    )

    # 订单有效后，再判断退货原因属于哪一类。
    graph.add_edge("classify_reason", "approve_return")
    graph.add_conditional_edges(
        "approve_return",
        approval_router,
        {"execute": "execute_return", "end": END},
    )

    # 真正写入退货记录的动作只放在最后一步，确认完成后再结束。
    graph.add_edge("execute_return", "finish")
    graph.add_edge("finish", END)

    return graph.compile()
