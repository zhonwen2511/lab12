from langchain_core.messages import AIMessage

from return_engine.state import ReturnState
from return_engine.tools.db_tools import create_return_record, update_order_status


def execute_return_node(state: ReturnState):
    """写入退货记录并生成退货码。"""
    order_id = state["order_id"]
    return_reason = state.get("return_reason", "")

    status_result = update_order_status.invoke({"order_id": order_id, "status": "processing"})
    if not status_result.get("success"):
        return {
            "execution_result": status_result,
            "messages": [AIMessage(content="退货执行失败，订单状态更新失败。")],
        }

    record_result = create_return_record.invoke({"order_id": order_id, "reason": return_reason})
    if not record_result.get("success"):
        return {
            "execution_result": record_result,
            "messages": [AIMessage(content="退货执行失败，退货记录创建失败。")],
        }

    refund_amount = state.get("order_info", {}).get("price", 0)
    return_code = record_result["return_code"]

    return {
        "approval_status": "approved",
        "refund_amount": refund_amount,
        "return_code": return_code,
        "execution_result": record_result,
        "messages": [
            AIMessage(content=f"退货申请已通过，退款金额为 {refund_amount} 元，退货码为 {return_code}。")
        ],
    }
