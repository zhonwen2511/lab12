from datetime import date

from langchain_core.messages import AIMessage

from return_engine.state import ReturnState
from return_engine.tools.db_tools import fetch_order_info
from return_engine.tools.policy_tools import calculate_days_between, get_return_policy_days


def validate_order_node(state: ReturnState):
    """检查订单是否存在，以及是否还在退货期内。"""
    order_id = state.get("order_id", "").strip()
    if not order_id:
        return {
            "is_valid_order": False,
            "approval_status": "pending",
            "messages": [AIMessage(content="请先告诉我订单号。")],
        }

    order_info = fetch_order_info.invoke({"order_id": order_id})
    if not order_info:
        return {
            "is_valid_order": False,
            "approval_status": "rejected",
            "messages": [AIMessage(content=f"没有找到订单号 {order_id}。")],
        }

    item_category = order_info["category"]
    policy_days = get_return_policy_days.invoke({"category": item_category})
    passed_days = calculate_days_between(order_info["buy_date"], date.today().isoformat())
    within_return_window = passed_days <= policy_days

    if not within_return_window:
        return {
            "is_valid_order": True,
            "within_return_window": False,
            "approval_status": "rejected",
            "item_category": item_category,
            "order_info": order_info,
            "messages": [
                AIMessage(
                    content=f"订单 {order_id} 已超过退货期。{item_category} 支持 {policy_days} 天退货，当前已购买 {passed_days} 天。"
                )
            ],
        }

    return {
        "is_valid_order": True,
        "within_return_window": True,
        "item_category": item_category,
        "order_info": order_info,
        "messages": [
            AIMessage(content=f"订单 {order_id} 校验通过，商品品类是 {item_category}，还在退货期内。")
        ],
    }
