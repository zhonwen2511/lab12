from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class ReturnState(TypedDict, total=False):
    """LangGraph 在各节点之间共享的状态。

    “解析 -> 校验 -> 分类 -> 审批 -> 执行”。
    """

    # 对话历史。LangGraph 会把新消息自动追加到这个列表里。
    messages: Annotated[list, add_messages]

    # 用户当前这一轮输入的原始文本。
    user_query: str

    # 从用户输入里提取出的订单号，例如 "123"。
    order_id: str

    # 用户给出的退货原因，例如 "屏幕损坏"、"不喜欢了"。
    return_reason: str

    # 退货原因分类结果。
    # 可选值：quality_issue / standard_return / manual_review
    reason_type: str

    # 商品品类，例如 "电子产品"、"服饰"。
    # 这个字段来自模拟数据库中的订单信息。
    item_category: str

    # 订单是否存在、格式是否有效。
    is_valid_order: bool

    # 当前订单是否仍在退货期内。
    within_return_window: bool

    # 审批状态。
    # 可选值：pending / approved / rejected
    approval_status: str

    # 审批通过后返回的退款金额。
    refund_amount: float

    # 审批通过后生成的退货码。
    return_code: str

    # 从模拟数据库查到的完整订单信息。
    # 例如购买日期、价格、品类等。
    order_info: dict

    # 执行节点返回的原始结果，方便调试或后续扩展。
    execution_result: dict
