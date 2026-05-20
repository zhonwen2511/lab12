from return_engine.state import ReturnState


def route_approval(state: ReturnState):
    """根据校验和分类结果决定审批路径。"""
    if not state.get("is_valid_order"):
        return "rejected"
    if not state.get("within_return_window"):
        return "rejected"
    if state.get("reason_type") in {"quality_issue", "standard_return"}:
        return "approved"
    return "manual_review"
