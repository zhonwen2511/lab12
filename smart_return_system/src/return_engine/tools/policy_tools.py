from datetime import date

from langchain_core.tools import tool


RETURN_POLICIES = {
    "电子产品": 7,
    "服饰": 15,
    "家居": 30,
}


@tool
def get_return_policy_days(category: str):
    """查询某个品类支持多少天退货。"""
    return RETURN_POLICIES.get(category, 7)


def calculate_days_between(buy_date: str, today: str) -> int:
    """计算购买日期距离今天多少天。"""
    return (date.fromisoformat(today) - date.fromisoformat(buy_date)).days
