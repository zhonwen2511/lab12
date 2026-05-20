import json
from pathlib import Path
from uuid import uuid4

from langchain_core.tools import tool


DATA_FILE = Path(__file__).resolve().parents[3] / "data" / "mock_db.json"


def read_db() -> dict:
    with DATA_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_db(data: dict) -> None:
    with DATA_FILE.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


@tool
def fetch_order_info(order_id: str):
    """根据订单号查询订单信息。"""
    return read_db().get("orders", {}).get(order_id)


@tool
def update_order_status(order_id: str, status: str):
    """更新订单退货状态。"""
    db = read_db()
    order = db.get("orders", {}).get(order_id)
    if not order:
        return {"success": False, "message": "订单不存在"}

    order["return_status"] = status
    write_db(db)
    return {"success": True, "order_id": order_id, "return_status": status}


@tool
def create_return_record(order_id: str, reason: str):
    """创建退货记录。"""
    db = read_db()
    order = db.get("orders", {}).get(order_id)
    if not order:
        return {"success": False, "message": "订单不存在"}

    return_code = f"RET-{uuid4().hex[:8].upper()}"
    record = {
        "order_id": order_id,
        "reason": reason,
        "return_code": return_code,
        "status": "approved",
    }
    db.setdefault("returns", []).append(record)
    order["return_status"] = "approved"
    write_db(db)
    return {"success": True, "return_code": return_code, "record": record}
