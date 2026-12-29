"""Safe deterministic Python math engine for audit calculations (zero LLM arithmetic)."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any


_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}

_SAFE_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS = {
    "round": round,
    "abs": abs,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
}


def safe_eval_expression(expression: str) -> float:
    """Safely evaluate a pure arithmetic expression using Python's AST module."""
    cleaned = expression.strip().replace(",", "").replace("$", "").replace("₹", "")
    if not cleaned:
        raise ValueError("Empty expression.")

    tree = ast.parse(cleaned, mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ZeroDivisionError("Division by zero.")
            return _SAFE_BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return _SAFE_UNARYOPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            args = [_eval(a) for a in node.args]
            return _SAFE_FUNCS[node.func.id](*args)
        raise ValueError(f"Disallowed syntax in math expression: {expression!r}")

    result = _eval(tree)
    return round(float(result), 4)


def run_verified_calculations(calculations: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Evaluate a list of {'label': ..., 'expression': ..., 'unit': ...} audit formulas."""
    outputs: list[dict[str, Any]] = []
    for item in calculations:
        label = str(item.get("label", "Calculation")).strip()
        expr = str(item.get("expression", "")).strip()
        unit = str(item.get("unit", "")).strip()
        if not expr:
            continue
        try:
            value = safe_eval_expression(expr)
            outputs.append(
                {
                    "label": label,
                    "expression": expr,
                    "value": value,
                    "unit": unit,
                    "status": "VERIFIED",
                }
            )
        except Exception as exc:
            outputs.append(
                {
                    "label": label,
                    "expression": expr,
                    "value": None,
                    "unit": unit,
                    "status": f"ERROR: {exc}",
                }
            )
    return outputs


def compute_core_audit_ratios(
    revenue: float,
    net_profit: float,
    total_debt: float,
    total_equity: float,
    current_assets: float,
    current_liabilities: float,
    tier1_capital: float = 0.0,
    risk_weighted_assets: float = 0.0,
) -> dict[str, Any]:
    """Deterministic financial ratio calculator with standard regulatory benchmark checks."""
    ratios = {
        "Net Profit Margin (%)": round((net_profit / revenue) * 100, 2) if revenue else None,
        "Debt-to-Equity (x)": round(total_debt / total_equity, 2) if total_equity else None,
        "Current Ratio (x)": round(current_assets / current_liabilities, 2) if current_liabilities else None,
        "ROE (%)": round((net_profit / total_equity) * 100, 2) if total_equity else None,
    }
    if risk_weighted_assets > 0:
        ratios["CET1 / Tier-1 CAR (%)"] = round((tier1_capital / risk_weighted_assets) * 100, 2)

    flags: list[str] = []
    if ratios["Debt-to-Equity (x)"] is not None and ratios["Debt-to-Equity (x)"] > 2.0:
        flags.append("Leverage Alert: Debt-to-Equity exceeds 2.0x threshold.")
    if ratios["Current Ratio (x)"] is not None and ratios["Current Ratio (x)"] < 1.25:
        flags.append("Liquidity Alert: Current Ratio is below 1.25x coverage.")
    if "CET1 / Tier-1 CAR (%)" in ratios and ratios["CET1 / Tier-1 CAR (%)"] < 11.5:
        flags.append("Capital Alert: Tier-1 CAR is below the 11.5% regulatory comfort buffer.")

    return {"ratios": ratios, "flags": flags}
