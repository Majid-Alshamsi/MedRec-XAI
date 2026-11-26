"""Formatting for model confidence values shown in the interface."""


def format_confidence(probability: float) -> str:
    pct = probability * 100
    if pct >= 99.95:
        return ">99.9%"
    if 0 < pct < 0.1:
        return "<0.1%"
    return f"{pct:.1f}%"

