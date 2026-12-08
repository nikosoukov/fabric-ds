"""A small model card: what the model is for, what it is not for, and what it was trained on."""
from __future__ import annotations


def build_model_card(
    *,
    model_name: str,
    version: int,
    intended_use: str,
    limitations: list[str],
    training_table: str,
    data_version: int | str,
    metrics: dict,
    owner: str,
) -> dict:
    """Collect the facts an independent reviewer asks for first. Synthetic data only."""
    return {
        "model_name": model_name,
        "version": int(version),
        "intended_use": intended_use,
        "limitations": list(limitations),
        "training_table": training_table,
        "data_version": str(data_version),
        "metrics": dict(metrics),
        "owner": owner,
        "data_note": "SYNTHETIC DATA · for training only · no OSFI or OCA data",
    }


def render_model_card_md(card: dict) -> str:
    """Render the card as Markdown for logging next to the model."""
    lines = [
        f"# Model card: {card['model_name']} v{card['version']}",
        "",
        f"_{card['data_note']}_",
        "",
        "## Intended use",
        card["intended_use"],
        "",
        "## Limitations",
        *[f"- {item}" for item in card["limitations"]],
        "",
        "## Training data",
        f"- Table: {card['training_table']}",
        f"- Data version: {card['data_version']}",
        "",
        "## Performance (out-of-time test)",
        "| Metric | Value |",
        "|---|---|",
        *[f"| {key} | {value:.4f} |" if isinstance(value, float) else f"| {key} | {value} |" for key, value in card["metrics"].items()],
        "",
        "## Owner",
        card["owner"],
        "",
    ]
    return "\n".join(lines)
