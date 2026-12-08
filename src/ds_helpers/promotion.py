"""The promotion rule printed in Demo 4. It decides eligibility for independent review; it never promotes."""
from __future__ import annotations


def promotion_decision(
    candidate: dict,
    challenger: dict,
    min_auc_gain: float = 0.01,
    max_calibration_gap: float = 0.005,
    province_tolerance: float = 0.005,
) -> dict:
    """Is the challenger eligible for independent review?

    Both dicts carry `auc`, `calibration_gap` and `auc_by_province`. The challenger needs a large enough AUC
    gain, an acceptable calibration gap, and no province materially worse than the candidate.
    """
    reasons: list[str] = []
    gain = challenger["auc"] - candidate["auc"]
    if gain < min_auc_gain:
        reasons.append(f"AUC gain {gain:.4f} is below the required {min_auc_gain:.4f}")
    if challenger["calibration_gap"] > max_calibration_gap:
        reasons.append(f"calibration gap {challenger['calibration_gap']:.4f} exceeds {max_calibration_gap:.4f}")
    cand_prov, chal_prov = candidate.get("auc_by_province", {}), challenger.get("auc_by_province", {})
    for province in sorted(set(cand_prov) & set(chal_prov)):
        delta = chal_prov[province] - cand_prov[province]
        if delta < -province_tolerance:
            reasons.append(f"province {province} is worse than the candidate by {-delta:.4f}")
    return {"eligible": not reasons, "reasons": reasons}
