"""Deterministic temperature rules. No LLM / ML here (safety-critical)."""
import math
from datetime import datetime

# Configurable cargo-specific thresholds (deg C, minutes).
CARGO_PROFILES = {
    "vaccines":      {"min_c": 2.0,   "max_c": 8.0,   "minor_margin_c": 1.0, "critical_margin_c": 4.0, "major_minutes": 30, "critical_minutes": 60},
    "fresh_produce": {"min_c": 0.0,   "max_c": 4.0,   "minor_margin_c": 1.0, "critical_margin_c": 4.0, "major_minutes": 40, "critical_minutes": 90},
    "chilled_dairy": {"min_c": 1.0,   "max_c": 5.0,   "minor_margin_c": 2.0, "critical_margin_c": 4.0, "major_minutes": 40, "critical_minutes": 90},
    "frozen_food":   {"min_c": -25.0, "max_c": -18.0, "minor_margin_c": 2.0, "critical_margin_c": 6.0, "major_minutes": 40, "critical_minutes": 90},
}
MIN_CONSECUTIVE = 2          # readings out of range before an excursion is declared (debounce)
RECOVERY_READINGS = 3        # consecutive in-range readings required to call recovery
STUCK_READINGS = 6           # identical consecutive readings => stuck sensor
SENSOR_VALID_RANGE = (-60.0, 70.0)
READING_INTERVAL_MIN = 10


def _valid(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v)) and SENSOR_VALID_RANGE[0] <= v <= SENSOR_VALID_RANGE[1]


def sensor_fault(temps: list) -> str | None:
    """Return a reason string if the tail of the series indicates a sensor failure."""
    if not temps:
        return "no readings"
    if not _valid(temps[-1]):
        return "invalid or missing reading"
    tail = temps[-STUCK_READINGS:]
    if len(tail) == STUCK_READINGS and all(_valid(t) for t in tail) and max(tail) - min(tail) < 0.01:
        return f"stuck sensor: {STUCK_READINGS} identical readings ({tail[-1]} C)"
    return None


def classify_severity(deviation_c: float, duration_min: float, profile: dict) -> str:
    if deviation_c >= profile["critical_margin_c"] or duration_min >= profile["critical_minutes"]:
        return "critical"
    if deviation_c >= profile["minor_margin_c"] or duration_min >= profile["major_minutes"]:
        return "major"
    return "minor"


def detect(shipment_id: str, cargo_type: str, readings: list[dict]) -> dict:
    """readings: [{seq, ts, temp_c}] ordered by seq. Returns a detection result dict."""
    profile = CARGO_PROFILES[cargo_type]
    temps = [r["temp_c"] for r in readings]
    base = {"shipment_id": shipment_id, "cargo_type": cargo_type, "profile": profile,
            "current_temp_c": temps[-1] if temps else None, "detect_seq": readings[-1]["seq"] if readings else None}

    reason = sensor_fault(temps)
    if reason:
        start = readings[-STUCK_READINGS]["seq"] if len(readings) >= STUCK_READINGS else readings[-1]["seq"]
        return {**base, "status": "excursion", "event_type": "sensor_failure", "severity": "major",
                "start_seq": start, "start_ts": readings[-1]["ts"], "duration_min": STUCK_READINGS * READING_INTERVAL_MIN,
                "peak_c": None, "deviation_c": None, "detail": reason}

    # trailing run of out-of-range readings
    lo, hi = profile["min_c"], profile["max_c"]
    run = []
    for r in reversed(readings):
        if r["temp_c"] > hi or r["temp_c"] < lo:
            run.append(r)
        else:
            break
    run.reverse()
    if len(run) < MIN_CONSECUTIVE:
        return {**base, "status": "normal", "event_type": None, "severity": None, "detail": "within range"}

    high = run[-1]["temp_c"] > hi
    devs = [(r["temp_c"] - hi) if high else (lo - r["temp_c"]) for r in run]
    deviation = max(devs)
    peak = max(r["temp_c"] for r in run) if high else min(r["temp_c"] for r in run)
    duration = len(run) * READING_INTERVAL_MIN
    return {**base, "status": "excursion", "event_type": "high_temp" if high else "low_temp",
            "severity": classify_severity(deviation, duration, profile),
            "start_seq": run[0]["seq"], "start_ts": run[0]["ts"], "duration_min": duration,
            "peak_c": round(peak, 2), "deviation_c": round(deviation, 2),
            "detail": f"{len(run)} consecutive readings {'above' if high else 'below'} range"}


def check_recovery(cargo_type: str, readings: list[dict]) -> dict:
    """Recovery = last RECOVERY_READINGS readings valid and in range, and sensor not faulty."""
    profile = CARGO_PROFILES[cargo_type]
    temps = [r["temp_c"] for r in readings]
    fault = sensor_fault(temps)
    tail = temps[-RECOVERY_READINGS:]
    in_range = len(tail) == RECOVERY_READINGS and all(
        _valid(t) and profile["min_c"] <= t <= profile["max_c"] for t in tail)
    return {"recovered": bool(in_range and not fault), "tail": tail, "sensor_fault": fault,
            "required_consecutive": RECOVERY_READINGS,
            "latest_temp_c": temps[-1] if temps else None}


def minutes_between(a: str, b: str) -> float:
    return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds() / 60
