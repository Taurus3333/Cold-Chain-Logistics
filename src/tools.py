"""Agent tools. Every tool returns a structured dict and never raises.

Read tools: get_shipment_details, get_temperature_history, get_refrigeration_status, get_weather,
            retrieve_cold_chain_sop.
Action tools (simulated but really executed + persisted): notify_driver,
            request_refrigeration_inspection, create_incident. Actions are idempotent on
            (incident_id, tool) so a resumed/replayed workflow can never act twice.
"""
import json
import time
from functools import lru_cache

import pandas as pd
import requests

from src import db
from src.config import (DATASET_PATH, SOP_KB_PATH, WEATHER_RETRIES, WEATHER_TIMEOUT_S, WEATHER_URL, get_logger)
from src.detection import CARGO_PROFILES

log = get_logger("tools")

# ---------------------------------------------------------------- read tools
@lru_cache(maxsize=1)
def _logistics_df() -> pd.DataFrame | None:
    try:
        cols = ["vehicle_gps_latitude", "vehicle_gps_longitude", "traffic_congestion_level", "port_congestion_level",
                "weather_condition_severity", "delay_probability", "risk_classification"]
        return pd.read_csv(DATASET_PATH, usecols=cols)
    except Exception as e:  # graceful degradation
        log.warning("logistics dataset unavailable", extra={"ctx": {"error": str(e)}})
        return None


def _regional_context(lat: float, lon: float) -> dict:
    """Aggregate Kaggle logistics rows near the shipment GPS. Context only, NOT shipment records."""
    df = _logistics_df()
    if df is None:
        return {"available": False}
    near = df[(df.vehicle_gps_latitude.sub(lat).abs() < 3) & (df.vehicle_gps_longitude.sub(lon).abs() < 3)]
    scope = "within 3 degrees of shipment GPS"
    if len(near) < 30:
        near, scope = df, "full dataset (too few nearby rows)"
    return {"available": True, "source": "Kaggle logistics-and-supply-chain-dataset (contextual, not shipment-linked)",
            "scope": scope, "rows": int(len(near)),
            "avg_traffic_congestion": round(float(near.traffic_congestion_level.mean()), 2),
            "avg_port_congestion": round(float(near.port_congestion_level.mean()), 2),
            "avg_weather_severity": round(float(near.weather_condition_severity.mean()), 2),
            "avg_delay_probability": round(float(near.delay_probability.mean()), 2),
            "dominant_risk_class": str(near.risk_classification.mode().iloc[0])}


def get_shipment_details(shipment_id: str) -> dict:
    s = db.get_shipment(shipment_id)
    if not s:
        return {"ok": False, "error": f"unknown shipment {shipment_id}"}
    prof = CARGO_PROFILES[s["cargo_type"]]
    return {"ok": True, "shipment_id": shipment_id, "cargo_type": s["cargo_type"], "origin": s["origin"],
            "destination": s["destination"], "lat": s["lat"], "lon": s["lon"], "carrier": s["carrier"],
            "permitted_range_c": [prof["min_c"], prof["max_c"]], "synthetic": True,
            "logistics_context": _regional_context(s["lat"], s["lon"])}


def get_temperature_history(shipment_id: str, last_n: int = 24) -> dict:
    last_n = max(1, min(int(last_n), 200))
    rows = db.get_readings(shipment_id, last_n)
    if not rows:
        return {"ok": False, "error": "no readings"}
    temps = [r["temp_c"] for r in rows]
    return {"ok": True, "shipment_id": shipment_id, "count": len(rows), "min_c": min(temps), "max_c": max(temps),
            "latest_c": temps[-1], "readings": rows, "synthetic": True}


def get_refrigeration_status(shipment_id: str) -> dict:
    e = db.get_equipment(shipment_id)
    if not e:
        return {"ok": False, "error": "no equipment record"}
    fault = e["unit_status"] in ("fault", "degraded") or e["compressor"] == "fault"
    sensor_fault = e["sensor_status"] != "ok"
    return {"ok": True, **e, "equipment_fault": fault, "sensor_fault": sensor_fault, "synthetic": True}


def get_weather(latitude: float, longitude: float) -> dict:
    """Open-Meteo current conditions with timeout + bounded retries + graceful degradation."""
    params = {"latitude": latitude, "longitude": longitude,
              "current": "temperature_2m,wind_speed_10m,precipitation,weather_code"}
    last = ""
    for attempt in range(1, WEATHER_RETRIES + 1):
        try:
            r = requests.get(WEATHER_URL, params=params, timeout=WEATHER_TIMEOUT_S)
            r.raise_for_status()
            cur = r.json()["current"]
            return {"ok": True, "source": "open-meteo", "ambient_temp_c": cur["temperature_2m"],
                    "wind_kmh": cur["wind_speed_10m"], "precipitation_mm": cur["precipitation"],
                    "weather_code": cur["weather_code"]}
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            log.warning("weather attempt failed", extra={"ctx": {"attempt": attempt, "error": last}})
            if attempt < WEATHER_RETRIES:
                time.sleep(0.5 * 2 ** (attempt - 1))
    return {"ok": False, "degraded": True, "error": last,
            "note": "Weather unavailable; continue without ambient context."}


# ---------------------------------------------------------------- SOP retrieval
@lru_cache(maxsize=1)
def _sop_kb() -> list[dict]:
    return json.loads(SOP_KB_PATH.read_text(encoding="utf-8"))


def retrieve_cold_chain_sop(event_type: str, cargo_type: str, query: str = "", equipment_fault: bool = False,
                            top_k: int = 3) -> dict:
    """Metadata filter (event_type, cargo_type) then keyword scoring. No embeddings needed at POC scale."""
    terms = set((query + " " + event_type.replace("_", " ")).lower().split())
    scored = []
    for d in _sop_kb():
        if event_type not in d["event_types"] or cargo_type not in d["cargo_types"]:
            continue
        score = sum(1 for k in d["keywords"] if k in terms or any(k in t for t in terms))
        if equipment_fault and d["id"] == "SOP-EQUIP-01":
            score += 5
        if d["id"] == "SOP-ESC-01":
            score += 1
        scored.append((score, d))
    scored.sort(key=lambda x: -x[0])
    hits = [{"id": d["id"], "title": d["title"], "source": d["source"], "score": s, "text": d["text"],
             "actions": d["actions"]} for s, d in scored[:top_k]]
    return {"ok": bool(hits), "count": len(hits), "sections": hits,
            "note": "" if hits else "No SOP matched; escalate to a human."}


# ---------------------------------------------------------------- action tools
def create_incident(shipment_id: str, event_type: str, severity: str, start_seq: int, summary: str = "") -> dict:
    incident_id = f"INC-{shipment_id}-{start_seq}"  # deterministic => idempotent
    existing = db.get_incident(incident_id)
    row = db.upsert_incident(incident_id, shipment_id, event_type, severity, "open", summary)
    return {"ok": True, "incident_id": incident_id, "created": existing is None, "incident": row}


def _run_action(incident_id: str, shipment_id: str, tool: str, args: dict, effect: dict) -> dict:
    key = f"{incident_id}:{tool}"
    prior = db.get_action(key)
    if prior:  # idempotency: never act twice for the same incident+tool
        return {**json.loads(prior["result"]), "idempotent_replay": True}
    result = {"ok": True, "tool": tool, "incident_id": incident_id, **effect, "executed_at": db.now_iso()}
    db.save_action(key, incident_id, tool, args, result, "executed")
    db.apply_action_effect(shipment_id, tool)
    return result


def notify_driver(incident_id: str, shipment_id: str, message: str) -> dict:
    ship = db.get_shipment(shipment_id)
    if not ship:
        return {"ok": False, "error": "unknown shipment"}
    return _run_action(incident_id, shipment_id, "notify_driver", {"message": message},
                       {"channel": "driver_app_sms (simulated)", "recipient": f"driver@{ship['carrier']}",
                        "message": message, "delivery_status": "delivered", "acknowledged": True})


def request_refrigeration_inspection(incident_id: str, shipment_id: str, reason: str,
                                     priority: str = "high") -> dict:
    if priority not in ("normal", "high", "urgent"):
        priority = "high"
    return _run_action(incident_id, shipment_id, "request_refrigeration_inspection",
                       {"reason": reason, "priority": priority},
                       {"work_order": f"WO-{shipment_id}-{incident_id[-3:]}", "priority": priority, "reason": reason,
                        "eta_minutes": 45, "status": "dispatched (simulated)"})


# ---------------------------------------------------------------- LLM tool schemas (read-only tools only)
READ_TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "get_shipment_details", "description": "Shipment metadata, permitted range and regional logistics context.",
     "parameters": {"type": "object", "properties": {"shipment_id": {"type": "string"}}, "required": ["shipment_id"]}}},
    {"type": "function", "function": {"name": "get_temperature_history", "description": "Recent temperature readings.",
     "parameters": {"type": "object", "properties": {"shipment_id": {"type": "string"}, "last_n": {"type": "integer"}}, "required": ["shipment_id"]}}},
    {"type": "function", "function": {"name": "get_refrigeration_status", "description": "Refrigeration unit, door and sensor status.",
     "parameters": {"type": "object", "properties": {"shipment_id": {"type": "string"}}, "required": ["shipment_id"]}}},
    {"type": "function", "function": {"name": "get_weather", "description": "Current ambient weather at GPS coordinates (Open-Meteo). Useful when high ambient temperature may explain a high-temperature excursion.",
     "parameters": {"type": "object", "properties": {"latitude": {"type": "number"}, "longitude": {"type": "number"}}, "required": ["latitude", "longitude"]}}},
]
READ_TOOLS = {"get_shipment_details": get_shipment_details, "get_temperature_history": get_temperature_history,
              "get_refrigeration_status": get_refrigeration_status, "get_weather": get_weather}

# Only these may be proposed by the LLM and executed after human approval (tool authorization allowlist).
ACTION_ALLOWLIST = {"notify_driver", "request_refrigeration_inspection"}
