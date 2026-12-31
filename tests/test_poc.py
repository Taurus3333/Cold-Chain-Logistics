import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["GROQ_API_KEY"] = ""
os.environ["OPENAI_API_KEY"] = ""

from src import agent, db, llm, tools  # noqa: E402
from src.detection import check_recovery, detect  # noqa: E402
from src.scenarios import build_scenarios  # noqa: E402

SCEN = build_scenarios()


@pytest.fixture(autouse=True)
def fresh():
    db.seed_all()


def run_to_end(key, approve=True):
    sid = SCEN[key]["shipment_id"]
    tid = agent.new_thread_id(sid)
    list(agent.stream_run(tid, sid))
    st = agent.get_state(tid)
    if st["waiting_approval"]:
        list(agent.stream_run(tid, resume={"approved": approve, "approver": "t"}))
    return tid, agent.get_state(tid)["values"]


# ---------------- deterministic detection
@pytest.mark.parametrize("key,etype,sev", [
    ("normal", None, None), ("high_temp", "high_temp", "major"), ("low_temp", "low_temp", "major"),
    ("refrigeration_failure", "high_temp", "critical"), ("sensor_failure", "sensor_failure", "major")])
def test_detection(key, etype, sev):
    s = SCEN[key]
    rd = db.get_readings(s["shipment_id"])
    d = detect(s["shipment_id"], s["cargo_type"], rd)
    assert d.get("event_type") == etype
    assert d.get("severity") == sev


def test_recovery_rule():
    rd = [{"seq": i, "ts": "x", "temp_c": t} for i, t in enumerate([9, 7, 6.5, 6.0, 5.5])]
    assert check_recovery("vaccines", rd)["recovered"] is True
    rd[-1]["temp_c"] = 9
    assert check_recovery("vaccines", rd)["recovered"] is False


# ---------------- tools
def test_sop_retrieval_filters_and_cites():
    r = tools.retrieve_cold_chain_sop("sensor_failure", "frozen_food", "sensor stuck")
    assert r["sections"][0]["id"] == "SOP-SENSOR-01" and r["sections"][0]["source"]
    r2 = tools.retrieve_cold_chain_sop("high_temp", "vaccines", "compressor fault", True)
    assert r2["sections"][0]["id"] == "SOP-EQUIP-01"


def test_weather_failure_degrades(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: (_ for _ in ()).throw(requests.Timeout("boom")))
    monkeypatch.setattr("src.tools.WEATHER_RETRIES", 2)
    r = tools.get_weather(33.4, -112.0)
    assert r["ok"] is False and r["degraded"] is True


def test_weather_live_or_degraded():
    r = tools.get_weather(33.45, -112.07)  # real Open-Meteo call if network is available
    assert r["ok"] is True or r["degraded"] is True
    print("weather:", r)


def test_actions_idempotent():
    inc = tools.create_incident("SHP-1002", "high_temp", "major", 18)
    a = tools.notify_driver(inc["incident_id"], "SHP-1002", "check door")
    b = tools.notify_driver(inc["incident_id"], "SHP-1002", "check door")
    assert not a.get("idempotent_replay") and b["idempotent_replay"] is True
    assert len(db.list_actions(inc["incident_id"])) == 1
    assert tools.create_incident("SHP-1002", "high_temp", "major", 18)["created"] is False


# ---------------- workflow (deterministic fallback, no LLM keys)
def test_normal_no_incident():
    tid = agent.new_thread_id("SHP-1001")
    list(agent.stream_run(tid, "SHP-1001"))
    assert db.list_incidents() == []


def test_interrupt_then_approve_recovers():
    sid = SCEN["high_temp"]["shipment_id"]
    tid = agent.new_thread_id(sid)
    list(agent.stream_run(tid, sid))
    assert agent.get_state(tid)["waiting_approval"] is True
    assert db.list_actions() == []  # nothing executed before approval
    list(agent.stream_run(tid, resume={"approved": True}))
    v = agent.get_state(tid)["values"]
    assert v["outcome"]["status"] == "resolved" and v["outcome"]["escalation"] == "none"
    assert len(db.list_actions(v["incident_id"])) >= 1


def test_reject_escalates_without_actions():
    tid, v = run_to_end("high_temp", approve=False)
    assert v["outcome"]["status"] == "escalated"
    assert db.list_actions(v["incident_id"]) == []


def test_unresolved_escalates():
    _, v = run_to_end("unresolved", True)
    assert v["outcome"]["status"] == "escalated" and v["verification"]["recovered"] is False


def test_refrigeration_failure_recovers_but_notifies_tier2():
    _, v = run_to_end("refrigeration_failure", True)
    tools_used = {a["tool"] for a in v["proposal"]["actions"]}
    assert "request_refrigeration_inspection" in tools_used
    assert v["outcome"]["status"] == "resolved" and v["outcome"]["escalation"] == "tier2_notified"


def test_sensor_failure_flow():
    _, v = run_to_end("sensor_failure", True)
    assert v["detection"]["event_type"] == "sensor_failure"
    assert v["outcome"]["status"] == "resolved"


def test_persistence_survives_new_connection():
    _, v = run_to_end("high_temp", True)
    inc = db.get_incident(v["incident_id"])
    assert inc["status"] == "resolved"
    assert len(db.list_events(v["incident_id"])) >= 7


def test_graph_resumes_from_checkpoint_after_graph_reload():
    sid = SCEN["high_temp"]["shipment_id"]
    tid = agent.new_thread_id(sid)
    list(agent.stream_run(tid, sid))
    agent._graph = None  # simulate process restart: rebuild graph from the SQLite checkpoint
    assert agent.get_state(tid)["waiting_approval"] is True
    list(agent.stream_run(tid, resume={"approved": True}))
    assert agent.get_state(tid)["values"]["outcome"]["status"] == "resolved"


# ---------------- LLM path with a scripted fake client (tool calling + guardrails)
def _tc(name, args, i):
    return SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def test_llm_tool_calling_and_guardrails(monkeypatch):
    calls = {"n": 0}
    meta = {"provider": "groq", "model": "fake", "latency_s": 0.1, "tokens": 10, "fallback_used": False}

    def fake_chat(messages, tools=None, json_mode=False):
        if json_mode:  # assessment: LLM tries an unauthorized tool and omits the inspection
            payload = {"assessment": "Compressor fault drove the excursion.", "contributing_factors": ["E-17"],
                       "actions": [{"tool": "delete_shipment", "args": {}, "rationale": "x", "sop_id": "x"},
                                   {"tool": "notify_driver", "args": {"message": "Switch to backup unit"}, "rationale": "r", "sop_id": "SOP-EQUIP-01"}]}
            return SimpleNamespace(content=json.dumps(payload)), meta
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(content="", tool_calls=[_tc("get_shipment_details", {"shipment_id": "SHP-1004"}, 1),
                                                           _tc("get_refrigeration_status", {"shipment_id": "SHP-1004"}, 2),
                                                           _tc("drop_database", {}, 3)]), meta
        return SimpleNamespace(content="done", tool_calls=None), meta

    monkeypatch.setattr(agent, "chat", fake_chat)
    tid, v = run_to_end("refrigeration_failure", True)
    assert v["llm_mode"] == "llm"
    inv = [t for t in v["trace"] if t["node"] == "investigate"][0]["tool_calls"]
    assert any(c["by"] == "llm" and c["tool"] == "get_shipment_details" for c in inv)
    proposed = [a["tool"] for a in v["proposal"]["actions"]]
    assert "delete_shipment" not in proposed  # allowlist
    assert "request_refrigeration_inspection" in proposed  # safety rule added back
    assert v["proposal"]["guardrail_notes"]


def test_llm_fallback_groq_to_openai(monkeypatch):
    seen = []

    class FakeClient:
        def __init__(self, api_key, base_url, timeout, max_retries):
            self.name = "groq" if "groq" in base_url else "openai"
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kw):
            seen.append(self.name)
            if self.name == "groq":
                raise RuntimeError("groq down")
            msg = SimpleNamespace(content="ok", tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=SimpleNamespace(total_tokens=5))

    monkeypatch.setattr(llm, "OpenAI", FakeClient)
    monkeypatch.setattr(llm, "PROVIDERS", [{"name": "groq", "api_key": "k", "base_url": "https://api.groq.com", "model": "m"},
                                          {"name": "openai", "api_key": "k", "base_url": "https://api.openai.com", "model": "m"}])
    monkeypatch.setattr(llm, "LLM_RETRIES", 2)
    msg, meta = llm.chat([{"role": "user", "content": "hi"}])
    assert meta["provider"] == "openai" and meta["fallback_used"] is True
    assert seen == ["groq", "groq", "openai"]  # bounded retries then fallback
