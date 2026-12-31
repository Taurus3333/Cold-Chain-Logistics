"""Single stateful LangGraph workflow:

detect -> open_incident -> investigate(LLM tool calling) -> retrieve_sop -> assess(LLM + safety rules)
       -> human_approval (interrupt) -> execute -> verify_recovery -> resolve

Deterministic code owns: detection, severity, recovery, escalation, tool allowlist, idempotency.
The LLM owns: which read tools to call, the written assessment, contributing factors, action wording.
If no LLM is reachable the workflow degrades to deterministic templates and says so.
"""
import json
import operator
import sqlite3
import uuid
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src import db, tools
from src.config import CHECKPOINT_PATH, PROMPT_PATH, get_logger
from src.detection import check_recovery, detect
from src.llm import LLMUnavailable, chat

log = get_logger("agent")
MAX_TOOL_ROUNDS = 4


class State(TypedDict, total=False):
    thread_id: str
    shipment_id: str
    detection: dict
    incident_id: str
    evidence: dict
    sop: dict
    assessment: dict
    proposal: dict
    decision: dict
    executions: list
    verification: dict
    outcome: dict
    llm_mode: str
    trace: Annotated[list, operator.add]


# ------------------------------------------------------------------ helpers
def _t(state, node, summary, **data):
    entry = {"node": node, "summary": summary, "ts": db.now_iso(), **data}
    db.log_event(state.get("thread_id"), state.get("incident_id"), node, "node", {"summary": summary, **data})
    return [entry]


def _compact(name: str, result: dict) -> dict:
    """Shrink tool output before showing it to the LLM."""
    r = dict(result)
    if name == "get_temperature_history" and "readings" in r:
        r["readings"] = [x["temp_c"] for x in r["readings"][-12:]]
    return r


def _system_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


# ------------------------------------------------------------------ nodes
def n_detect(state: State):
    sid = state["shipment_id"]
    ship = db.get_shipment(sid)
    det = detect(sid, ship["cargo_type"], db.get_readings(sid))
    return {"detection": det, "trace": _t(state, "detect", f"{det['status']}: {det.get('event_type')} {det.get('severity') or ''}".strip(),
                                          rule_based=True, detection=det)}


def route_after_detect(state: State):
    return "open_incident" if state["detection"]["status"] == "excursion" else END


def n_open_incident(state: State):
    d = state["detection"]
    res = tools.create_incident(state["shipment_id"], d["event_type"], d["severity"], d["start_seq"], d.get("detail", ""))
    return {"incident_id": res["incident_id"],
            "trace": _t(state, "open_incident", f"incident {res['incident_id']} {'created' if res['created'] else 'already exists (idempotent)'}",
                        tool="create_incident", result=res)}


def n_investigate(state: State):
    sid, det = state["shipment_id"], state["detection"]
    evidence: dict[str, Any] = {}
    calls = []
    mode = "llm"
    messages = [
        {"role": "system", "content": _system_prompt()},
        {"role": "user", "content": "Investigate this temperature excursion using the read tools. Call the tools you need "
         "(shipment details, temperature history, refrigeration status; weather only if ambient conditions could matter), "
         "then reply with a one-sentence 'done'.\nEVENT: " + json.dumps(
             {k: det.get(k) for k in ("shipment_id", "cargo_type", "event_type", "severity", "current_temp_c", "peak_c", "duration_min", "detail")})},
    ]
    try:
        for _ in range(MAX_TOOL_ROUNDS):
            msg, meta = chat(messages, tools=tools.READ_TOOL_SCHEMAS)
            if not msg.tool_calls:
                break
            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [{"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in msg.tool_calls]})
            for c in msg.tool_calls:
                name = c.function.name
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                fn = tools.READ_TOOLS.get(name)
                if fn is None:  # tool authorization: unknown tool is refused
                    result = {"ok": False, "error": f"tool {name} not permitted"}
                else:
                    try:
                        result = fn(**args)
                    except TypeError as e:
                        result = {"ok": False, "error": f"bad arguments: {e}"}
                    evidence[name] = result
                calls.append({"tool": name, "args": args, "ok": result.get("ok"), "by": "llm"})
                messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(_compact(name, result), default=str)[:4000]})
    except LLMUnavailable as e:
        mode = "deterministic_fallback"
        log.warning("LLM unavailable in investigate", extra={"ctx": {"error": str(e)}})

    # Deterministic completion: mandatory evidence + weather for high-temperature fallback.
    ship = db.get_shipment(sid)
    required = {"get_shipment_details": {"shipment_id": sid}, "get_temperature_history": {"shipment_id": sid},
                "get_refrigeration_status": {"shipment_id": sid}}
    if mode != "llm" and det["event_type"] == "high_temp":
        required["get_weather"] = {"latitude": ship["lat"], "longitude": ship["lon"]}
    for name, args in required.items():
        if name not in evidence:
            evidence[name] = tools.READ_TOOLS[name](**args)
            calls.append({"tool": name, "args": args, "ok": evidence[name].get("ok"), "by": "rules"})
    return {"evidence": evidence, "llm_mode": mode,
            "trace": _t(state, "investigate", f"{len(calls)} tool calls ({mode})", tool_calls=calls)}


def n_retrieve_sop(state: State):
    det, ev = state["detection"], state["evidence"]
    eq = ev.get("get_refrigeration_status", {})
    q = " ".join(filter(None, [det["event_type"], det.get("detail"), eq.get("alarm_code"), "door" if eq.get("door_open") else "",
                               "compressor fault" if eq.get("equipment_fault") else "", "sensor stuck" if eq.get("sensor_fault") else ""]))
    res = tools.retrieve_cold_chain_sop(det["event_type"], det["cargo_type"], q.lower(), bool(eq.get("equipment_fault")))
    return {"sop": res, "trace": _t(state, "retrieve_sop", f"{res['count']} SOP sections: " + ", ".join(s['id'] for s in res['sections']),
                                    query=q, sections=[{"id": s["id"], "score": s["score"], "source": s["source"]} for s in res["sections"]])}


def _default_actions(det, eq):
    acts = [{"tool": "notify_driver", "args": {"message": {
        "high_temp": "Temperature above range. Check door seal, close the door and reset the cooling unit. Report readings.",
        "low_temp": "Temperature below range. Verify and reset the unit setpoint to the cargo profile. Report readings.",
        "sensor_failure": "Temperature sensor appears stuck. Take a handheld probe reading and report it."}[det["event_type"]]},
        "rationale": "Driver is the only person who can physically correct the cause.", "sop_id": "SOP-TEMP-01" if det["event_type"] == "high_temp" else ("SOP-TEMP-02" if det["event_type"] == "low_temp" else "SOP-SENSOR-01")}]
    if eq.get("equipment_fault") or det["event_type"] == "sensor_failure":
        acts.append({"tool": "request_refrigeration_inspection", "args": {"reason": eq.get("alarm_code") or "sensor/equipment fault", "priority": "urgent" if det["severity"] == "critical" else "high"},
                     "rationale": "Equipment or sensor fault needs a technician.", "sop_id": "SOP-EQUIP-01" if det["event_type"] != "sensor_failure" else "SOP-SENSOR-01"})
    return acts


def _validate_actions(raw, det, eq) -> tuple[list, list]:
    """Allowlist + argument sanitising + deterministic safety rules. Returns (actions, notes)."""
    notes, out, seen = [], [], set()
    for a in raw if isinstance(raw, list) else []:
        tool = a.get("tool") if isinstance(a, dict) else None
        if tool not in tools.ACTION_ALLOWLIST:
            notes.append(f"dropped unauthorized tool: {tool}")
            continue
        if tool in seen:
            continue
        args = a.get("args") or {}
        if tool == "notify_driver":
            args = {"message": str(args.get("message", ""))[:300]}
            if not args["message"]:
                continue
        else:
            args = {"reason": str(args.get("reason", ""))[:200] or "equipment check",
                    "priority": args.get("priority") if args.get("priority") in ("normal", "high", "urgent") else "high"}
        seen.add(tool)
        out.append({"tool": tool, "args": args, "rationale": str(a.get("rationale", ""))[:300], "sop_id": str(a.get("sop_id", ""))[:20]})
    for d in _default_actions(det, eq):  # safety rules: required actions cannot be dropped by the LLM
        if d["tool"] not in seen:
            d["rationale"] += " (added by safety rule)"
            out.append(d)
            notes.append(f"safety rule added {d['tool']}")
    return out, notes


def n_assess(state: State):
    det, ev, sop = state["detection"], state["evidence"], state["sop"]
    eq = ev.get("get_refrigeration_status", {})
    weather = ev.get("get_weather") or {}
    assessment = None
    mode = state.get("llm_mode", "llm")
    if mode == "llm":
        sop_block = "\n".join(f"[{s['id']}] {s['title']} (source: {s['source']}): {s['text']}" for s in sop["sections"])
        ctx = {"event": {k: det.get(k) for k in ("event_type", "severity", "peak_c", "deviation_c", "duration_min", "current_temp_c", "detail")},
               "permitted_range_c": [det["profile"]["min_c"], det["profile"]["max_c"]], "equipment": eq,
               "weather": weather, "history_tail": [r["temp_c"] for r in ev.get("get_temperature_history", {}).get("readings", [])[-12:]],
               "logistics_context": ev.get("get_shipment_details", {}).get("logistics_context")}
        prompt = ("Assess the incident and recommend actions. Reply with JSON only:\n"
                  '{"assessment": str, "contributing_factors": [str], "actions": [{"tool": "notify_driver"|"request_refrigeration_inspection", '
                  '"args": {...}, "rationale": str, "sop_id": str}]}\n'
                  "notify_driver args: {message}. request_refrigeration_inspection args: {reason, priority: normal|high|urgent}.\n"
                  "EVIDENCE:\n" + json.dumps(ctx, default=str) + "\n<sop_data>\n" + sop_block + "\n</sop_data>")
        try:
            msg, meta = chat([{"role": "system", "content": _system_prompt()}, {"role": "user", "content": prompt}], json_mode=True)
            assessment = json.loads(msg.content)
            assessment["llm_meta"] = meta
        except (LLMUnavailable, json.JSONDecodeError, TypeError) as e:
            mode = "deterministic_fallback"
            log.warning("assess fell back", extra={"ctx": {"error": str(e)}})
    if assessment is None:
        factors = []
        if eq.get("door_open"):
            factors.append("door reported open")
        if eq.get("equipment_fault"):
            factors.append(f"refrigeration unit {eq.get('unit_status')} ({eq.get('alarm_code')})")
        if eq.get("sensor_fault"):
            factors.append("sensor not updating")
        if weather.get("ok") and weather.get("ambient_temp_c", 0) >= 30:
            factors.append(f"hot ambient {weather['ambient_temp_c']} C")
        assessment = {"assessment": f"{det['severity'].title()} {det['event_type'].replace('_', ' ')} on {det['cargo_type']}: {det['detail']}. (Template assessment, LLM unavailable.)",
                      "contributing_factors": factors or ["cause not determined from available evidence"], "actions": []}
    actions, notes = _validate_actions(assessment.get("actions"), det, eq)
    must_escalate = det["severity"] == "critical" or bool(eq.get("equipment_fault"))
    factors = assessment.get("contributing_factors") or []
    assessment = {"assessment": str(assessment.get("assessment", ""))[:1200],
                  "contributing_factors": [str(f)[:200] for f in factors][:6], "llm_meta": assessment.get("llm_meta"), "mode": mode}
    proposal = {"actions": actions, "requires_approval": True, "escalate_even_if_recovered": must_escalate,
                "approval_reason": "Operational actions affect a driver and field service and need human approval.",
                "guardrail_notes": notes}
    return {"assessment": assessment, "proposal": proposal, "llm_mode": mode,
            "trace": _t(state, "assess", f"{len(actions)} actions proposed ({mode})", notes=notes, tools_proposed=[a["tool"] for a in actions])}


def n_approval(state: State):
    """Human-in-the-loop. Pure function before interrupt() so replay on resume is safe."""
    decision = interrupt({"incident_id": state["incident_id"], "proposal": state["proposal"],
                          "assessment": state["assessment"], "sop": state["sop"]["sections"],
                          "evidence_keys": list(state["evidence"].keys())})
    decision = decision if isinstance(decision, dict) else {"approved": bool(decision)}
    db.update_incident(state["incident_id"], status="approved" if decision.get("approved") else "rejected")
    return {"decision": decision, "trace": _t(state, "human_approval", "approved" if decision.get("approved") else "rejected",
                                              approver=decision.get("approver", "operator"), note=decision.get("note", ""))}


def route_after_approval(state: State):
    return "execute" if state["decision"].get("approved") else "verify_recovery"


def n_execute(state: State):
    iid, sid = state["incident_id"], state["shipment_id"]
    results = []
    for a in state["proposal"]["actions"]:
        if a["tool"] not in tools.ACTION_ALLOWLIST:
            continue  # defence in depth; allowlist re-checked at execution time
        fn = getattr(tools, a["tool"])
        try:
            res = fn(incident_id=iid, shipment_id=sid, **a["args"])
        except Exception as e:
            res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        results.append({"tool": a["tool"], "args": a["args"], "result": res})
    db.update_incident(iid, status="actions_executed")
    return {"executions": results, "trace": _t(state, "execute", f"{len(results)} actions executed", results=results)}


def n_verify(state: State):
    sid, det = state["shipment_id"], state["detection"]
    approved = state["decision"].get("approved") and all(e["result"].get("ok") for e in state.get("executions", []))
    new = db.release_future(sid, "actioned" if approved else "untreated")  # simulated passage of time
    readings = db.get_readings(sid)
    rec = check_recovery(det["cargo_type"], readings)
    ver = {**rec, "new_readings": new, "branch": "actioned" if approved else "untreated"}
    return {"verification": ver, "trace": _t(state, "verify_recovery", "recovered" if rec["recovered"] else "NOT recovered",
                                             tail=rec["tail"], sensor_fault=rec["sensor_fault"])}


def n_resolve(state: State):
    iid, ver, prop = state["incident_id"], state["verification"], state["proposal"]
    rejected = not state["decision"].get("approved")
    if rejected:
        status, esc, why = "escalated", "tier2_logistics_manager", "corrective action rejected by operator"
    elif not ver["recovered"]:
        status, esc, why = "escalated", "tier2_logistics_manager", "not recovered after corrective actions"
    elif prop["escalate_even_if_recovered"]:
        status, esc, why = "resolved", "tier2_notified", "recovered; SOP-ESC-01 requires review for critical/equipment-fault incidents"
    else:
        status, esc, why = "resolved", "none", "recovered: 3 consecutive in-range readings"
    db.update_incident(iid, status=status, escalation_level=esc)
    return {"outcome": {"status": status, "escalation": esc, "reason": why},
            "trace": _t(state, "resolve", f"{status} ({why})", escalation=esc)}


# ------------------------------------------------------------------ graph
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        g = StateGraph(State)
        for name, fn in [("detect", n_detect), ("open_incident", n_open_incident), ("investigate", n_investigate),
                         ("retrieve_sop", n_retrieve_sop), ("assess", n_assess), ("human_approval", n_approval),
                         ("execute", n_execute), ("verify_recovery", n_verify), ("resolve", n_resolve)]:
            g.add_node(name, fn)
        g.add_edge(START, "detect")
        g.add_conditional_edges("detect", route_after_detect, {"open_incident": "open_incident", END: END})
        for a, b in [("open_incident", "investigate"), ("investigate", "retrieve_sop"), ("retrieve_sop", "assess"),
                     ("assess", "human_approval"), ("execute", "verify_recovery"), ("verify_recovery", "resolve")]:
            g.add_edge(a, b)
        g.add_conditional_edges("human_approval", route_after_approval, {"execute": "execute", "verify_recovery": "verify_recovery"})
        g.add_edge("resolve", END)
        conn = sqlite3.connect(CHECKPOINT_PATH, check_same_thread=False)
        _graph = g.compile(checkpointer=SqliteSaver(conn))
    return _graph


def _cfg(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def new_thread_id(shipment_id: str) -> str:
    return f"{shipment_id}-{uuid.uuid4().hex[:8]}"


def stream_run(thread_id: str, shipment_id: str | None = None, resume: dict | None = None):
    """Yields (node, update) tuples. A node named '__interrupt__' means the graph is waiting for approval."""
    g = get_graph()
    inp = Command(resume=resume) if resume is not None else {"shipment_id": shipment_id, "thread_id": thread_id}
    for chunk in g.stream(inp, _cfg(thread_id), stream_mode="updates"):
        for node, upd in chunk.items():
            yield node, upd


def get_state(thread_id: str) -> dict:
    snap = get_graph().get_state(_cfg(thread_id))
    return {"values": snap.values, "next": list(snap.next), "waiting_approval": "human_approval" in snap.next}
