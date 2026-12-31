"""Cold-Chain Control Tower (Streamlit). Run: streamlit run src/ui.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from src import agent, db
from src.config import PROVIDERS
from src.detection import CARGO_PROFILES, check_recovery, detect
from src.llm import configured_providers
from src.scenarios import build_scenarios

st.set_page_config(page_title="Cold-Chain Control Tower", page_icon="🧊", layout="wide")
db.ensure_seeded()
SCEN = build_scenarios()
KEY_BY_SID = {v["shipment_id"]: k for k, v in SCEN.items()}

ss = st.session_state
ss.setdefault("run", None)  # {thread_id, shipment_id, trace:[...], done:bool}


# ---------------------------------------------------------------- helpers
def fleet_status() -> pd.DataFrame:
    rows = []
    inc = {i["shipment_id"]: i for i in db.list_incidents()}
    for s in db.list_shipments():
        rd = db.get_readings(s["shipment_id"])
        det = detect(s["shipment_id"], s["cargo_type"], rd)
        i = inc.get(s["shipment_id"])
        status = "Normal" if det["status"] == "normal" else ("Resolved" if i and i["status"] == "resolved" else
                 "Escalated" if i and i["status"] == "escalated" else "Active excursion")
        if det["status"] == "normal" and i:
            status = "Resolved" if i["status"] == "resolved" else status
        rows.append({"shipment": s["shipment_id"], "scenario": SCEN[s["scenario"]]["label"], "cargo": s["cargo_type"],
                     "temp_c": rd[-1]["temp_c"], "status": status, "severity": det.get("severity") or (i or {}).get("severity"),
                     "incident": (i or {}).get("incident_id")})
    return pd.DataFrame(rows)


def advance(gen):
    """Consume the graph stream, appending to the trace. Return True if paused for approval."""
    for node, upd in gen:
        if node == "__interrupt__":
            return True
        ss.run["trace"].extend(upd.get("trace", []))
    return False


def chart(sid, cargo):
    rd = pd.DataFrame(db.get_readings(sid))
    p = CARGO_PROFILES[cargo]
    df = pd.DataFrame({"reading": rd["seq"], "temperature": rd["temp_c"], "min allowed": p["min_c"], "max allowed": p["max_c"]}).set_index("reading")
    st.line_chart(df, height=260)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🧊 Cold-Chain Control Tower")
    page = st.radio("View", ["Dashboard", "Shipment Monitoring", "Agent Investigation", "Incident Resolution", "Audit & Logs"])
    st.divider()
    prov = configured_providers()
    st.caption("LLM providers (primary → fallback)")
    for p in PROVIDERS:
        st.write(("🟢 " if p["name"] in prov else "⚪ ") + f"{p['name']} · {p['model']}")
    if not prov:
        st.warning("No API key set. Agent runs in deterministic fallback mode. See .env.example.")
    st.caption("All shipments and telemetry are SYNTHETIC demo data.")
    if st.button("Reset all demo data", use_container_width=True):
        db.seed_all()
        ss.run = None
        st.rerun()

df = fleet_status()

# ---------------------------------------------------------------- dashboard
if page == "Dashboard":
    st.header("Dashboard")
    c = st.columns(5)
    c[0].metric("Total shipments", len(df))
    c[1].metric("Normal", int((df.status == "Normal").sum()))
    c[2].metric("Active excursions", int((df.status == "Active excursion").sum()))
    c[3].metric("Critical incidents", int((df.severity == "critical").sum()))
    c[4].metric("Resolved incidents", int((df.status == "Resolved").sum()))
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Demo scenarios")
    st.caption("Pick a scenario and run the real LangGraph agent on it.")
    key = st.selectbox("Scenario", list(SCEN), format_func=lambda k: SCEN[k]["label"])
    st.info(SCEN[key]["description"])
    a, b = st.columns(2)
    if a.button("▶ Run agent on this scenario", type="primary"):
        sid = SCEN[key]["shipment_id"]
        db.reset_scenario(key)  # fresh start so scenarios are repeatable
        tid = agent.new_thread_id(sid)
        ss.run = {"thread_id": tid, "shipment_id": sid, "trace": [], "done": False}
        with st.status("Agent running…", expanded=True) as status:
            paused = advance(agent.stream_run(tid, sid))
            for t in ss.run["trace"]:
                st.write(f"**{t['node']}** — {t['summary']}")
            status.update(label="Waiting for human approval" if paused else "Finished", state="complete")
        ss.run["done"] = not paused
        st.success("Open **Agent Investigation** to review evidence" + (" and approve actions." if paused else "."))
    if b.button("Reset this scenario"):
        db.reset_scenario(key)
        ss.run = None
        st.rerun()

# ---------------------------------------------------------------- monitoring
elif page == "Shipment Monitoring":
    st.header("Shipment Monitoring")
    sid = st.selectbox("Shipment", df.shipment, format_func=lambda s: f"{s} · {SCEN[KEY_BY_SID[s]]['label']}")
    s, eq = db.get_shipment(sid), db.get_equipment(sid)
    rd = db.get_readings(sid)
    p = CARGO_PROFILES[s["cargo_type"]]
    det = detect(sid, s["cargo_type"], rd)
    c = st.columns(4)
    c[0].metric("Cargo", s["cargo_type"])
    c[1].metric("Current temp", f"{rd[-1]['temp_c']} °C")
    c[2].metric("Permitted range", f"{p['min_c']} to {p['max_c']} °C")
    c[3].metric("Rule-based status", det["status"] if det["status"] == "normal" else f"{det['event_type']} / {det['severity']}")
    chart(sid, s["cargo_type"])
    l, r = st.columns(2)
    with l:
        st.subheader("Equipment status")
        st.json({k: v for k, v in eq.items() if k != "shipment_id"})
    with r:
        st.subheader("GPS context")
        st.write(f"{s['origin']} → {s['destination']} · carrier {s['carrier']}")
        st.map(pd.DataFrame({"lat": [s["lat"]], "lon": [s["lon"]]}), zoom=5)
    st.caption("Synthetic record. Detection above is deterministic (no LLM).")

# ---------------------------------------------------------------- investigation / approval
elif page == "Agent Investigation":
    st.header("Agent Investigation")
    run = ss.run
    if not run:
        st.info("Run a scenario from the Dashboard first.")
        st.stop()
    state = agent.get_state(run["thread_id"])
    v = state["values"]
    st.caption(f"Thread `{run['thread_id']}` · shipment {run['shipment_id']} · LLM mode: **{v.get('llm_mode', 'n/a')}**")

    if not v.get("detection") or v["detection"]["status"] == "normal":
        st.success("No excursion detected by deterministic rules. The agent stopped without action.")
    st.subheader("Progress")
    for t in run["trace"]:
        st.write(f"✅ **{t['node']}** — {t['summary']}")
    if state["waiting_approval"]:
        st.write("⏸️ **human_approval** — waiting for operator")

    if v.get("evidence"):
        with st.expander("Evidence collected", expanded=True):
            ev = v["evidence"]
            w = ev.get("get_weather")
            st.write("**Weather context:** " + (f"{w['ambient_temp_c']} °C ambient, wind {w['wind_kmh']} km/h, precip {w['precipitation_mm']} mm (Open-Meteo)" if w and w.get("ok")
                     else ("unavailable (" + w.get("error", "")[:80] + "), continued without it" if w else "not requested by agent")))
            if ev.get("get_shipment_details", {}).get("logistics_context", {}).get("available"):
                st.write("**Logistics context (Kaggle dataset, contextual only):**")
                st.json(ev["get_shipment_details"]["logistics_context"])
            st.write("**Refrigeration status:**")
            st.json({k: v2 for k, v2 in ev.get("get_refrigeration_status", {}).items() if k != "shipment_id"})
    if v.get("sop"):
        with st.expander("Retrieved SOP and source", expanded=True):
            for sec in v["sop"]["sections"]:
                st.markdown(f"**{sec['id']} · {sec['title']}** · _{sec['source']}_ (score {sec['score']})\n\n{sec['text']}")
    if v.get("assessment"):
        a = v["assessment"]
        st.subheader("Assessment")
        st.write(a["assessment"])
        st.write("**Possible contributing factors:** " + "; ".join(a["contributing_factors"]))
        if a.get("llm_meta"):
            m = a["llm_meta"]
            st.caption(f"LLM: {m['provider']}/{m['model']} · {m['latency_s']}s · {m['tokens']} tokens · "
                       f"fallback used: {m['fallback_used']} · retries: {m.get('retries', 0)}")

    if v.get("proposal"):
        st.subheader("Recommended actions")
        pr = v["proposal"]
        for act in pr["actions"]:
            st.markdown(f"- **{act['tool']}** `{act['args']}`  \n  _{act['rationale']}_ · SOP: `{act['sop_id']}`")
        if pr["guardrail_notes"]:
            st.caption("Guardrail notes: " + "; ".join(pr["guardrail_notes"]))
        st.write(f"**Approval required:** {pr['requires_approval']}. {pr['approval_reason']}")
        if state["waiting_approval"]:
            note = st.text_input("Operator note (optional)")
            c1, c2 = st.columns(2)
            if c1.button("✅ Approve & execute", type="primary"):
                with st.spinner("Resuming workflow…"):
                    advance(agent.stream_run(run["thread_id"], resume={"approved": True, "approver": "operator", "note": note}))
                run["done"] = True
                st.rerun()
            if c2.button("❌ Reject"):
                with st.spinner("Resuming workflow…"):
                    advance(agent.stream_run(run["thread_id"], resume={"approved": False, "approver": "operator", "note": note}))
                run["done"] = True
                st.rerun()
        elif v.get("decision"):
            st.info(f"Decision recorded: {'approved' if v['decision']['approved'] else 'rejected'}")
    if v.get("executions"):
        st.subheader("Tool execution results")
        for e in v["executions"]:
            st.json({"tool": e["tool"], "result": e["result"]})

# ---------------------------------------------------------------- resolution
elif page == "Incident Resolution":
    st.header("Incident Resolution")
    run = ss.run
    if not run:
        st.info("Run a scenario from the Dashboard first.")
        st.stop()
    v = agent.get_state(run["thread_id"])["values"]
    if not v.get("outcome"):
        st.info("The incident is not resolved yet. Approve or reject the proposed actions first." if v.get("proposal") else "No incident for this run.")
        st.stop()
    o, ver = v["outcome"], v["verification"]
    badge = {"resolved": "🟢 RESOLVED", "escalated": "🔴 ESCALATED"}[o["status"]]
    st.subheader(f"{badge} · {v['incident_id']}")
    c = st.columns(3)
    c[0].metric("Incident status", o["status"])
    c[1].metric("Escalation", o["escalation"])
    c[2].metric("Recovery verified", "yes" if ver["recovered"] else "no")
    st.write("**Reason:** " + o["reason"])
    st.write(f"**Recovery check** (needs {ver['required_consecutive']} consecutive in-range readings): last readings {ver['tail']}; "
             f"simulated path: {'after corrective action' if ver['branch'] == 'actioned' else 'no action taken'}")
    chart(run["shipment_id"], v["detection"]["cargo_type"])
    st.write("**Subsequent readings:**", [r["temp_c"] for r in ver["new_readings"]])
    st.subheader("Action history")
    acts = db.list_actions(v["incident_id"])
    st.dataframe(pd.DataFrame(acts)[["ts", "tool", "args", "status"]] if acts else pd.DataFrame({"info": ["No actions executed (rejected or none proposed)"]}),
                 use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- audit
else:
    st.header("Audit & Logs")
    st.subheader("Incidents")
    inc = db.list_incidents()
    st.dataframe(pd.DataFrame(inc) if inc else pd.DataFrame({"info": ["none yet"]}), use_container_width=True, hide_index=True)
    st.subheader("Agent trajectory events (latest 100)")
    ev = db.list_events(limit=100)
    st.dataframe(pd.DataFrame(ev) if ev else pd.DataFrame({"info": ["none yet"]}), use_container_width=True, hide_index=True)
