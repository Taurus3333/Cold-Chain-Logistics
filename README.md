# Cold-Chain AI Control Tower

## Problem

Refrigerated trucks carry vaccines, produce, dairy and frozen food that spoil if the temperature leaves a safe range. When it does, someone must find the cause, follow the right procedure, contact the driver, send a technician and confirm the cargo recovered. Done by hand, this is slow and inconsistent.

## Solution

An AI agent investigates each temperature excursion:

1. Fixed rules detect the excursion and rate its severity.
2. The agent gathers evidence with tools: shipment details, temperature history, refrigeration unit status and live weather.
3. It finds the matching procedure (SOP) and recommends actions.
4. A human approves or rejects the actions.
5. Approved actions run, then the system checks that the temperature recovered.
6. If it did not recover, the incident is escalated to a manager.

Rules make the safety decisions. The AI investigates and explains. A human approves every action.

All shipments and telemetry are synthetic demo data.

## Run

```bash
pip install -r requirements.txt
copy .env.example .env        # macOS/Linux: cp
streamlit run src/ui.py
```

Add `GROQ_API_KEY` (primary model) and `OPENAI_API_KEY` (fallback) to `.env`. Without keys the app still runs in rule-based mode and says so.

## Using the app

1. On **Dashboard**, pick a scenario and click **Run agent**.
2. On **Agent Investigation**, review the evidence, procedure and recommended actions, then click **Approve** or **Reject**.
3. On **Incident Resolution**, see the new readings, the recovery check and the outcome.

## Scenarios

| Scenario | What to expect |
|---|---|
| Normal shipment | No excursion found. The agent stops. |
| High-temperature excursion | Door left open. Driver is notified and the temperature recovers. |
| Low-temperature excursion | Unit setpoint drifted and cargo risks freezing. Resolved after the setpoint is reset. |
| Refrigeration failure | Compressor fault, critical severity. Technician requested, recovers, manager is still notified. |
| Sensor failure | Sensor reports the same value repeatedly, so the temperature is unknown. Driver takes a manual reading and a sensor check is requested. |
| Unresolved incident | Cooling stays degraded after the actions. The incident escalates to a manager. |

Try **Reject** on any scenario to see the incident escalate without running any action.

