"""SYNTHETIC demo shipments and telemetry. Not real data.

The Kaggle logistics CSV has no shipment IDs, so it is NOT used to build shipments.
It is only used as regional logistics context (see tools.get_shipment_details).
Each scenario defines: visible history, plus two possible futures that are revealed
during recovery verification: 'actioned' (corrective action taken) and 'untreated'.
"""
import random

READING_INTERVAL_MIN = 10


def _noisy(rng, base, n, sd=0.25):
    return [round(base + rng.gauss(0, sd), 2) for _ in range(n)]


def build_scenarios() -> dict:
    r = random.Random(42)  # deterministic synthetic data
    S = {}

    S["normal"] = dict(
        label="Normal shipment", shipment_id="SHP-1001", cargo_type="vaccines",
        origin="Los Angeles, CA", destination="Las Vegas, NV", lat=34.05, lon=-118.24, carrier="FrostLine Logistics",
        equipment=dict(unit_status="ok", compressor="running", setpoint_c=5.0, door_open=0, sensor_status="ok", alarm_code=None, last_service_days=21),
        history=_noisy(r, 5.0, 24, 0.3), actioned=[], untreated=[],
        description="All readings inside the 2-8 C vaccine range. The agent should find nothing to do.")

    S["high_temp"] = dict(
        label="High-temperature excursion", shipment_id="SHP-1002", cargo_type="fresh_produce",
        origin="Phoenix, AZ", destination="Albuquerque, NM", lat=33.45, lon=-112.07, carrier="CoolHaul Freight",
        equipment=dict(unit_status="ok", compressor="running", setpoint_c=2.0, door_open=1, sensor_status="ok", alarm_code="DOOR-AJAR", last_service_days=40),
        history=_noisy(r, 2.4, 18, 0.2) + [4.6, 5.4, 6.2, 6.8, 7.1, 7.3],
        actioned=[6.6, 5.2, 4.1, 3.4, 3.0, 2.8, 2.7], untreated=[7.5, 7.8, 8.1, 8.2, 8.4, 8.6, 8.7],
        description="Door-ajar alarm during Arizona transit; produce warms past 4 C. Recovers once the driver acts.")

    S["low_temp"] = dict(
        label="Low-temperature excursion", shipment_id="SHP-1003", cargo_type="chilled_dairy",
        origin="Denver, CO", destination="Salt Lake City, UT", lat=39.74, lon=-104.99, carrier="AlpineCold Transport",
        equipment=dict(unit_status="ok", compressor="running", setpoint_c=-1.0, door_open=0, sensor_status="ok", alarm_code="SETPOINT-DRIFT", last_service_days=15),
        history=_noisy(r, 3.0, 18, 0.2) + [0.8, 0.2, -0.4, -0.9, -1.2, -1.3],
        actioned=[0.1, 1.4, 2.2, 2.8, 3.0, 3.1, 3.0], untreated=[-1.4, -1.5, -1.5, -1.6, -1.6, -1.7, -1.7],
        description="Unit setpoint drifted to -1 C; dairy risks freezing. Recovers after the setpoint is reset.")

    S["refrigeration_failure"] = dict(
        label="Refrigeration failure", shipment_id="SHP-1004", cargo_type="vaccines",
        origin="Dallas, TX", destination="Oklahoma City, OK", lat=32.78, lon=-96.80, carrier="FrostLine Logistics",
        equipment=dict(unit_status="fault", compressor="fault", setpoint_c=5.0, door_open=0, sensor_status="ok", alarm_code="E-17 COMPRESSOR", last_service_days=190),
        history=_noisy(r, 5.0, 14, 0.25) + [6.8, 8.4, 9.6, 10.9, 12.3, 13.8, 15.0, 16.1],
        actioned=[14.0, 10.5, 7.4, 5.9, 5.2, 4.9, 4.8], untreated=[16.8, 17.5, 18.1, 18.6, 19.0, 19.3, 19.5],
        description="Compressor fault E-17; vaccines climb to 16 C. Critical. Backup unit engages after inspection.")

    S["sensor_failure"] = dict(
        label="Sensor failure", shipment_id="SHP-1005", cargo_type="frozen_food",
        origin="Chicago, IL", destination="Detroit, MI", lat=41.88, lon=-87.63, carrier="NorthStar Reefer",
        equipment=dict(unit_status="ok", compressor="running", setpoint_c=-21.0, door_open=0, sensor_status="stuck", alarm_code="SENSOR-NOUPDATE", last_service_days=60),
        history=_noisy(r, -21.0, 18, 0.25) + [-21.3] * 6,
        actioned=[-20.8, -21.1, -20.7, -21.0, -20.9, -21.2, -21.0], untreated=[-21.3] * 7,
        description="Probe reports an identical value for an hour (stuck). The agent must not trust the data.")

    S["unresolved"] = dict(
        label="Unresolved incident", shipment_id="SHP-1006", cargo_type="fresh_produce",
        origin="Kansas City, MO", destination="St. Louis, MO", lat=39.10, lon=-94.58, carrier="CoolHaul Freight",
        equipment=dict(unit_status="degraded", compressor="running", setpoint_c=2.0, door_open=0, sensor_status="ok", alarm_code="LOW-COOLING-CAPACITY", last_service_days=120),
        history=_noisy(r, 2.5, 16, 0.2) + [4.4, 5.6, 6.8, 7.7, 8.4, 9.0, 9.3, 9.5],
        actioned=[9.5, 9.2, 8.9, 8.7, 8.8, 8.6, 8.7], untreated=[9.8, 10.0, 10.3, 10.5, 10.6, 10.8, 11.0],
        description="Degraded cooling capacity. Corrective actions do not restore range, so the incident escalates.")
    return S
