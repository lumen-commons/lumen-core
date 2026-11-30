"""Calculate incremental wall energy from externally measured cumulative Wh."""
import argparse
import json
import math
from pathlib import Path


def finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Expected a finite numeric measurement")
    return value


def analyze(record):
    if record.get("measurement_kind") != "external_wall_meter":
        raise ValueError("Only measured wall energy is accepted")
    required = ("meter_id", "hardware", "workload_id", "boundary", "measurement_date_utc")
    if any(not isinstance(record.get(k), str) or not record[k].strip() for k in required):
        raise ValueError("Missing measurement provenance")
    requests = finite_number(record["verified_requests"])
    if requests <= 0 or int(requests) != requests:
        raise ValueError("Verified request count must be a positive integer")
    def interval(name):
        item = record[name]
        seconds = finite_number(item["seconds"])
        start = finite_number(item["start_wh"])
        end = finite_number(item["end_wh"])
        if seconds <= 0 or start < 0 or end < start:
            raise ValueError("Invalid meter interval")
        return seconds, end-start
    idle_time, idle_wh = interval("idle")
    active_time, active_wh = interval("active")
    incremental = active_wh-idle_wh*active_time/idle_time
    factor = record.get("carbon_factor_gco2e_per_kwh")
    if factor is not None:
        factor = finite_number(factor)
        if factor < 0 or not str(record.get("carbon_factor_source", "")).strip():
            raise ValueError("Carbon factor requires a nonnegative value and source")
    return {"workload_id": record["workload_id"], "hardware": record["hardware"],
            "boundary": record["boundary"], "meter_id": record["meter_id"],
            "measurement_date_utc": record["measurement_date_utc"],
            "verified_requests": requests, "active_wh": active_wh,
            "idle_wh": idle_wh, "idle_mean_w": idle_wh*3600/idle_time,
            "incremental_wh": incremental,
            "incremental_wh_per_1000_verified_requests": incremental*1000/requests,
            "estimated_incremental_gco2e": None if factor is None else incremental/1000*factor,
            "carbon_factor_gco2e_per_kwh": factor,
            "carbon_factor_source": record.get("carbon_factor_source"),
            "negative_incremental_warning": incremental < 0,
            "uncertainty_quantified": False,
            "environmental_superiority_established": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(json.loads(args.measurement.read_text())), indent=2))
