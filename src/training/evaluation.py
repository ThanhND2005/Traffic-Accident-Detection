"""One-to-one event matching with bounded detection windows."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def match_events(predictions, truth, tolerance=2.0, max_delay=5.0):
    """Return pairs (prediction index, truth index), FP, FN. No unlimited late matches."""
    if not predictions or not truth:
        return [], len(predictions), len(truth)
    cost = np.full((len(predictions), len(truth)), 1e6, dtype=float)
    for i, pred in enumerate(predictions):
        timestamp = float(pred["timestamp_sec"])
        for j, event in enumerate(truth):
            start, end = float(event["start_sec"]), float(event["end_sec"])
            if start <= timestamp <= min(end + tolerance, start + max_delay):
                cost[i, j] = timestamp - start
    rows, columns = linear_sum_assignment(cost)
    pairs = [(int(i), int(j)) for i, j in zip(rows, columns) if cost[i, j] < 1e6]
    return pairs, len(predictions) - len(pairs), len(truth) - len(pairs)


def event_metrics(records, tolerance=2.0, max_delay=5.0):
    tp = fp = fn = normal_fp = 0
    duration = normal_duration = 0.0
    latency = []
    by_vehicle = {}
    for record in records:
        truth = record["events"]
        # WARNING -> CRITICAL creates two alert-log rows for one physical
        # incident. Count its first alert once for detection metrics.
        predictions, seen_incidents = [], set()
        for prediction in record["predictions"]:
            incident_id = prediction.get("incident_id")
            if incident_id is not None:
                if incident_id in seen_incidents:
                    continue
                seen_incidents.add(incident_id)
            predictions.append(prediction)
        pairs, this_fp, this_fn = match_events(predictions, truth, tolerance, max_delay)
        tp += len(pairs); fp += this_fp; fn += this_fn
        duration += record["duration_sec"]
        if not truth:
            normal_duration += record["duration_sec"]
            normal_fp += this_fp
        matched = {j for _, j in pairs}
        for i, j in pairs:
            latency.append(predictions[i]["timestamp_sec"] - truth[j]["start_sec"])
        for j, event in enumerate(truth):
            types = event.get("vehicle_types", ["unknown"])
            for vehicle in types:
                bucket = by_vehicle.setdefault(vehicle, {"tp": 0, "fn": 0})
                bucket["tp" if j in matched else "fn"] += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    for bucket in by_vehicle.values():
        bucket["recall"] = bucket["tp"] / (bucket["tp"] + bucket["fn"])
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_alerts_per_hour_all": fp * 3600 / duration if duration else None,
        "false_alerts_per_hour_normal": normal_fp * 3600 / normal_duration if normal_duration else None,
        "normal_hours": normal_duration / 3600, "total_hours": duration / 3600,
        "latency_median_sec": float(np.median(latency)) if latency else None,
        "latency_p95_sec": float(np.percentile(latency, 95)) if latency else None,
        "recall_by_vehicle": by_vehicle}


def calibrate_alerts(records, base_config, max_far=2.0):
    """Replay real validation observations through the actual alert processor."""
    from itertools import product
    from ..postprocessing.post_processor import PostProcessor
    if not records or any(r.get("split") != "val" for r in records):
        raise ValueError("Alert calibration accepts held-out validation recordings only")
    if not any(r["events"] for r in records) or not any(not r["events"] for r in records):
        raise ValueError("Calibration needs both annotated incidents and normal recordings")
    results = []
    has_visual = any(c.get("scope") == "scene" for r in records for o in r["observations"] for c in o["candidates"])
    weights = [None, 0.2, 0.4] if has_visual else [None]
    for threshold, count, dwell, cooldown, motion_weight in product([0.4,0.5,0.6,0.7,0.8], [2,3], [0.3,0.5], [3.0,5.0], weights):
        config = dict(base_config)
        config.update(warning_thresh=threshold, high_confidence_thresh=max(0.85, threshold),
            min_consecutive_alerts=count, min_duration_seconds=dwell, cooldown_seconds=cooldown)
        replayed = []
        for record in records:
            processor = PostProcessor(fps=record["fps"], **config)
            for observation in record["observations"]:
                candidates = []
                for original in observation["candidates"]:
                    candidate = dict(original)
                    if candidate.get("scope") == "scene":
                        if "visual_score" not in candidate or "motion_score" not in candidate:
                            raise ValueError("Scene observations need real visual_score and motion_score")
                        candidate["score"] = candidate["visual_score"] if motion_weight is None else (
                            motion_weight * candidate["motion_score"] + (1 - motion_weight) * candidate["visual_score"])
                    candidates.append(candidate)
                processor.process_frame_candidates(observation["frame_id"], candidates)
            replayed.append({**record, "predictions": processor.get_summary()})
        metrics = event_metrics(replayed)
        results.append({"postprocessing": config, "metrics": metrics,
                        "fusion": {"enabled": motion_weight is not None, "method": "weighted", "weights": None,
                                   "motion_weight": motion_weight or 0.0, "visual_weight": 1.0 - (motion_weight or 0.0)}})
    feasible = [r for r in results if r["metrics"]["false_alerts_per_hour_normal"] is not None
                and r["metrics"]["false_alerts_per_hour_normal"] <= max_far]
    pool = feasible or results
    best = max(pool, key=lambda r: (r["metrics"]["recall"], r["metrics"]["f1"])) if feasible else max(pool, key=lambda r:r["metrics"]["f1"])
    return {"constraint_met": bool(feasible), "max_far": max_far, "best": best, "trials": results}
