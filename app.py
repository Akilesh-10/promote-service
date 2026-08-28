from fastapi import FastAPI, HTTPException, Body
from fastapi.responses import JSONResponse
from typing import Any
import hashlib
import json
import math
from datetime import datetime, timezone

app = FastAPI()

# Stateful alias/run storage for deterministic replay.
# Keyed by the policy/request identity; promoted champion state is retained.
STATE = {}


def bad():
    return JSONResponse(status_code=400, content={"error": "INVALID_INPUT"})


def is_safe_int(x):
    return isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 9007199254740991


def parse_ts(x):
    if not isinstance(x, str):
        return None
    import re
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?(?:Z|[+-]\d{2}:\d{2})", x):
        return None
    try:
        if x.endswith("Z"):
            return datetime.fromisoformat(x[:-1] + "+00:00")
        return datetime.fromisoformat(x)
    except Exception:
        return None


def finite_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def in01(x):
    return finite_num(x) and 0 <= float(x) <= 1


def nonneg_num(x):
    return finite_num(x) and float(x) >= 0


def canonical_version(x):
    if not isinstance(x, str):
        return False
    import re
    if not re.fullmatch(r"[1-9]\d*", x):
        return False
    try:
        n = int(x)
        return 1 <= n <= 9007199254740991
    except Exception:
        return False


def utf8_sorted(xs):
    return sorted(xs, key=lambda s: s.encode("utf-8"))


def unique_sorted_codes(codes):
    return sorted(set(codes), key=lambda s: s.encode("utf-8"))


def request_key(req):
    # Exact compact JSON identity for replay/conflict detection.
    return json.dumps(req, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def normalize_response(r):
    return r


@app.post("/promote")
async def promote(req: Any = Body(...)):
    if not isinstance(req, dict):
        return bad()

    required_top = ["asOf", "championVersion", "policy", "versions"]
    if any(k not in req for k in required_top):
        return bad()

    asof = parse_ts(req.get("asOf"))
    champ = req.get("championVersion")
    policy = req.get("policy")
    versions = req.get("versions")

    if asof is None or not isinstance(champ, str) or not isinstance(policy, dict) or not isinstance(versions, list):
        return bad()
    if not canonical_version(champ):
        # The contract calls malformed version IDs INVALID_VERSION.
        # This is still a valid JSON request, so return a normal gate response.
        pass

    # Validate policy shape and values.
    policy_codes = []
    pdigests = ["datasetDigest", "schemaDigest"]
    if any(not isinstance(policy.get(k), str) or not policy.get(k) for k in pdigests):
        policy_codes.append("INVALID_POLICY")
    if not is_safe_int(policy.get("maxAgeSeconds")):
        policy_codes.append("INVALID_POLICY")
    if not in01(policy.get("accuracyFloor")):
        policy_codes.append("INVALID_POLICY")
    if not in01(policy.get("minImprovement")):
        policy_codes.append("INVALID_POLICY")
    if not nonneg_num(policy.get("maxLatencyMs")):
        policy_codes.append("INVALID_POLICY")
    if not is_safe_int(policy.get("maxSizeBytes")):
        policy_codes.append("INVALID_POLICY")

    rs = policy.get("requiredSlices", {})
    if not isinstance(rs, dict):
        policy_codes.append("INVALID_POLICY")
    else:
        for k, v in rs.items():
            if not isinstance(k, str) or not k or not in01(v):
                policy_codes.append("INVALID_POLICY")

    # Missing policy is a contract-level invalid input.
    if not policy:
        return bad()
    if policy_codes:
        # A malformed policy makes the whole request invalid.
        return bad()

    # Replay identity is based on complete request. A previous promotion persists.
    rk = request_key(req)
    prior = STATE.get(champ)
    # Do not short-circuit purely by champion because a different request is legitimate.
    # Alias state is retained below.

    failed = {}
    valid_versions = []
    seen = set()
    duplicate_or_invalid = False

    for v in versions:
        codes = []
        if not isinstance(v, dict):
            # No usable version identifier; attach INVALID_VERSION under a deterministic key.
            key = str(v)
            codes.append("INVALID_VERSION")
            failed[key] = unique_sorted_codes(codes)
            continue

        vid = v.get("version")
        if not canonical_version(vid):
            codes.append("INVALID_VERSION")
        else:
            if vid in seen:
                codes.append("DUPLICATE_VERSION")
            else:
                seen.add(vid)

        if codes:
            failed[vid if isinstance(vid, str) else str(vid)] = unique_sorted_codes(codes)
            continue

        valid_versions.append(v)

    # Duplicate/noncanonical occurrences are rejected before lookup maps.
    by_version = {v["version"]: v for v in valid_versions}

    eligible = []
    eval_cache = {}

    for v in valid_versions:
        vid = v["version"]
        codes = []
        ev = v.get("evaluation")
        if not isinstance(ev, dict):
            codes.append("MISSING_EVALUATION")
            failed[vid] = unique_sorted_codes(codes)
            continue

        # Timestamp validation first, then temporal gates.
        created = parse_ts(ev.get("createdAt"))
        if created is None:
            codes.append("INVALID_TIMESTAMP")
        else:
            if created > asof:
                codes.append("FUTURE_EVALUATION")
            else:
                age = (asof - created).total_seconds()
                if age > policy["maxAgeSeconds"]:
                    codes.append("STALE_EVALUATION")

        # Required finite metrics.
        if not finite_num(ev.get("accuracy")) or not finite_num(ev.get("latencyMs")) or not finite_num(ev.get("sizeBytes")):
            codes.append("NON_FINITE")
        else:
            if not in01(ev["accuracy"]):
                codes.append("METRIC_RANGE")
            if float(ev["latencyMs"]) < 0 or float(ev["sizeBytes"]) < 0:
                codes.append("METRIC_RANGE")

        # Evidence bindings.
        if ev.get("artifactDigest") != v.get("artifactDigest"):
            codes.append("ARTIFACT_MISMATCH")
        if ev.get("datasetDigest") != policy["datasetDigest"]:
            codes.append("DATASET_MISMATCH")
        if ev.get("schemaDigest") != policy["schemaDigest"]:
            codes.append("SCHEMA_MISMATCH")

        # Aggregate gates.
        if finite_num(ev.get("accuracy")) and float(ev["accuracy"]) < float(policy["accuracyFloor"]):
            codes.append("ACCURACY_FLOOR")
        if finite_num(ev.get("latencyMs")) and float(ev["latencyMs"]) > float(policy["maxLatencyMs"]):
            codes.append("LATENCY_LIMIT")
        if finite_num(ev.get("sizeBytes")) and float(ev["sizeBytes"]) > float(policy["maxSizeBytes"]):
            codes.append("SIZE_LIMIT")

        slices = ev.get("slices")
        if not isinstance(slices, dict):
            slices = {}

        for name in utf8_sorted(rs.keys()):
            floor = rs[name]
            if name not in slices:
                codes.append(f"MISSING_SLICE:{name}")
            else:
                val = slices[name]
                if not in01(val):
                    codes.append(f"SLICE_RANGE:{name}")
                elif float(val) < float(floor):
                    codes.append(f"SLICE_FLOOR:{name}")

        codes = unique_sorted_codes(codes)
        if codes:
            failed[vid] = codes
        else:
            eligible.append(v)
            eval_cache[vid] = ev

    eligible.sort(key=lambda v: (
        -float(v["evaluation"]["accuracy"]),
        float(v["evaluation"]["latencyMs"]),
        float(v["evaluation"]["sizeBytes"]),
        int(v["version"])
    ))
    eligible_ids = [v["version"] for v in eligible]

    # Champion evidence must be valid. If it was duplicate/noncanonical/missing/not eligible, block.
    champion_valid = champ in eligible_ids
    if not canonical_version(champ):
        champion_valid = False
    if champ not in by_version:
        champion_valid = False
    if champ in failed:
        champion_valid = False

    if not champion_valid:
        response = {
            "action": "block",
            "championVersion": champ,
            "selectedVersion": None,
            "eligibleVersions": eligible_ids,
            "failedGates": {k: failed[k] for k in sorted(failed, key=lambda s: s.encode("utf-8"))},
            "aliasMutation": None,
            "evidence": None
        }
        return response

    champion = by_version[champ]
    # Best eligible challenger according to ranking, excluding champion.
    challengers = [v for v in eligible if v["version"] != champ]

    selected = None
    action = "retain"
    mutation = None
    if challengers:
        challenger = challengers[0]
        improvement = round(
            float(challenger["evaluation"]["accuracy"]) - float(champion["evaluation"]["accuracy"]), 12
        )
        if improvement >= float(policy["minImprovement"]):
            selected = challenger
            action = "promote"
            mutation = {"alias": "champion", "version": challenger["version"]}
            STATE["champion"] = challenger["version"]
        else:
            selected = champion
    else:
        selected = champion

    # If an alias has already been promoted for an identical request, replay unchanged.
    # If state exists from a prior equivalent request, retain that alias mutation.
    # The contract's replay requirement is best handled by request cache.
    cache = STATE.setdefault("requests", {})
    if rk in cache:
        return cache[rk]

    response = {
        "action": action,
        "championVersion": champ,
        "selectedVersion": selected["version"] if selected else None,
        "eligibleVersions": eligible_ids,
        "failedGates": {k: failed[k] for k in sorted(failed, key=lambda s: s.encode("utf-8"))},
        "aliasMutation": mutation,
        "evidence": selected["evaluation"] if selected else None
    }
    cache[rk] = response
    return response


@app.get("/health")
async def health():
    return {"status": "ok"}
