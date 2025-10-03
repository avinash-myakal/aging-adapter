# file: mm_final_aging_model.py
from __future__ import annotations

import os
import io
import json
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Tuple, Sequence

import boto3
import numpy as np

# ---------------------------- Constants (unchanged logic) ---------------------------- #
YEARS = np.arange(2025, 2085, dtype=int)  # 2025..2084 inclusive
BLOCKS: List[Tuple[int, int]] = [(2025, 2044), (2045, 2054), (2055, 2064), (2065, 2084)]

# K(0) at installation / replacement-year setpoint
K0_FAN = 0.7
K0_BOILER = 0.9
K0_CHILLER = 3.5

# Maintenance multipliers (per-year)
M_FAN = {"N": 0.005, "Y": 0.002}
M_BOILER = {"N": 0.015, "Y": 0.005}
M_CHILLER = {"N": 0.010, "Y": 0.0025}

# Linear→exponential pivot ages by family
PIVOT_BY_FAMILY = {"E": 9, "F": 12, "T": 15}

# On-disk decimal formatting (match prior IDF edits)
DP = {"cop": 2, "boiler": 2, "xps": 5, "fan": 6}

# IDF target lines — kept from the original script (validation relies on these markers)
CHILLER_LINE = 14154
BOILER_LINE  = 14103
XPS_LINES    = (1403, 1415, 1463)
FAN_LINES = (
    11001, 11023,   # AHU extract & supply (example)
    11050, 11076, 11102, 11128, 11154, 11180, 11206, 11232, 11258, 11284, 11310, 11336, 11362
)

# ------------------------------- Scenarios (unchanged) ------------------------------- #
@dataclass(frozen=True)
class ScenarioDef:
    idx: int
    xps_repl: Tuple[int, ...]
    hvac_repl: Tuple[int, ...]
    maint_key: str

MAINT_PATTERNS: Dict[str, Tuple[str, str, str, str]] = {
    "S1":  ("N", "N", "N", "N"),
    "S2":  ("N", "N", "Y", "Y"),
    "S3":  ("N", "N", "N", "Y"),
    "S4":  ("N", "Y", "Y", "N"),
    "S5":  ("N", "Y", "Y", "Y"),
    "S6":  ("Y", "Y", "Y", "Y"),
    "S7":  ("Y", "Y", "N", "N"),
    "S8":  ("Y", "N", "N", "N"),
    "S9":  ("Y", "N", "N", "Y"),
    "S10": ("Y", "Y", "Y", "N"),
}

SCENARIOS: List[ScenarioDef] = [
    ScenarioDef(1,  (),          (),              "S1"),
    ScenarioDef(2,  (),          (2055,),         "S1"),
    ScenarioDef(3,  (),          (2055,),         "S2"),
    ScenarioDef(4,  (),          (2045, 2065),    "S1"),
    ScenarioDef(5,  (),          (2045, 2065),    "S3"),
    ScenarioDef(6,  (),          (2045, 2065),    "S4"),
    ScenarioDef(7,  (),          (2045, 2065),    "S5"),
    ScenarioDef(8,  (),          (),              "S6"),
    ScenarioDef(9,  (),          (2055,),         "S7"),
    ScenarioDef(10, (),          (2055,),         "S6"),
    ScenarioDef(11, (),          (2045, 2065),    "S8"),
    ScenarioDef(12, (),          (2045, 2065),    "S9"),
    ScenarioDef(13, (),          (2045, 2065),    "S10"),
    ScenarioDef(14, (),          (2045, 2065),    "S6"),
    ScenarioDef(15, (2055,),     (),              "S1"),
    ScenarioDef(16, (2055,),     (2055,),         "S1"),
    ScenarioDef(17, (2055,),     (2055,),         "S2"),
    ScenarioDef(18, (2055,),     (2045, 2065),    "S1"),
    ScenarioDef(19, (2055,),     (2045, 2065),    "S3"),
    ScenarioDef(20, (2055,),     (2045, 2065),    "S4"),
    ScenarioDef(21, (2055,),     (2045, 2065),    "S5"),
    ScenarioDef(22, (2055,),     (),              "S6"),
    ScenarioDef(23, (2055,),     (2055,),         "S7"),
    ScenarioDef(24, (2055,),     (2055,),         "S6"),
    ScenarioDef(25, (2055,),     (2045, 2065),    "S8"),
    ScenarioDef(26, (2055,),     (2045, 2065),    "S9"),
    ScenarioDef(27, (2055,),     (2045, 2065),    "S10"),
    ScenarioDef(28, (2055,),     (2045, 2065),    "S6"),
]

# ----------------------------- Utilities (unchanged) ----------------------------- #
def expand_flags(key: str) -> np.ndarray:
    flags = np.empty_like(YEARS, dtype="<U1")
    for (start, end), f in zip(BLOCKS, MAINT_PATTERNS[key]):
        flags[(YEARS >= start) & (YEARS <= end)] = f
    return flags

def hvac_series(flags: np.ndarray, repl_years: Sequence[int], k0: float,
                m_map: Dict[str, float], pivot_age: int) -> np.ndarray:
    vals = np.empty_like(YEARS, dtype=float)
    last_reset = YEARS[0]
    age = 0
    rset = set(int(y) for y in repl_years)
    for i, yr in enumerate(YEARS):
        if yr in rset:
            vals[i] = k0  # in-year reset
            last_reset = yr
            age = 0
        elif age == 0:
            vals[i] = k0
        else:
            M = m_map[flags[i]]
            if age <= pivot_age:
                vals[i] = vals[i - 1] - k0 * M
            else:
                vals[i] = vals[i - 1] * (1 - M)
        age = yr - last_reset + 1
    return np.clip(vals, 0.0, None)

def xps_series(repl_years: Sequence[int]) -> np.ndarray:
    lam = np.empty_like(YEARS, dtype=float)
    last_reset = YEARS[0]
    rset = set(int(y) for y in repl_years)
    for i, yr in enumerate(YEARS):
        if yr in rset:
            lam[i] = 0.035  # in-year reset
            last_reset = yr
        else:
            age = yr - last_reset
            lam[i] = 0.060 - 0.025 * np.exp(-age / 9.92)
        lam[i] = round(lam[i], DP["xps"])
    return lam

# -------- Byte-preserving single-number replacement (same method) --------- #
import re
_NUM_RE = re.compile(r'([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)')

def _replace_first_num(line: str, value: str) -> str:
    m = _NUM_RE.search(line)
    if not m:
        raise ValueError("Target line has no number to replace.")
    return line[:m.start(1)] + value + line[m.end(1):]

def patch_idf(
    base_text: str,
    *,
    chiller_value: str,
    boiler_value: str,
    xps_value: str,
    fan_value: str,
    validate: bool = True,
) -> str:
    """Return patched IDF text (why: avoid writing to disk before upload)."""
    lines = base_text.splitlines(keepends=True)
    n = len(lines)

    # Keep the original sanity checks to catch drift in markers.
    if validate:
        if not (1 <= CHILLER_LINE <= n and "Reference COP" in lines[CHILLER_LINE - 1]):
            raise AssertionError("Chiller 'Reference COP' marker not found at expected line.")
        if not (1 <= BOILER_LINE <= n and "Nominal Thermal Efficiency" in lines[BOILER_LINE - 1]):
            raise AssertionError("Boiler 'Nominal Thermal Efficiency' marker not found.")
        for ln in XPS_LINES:
            if not (1 <= ln <= n and "Conductivity" in lines[ln - 1]):
                raise AssertionError(f"XPS conductivity marker missing at line {ln}.")
        for ln in FAN_LINES:
            if not (1 <= ln <= n and "Fan Total Efficiency" in lines[ln - 1]):
                raise AssertionError(f"Fan efficiency marker missing at line {ln}.")

    lines[CHILLER_LINE - 1] = _replace_first_num(lines[CHILLER_LINE - 1], chiller_value)
    lines[BOILER_LINE - 1]  = _replace_first_num(lines[BOILER_LINE - 1],  boiler_value)
    for ln in XPS_LINES:
        lines[ln - 1] = _replace_first_num(lines[ln - 1], xps_value)
    for ln in FAN_LINES:
        lines[ln - 1] = _replace_first_num(lines[ln - 1], fan_value)

    return "".join(lines)

# ----------------------------- S3 / MinIO helpers ----------------------------- #
def _s3_client(endpoint: str, access_key: str, secret_key: str):
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
    )

def _s3_read_text(s3, bucket: str, key: str) -> str:
    obj = s3.get_object(Bucket=bucket, Key=key)
    return obj["Body"].read().decode("utf-8")

def _s3_upload_text(s3, bucket: str, key: str, text: str) -> None:
    # Why: upload without touching local FS
    s3.put_object(Bucket=bucket, Key=key, Body=text.encode("utf-8"), ContentType="text/plain")

# ------------------------------- Core generator ------------------------------- #
def run_family(
    family: str,
    rcp_label: str,
    *,
    s3,
    bucket: str,
    base_idf_key: str,
    out_prefix: str,
) -> List[str]:
    """Generate 60 IDFs × 28 scenarios; upload to `out_prefix/` flat. (No Excel.)"""
    pivot = PIVOT_BY_FAMILY[family]

    # Download base IDF once
    base_text = _s3_read_text(s3, bucket, base_idf_key)

    uploaded_keys: List[str] = []
    for s in SCENARIOS:
        flags = expand_flags(s.maint_key)
        fan    = hvac_series(flags, s.hvac_repl, K0_FAN,     M_FAN,     pivot)
        boiler = hvac_series(flags, s.hvac_repl, K0_BOILER,  M_BOILER,  pivot)
        chiller= hvac_series(flags, s.hvac_repl, K0_CHILLER, M_CHILLER, pivot)
        xps    = xps_series(s.xps_repl)

        for i, year in enumerate(YEARS):
            # Preserve exact filename convention
            fn = f"RCP{rcp_label}_{family}{s.idx}_{year}.idf"
            key = f"{out_prefix.rstrip('/')}/{fn}"

            chiller_str = f"{chiller[i]:.{DP['cop']}f}"
            boiler_str  = f"{boiler[i]:.{DP['boiler']}f}"
            xps_str     = f"{xps[i]:.{DP['xps']}f}"
            fan_str     = f"{fan[i]:.{DP['fan']}f}"

            patched = patch_idf(
                base_text,
                chiller_value=chiller_str,
                boiler_value=boiler_str,
                xps_value=xps_str,
                fan_value=fan_str,
                validate=True,
            )
            _s3_upload_text(s3, bucket, key, patched)
            uploaded_keys.append(key)

    return uploaded_keys

# ------------------------------- Public API -------------------------------- #
def run_aging_model(
    *,
    scenario: str,
    s3_endpoint: str,
    s3_access_key: str,
    s3_secret_key: str,
    s3_bucket: str,
    base_idf_key: str,
    out_prefix: str = "output_idf_files",
) -> Dict[str, object]:
    """
    Entry point for the MMI adapter to call. Nothing executes on import.
    Returns a small manifest with counts and prefixes.
    """
    scen_to_family = {"8.5": "E", "4.5": "F", "2.6": "T"}  # keep original mapping
    if scenario not in scen_to_family:
        raise ValueError("Invalid scenario. Use exactly '8.5', '4.5', or '2.6'.")
    family = scen_to_family[scenario]

    s3 = _s3_client(s3_endpoint, s3_access_key, s3_secret_key)
    uploaded = run_family(
        family,
        scenario,
        s3=s3,
        bucket=s3_bucket,
        base_idf_key=base_idf_key,
        out_prefix=out_prefix,
    )
    return {
        "scenario": scenario,
        "family": family,
        "bucket": s3_bucket,
        "output_prefix": out_prefix.rstrip("/"),
        "num_files": len(uploaded),
        "example_keys": uploaded[:3],  # small sample
    }

def run_aging_model_from_env() -> Dict[str, object]:
    """Convenience for CLI/Docker: read env and call run_aging_model()."""
    env = os.environ
    required = {
        "SCENARIO": env.get("SCENARIO"),
        "S3_ENDPOINT": env.get("S3_ENDPOINT"),
        "S3_ACCESS_KEY": env.get("S3_ACCESS_KEY"),
        "S3_SECRET_KEY": env.get("S3_SECRET_KEY"),
        "S3_BUCKET": env.get("S3_BUCKET"),
        "S3_ORIGINAL_IDF_KEY": env.get("S3_ORIGINAL_IDF_KEY"),
    }
    missing = [k for k, v in required.items() if not v]
    if missing:
        raise SystemExit(f"Missing required env vars: {', '.join(missing)}")

    return run_aging_model(
        scenario=required["SCENARIO"],  # type: ignore[arg-type]
        s3_endpoint=required["S3_ENDPOINT"],  # type: ignore[arg-type]
        s3_access_key=required["S3_ACCESS_KEY"],  # type: ignore[arg-type]
        s3_secret_key=required["S3_SECRET_KEY"],  # type: ignore[arg-type]
        s3_bucket=required["S3_BUCKET"],  # type: ignore[arg-type]
        base_idf_key=required["S3_ORIGINAL_IDF_KEY"],  # type: ignore[arg-type]
        out_prefix=os.environ.get("S3_OUTPUT_PREFIX", "output_idf_files"),
    )

def main() -> None:
    """CLI: prints a JSON manifest."""
    result = run_aging_model_from_env()
    print(json.dumps(result, indent=2))
    print("Done")

if __name__ == "__main__":
    main()
