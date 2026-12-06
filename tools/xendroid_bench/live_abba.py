"""Phase 0 & 1 + Phase 2 — Live In-Process & XSAV Checkpoint ABBA Orchestrator.

Features:
- Notification/DND hygiene before launch without disabling Wi-Fi ADB.
- Strict thermal gate (`gpu0_c <= 35.0 C`) before starting clean measurement.
- 1-frame live property polling (`debug.xendroid.live_bench=1`).
- Swap-synchronized `XDROID-BENCH-LIVE` block/arm markers + optional `XSAV v2`
  in-memory checkpoint restore (`debug.xendroid.xsav_cmd=restore_mem#<nonce>`).
- 1-2 s transient drop per block, `|entry_draws_B - entry_draws_A| <= 5%`
  divergence guard, `crop_ssim` scene-integrity gate, and paired bootstrap 95% CI.
"""

from __future__ import annotations

import contextlib
import json
import math
import pathlib
import re
import shlex
import statistics
import time
import uuid
from typing import Any

from .adb_utils import (
    DEFAULT_ACTION,
    DEFAULT_ACTIVITY,
    DEFAULT_PACKAGE,
    AdbDevice,
)
from .stats import summarize_abba_metric, summarize_samples
from .visual_ci import compare_images

LIVE_MARK_RE = re.compile(
    r"XDROID-BENCH-LIVE:\s*phase=(\S+)\s+arm=(\S+)\s+block=(\d+)\s+"
    r"tick=(\d+)\s+frame=(\d+)\s+draws=(\d+)"
)
GPU_FRAME_RE = re.compile(
    r"GpuFrame:\s*(\d+)\s*frames,\s*interval avg=([\d.]+)ms\s*max=([\d.]+)ms"
    r"\s*\|\s*per frame:\s*exec=([\d.]+)ms\s*draws=(\d+)\s*draw=([\d.]+)ms"
    r"\s*swap=([\d.]+)ms\s*stall=([\d.]+)ms"
)
VK_FRAME_SYNC_RE = re.compile(
    r"VkFrameSync:\s*(\d+)\s*frames\s*\|.*?submissions=([\d.]+)\s*resolves=([\d.]+)"
    r".*?gpu exec avg=([\d.]+)ms\s*max=([\d.]+)ms\s*gap avg=([\d.]+)ms"
    r".*?draws=(\d+)\s*rp_begins=(\d+)\s*splits=([\d.]+)\s*replay=([\d.]+)ms"
)
XSAV_RE = re.compile(
    r"XDROID-XSAV:\s*(saved|restored|failed)\b([^\r\n]*)"
)


_XSAV_SEGMENT_RE = re.compile(r"[A-Za-z0-9._-]+")


def normalize_xsav_relpath(raw: str) -> str:
    """Validate and normalize a relative `.xsav` path under `<storage_root>/xsav/`."""
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError(f"Control characters rejected in XSAV path: {raw!r}")
    cleaned = raw.strip().replace("\\", "/")
    if cleaned.startswith("xsav/"):
        cleaned = cleaned[5:]
    if not cleaned or cleaned.startswith("/") or ":" in cleaned:
        raise ValueError(f"Unsafe or empty XSAV path: {raw!r}")
    parts = [p for p in cleaned.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Path traversal rejected in XSAV path: {raw!r}")
    for part in parts:
        if not _XSAV_SEGMENT_RE.fullmatch(part):
            raise ValueError(f"Unsafe character in XSAV path segment {part!r}: {raw!r}")
    return "/".join(parts)


def parse_arm_specs(arms_spec: str) -> list[tuple[str, dict[str, str]]]:
    """Parse `"base:prop1=0,prop2=0;opt:prop1=1,prop2=1"` into ordered `(name, props)`."""
    arms: list[tuple[str, dict[str, str]]] = []
    for raw_arm in arms_spec.split(";"):
        part = raw_arm.strip()
        if not part:
            continue
        if ":" in part:
            arm_name, kv_blob = part.split(":", 1)
        else:
            arm_name, kv_blob = part, ""
        arm_name = arm_name.strip()
        if not arm_name:
            raise ValueError(f"Empty arm name in spec: {raw_arm!r}")
        props: dict[str, str] = {}
        for item in kv_blob.split(","):
            tok = item.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise ValueError(f"Invalid prop override {tok!r} in arm {arm_name!r}")
            k, v = tok.split("=", 1)
            props[k.strip()] = v.strip()
        arms.append((arm_name, props))
    if len(arms) < 2:
        raise ValueError(f"Need at least 2 arms for ABBA, got {len(arms)}")
    return arms


def build_abba_schedule(
    arm_a: str,
    arm_b: str,
    rounds: int = 2,
) -> list[dict[str, Any]]:
    """Build A-B-B-A block sequence across `rounds` rounds (`4 * rounds` blocks)."""
    schedule: list[dict[str, Any]] = []
    blk = 0
    for rnd in range(max(1, rounds)):
        for pos, arm in enumerate((arm_a, arm_b, arm_b, arm_a)):
            schedule.append(
                {
                    "round": rnd,
                    "block": blk,
                    "arm": arm,
                    "pair_slot": 0 if pos in (0, 1) else 1,
                }
            )
            blk += 1
    return schedule


def _trim_transient_samples(
    gpu_samples: list[dict[str, float]],
    vk_samples: list[dict[str, float]],
    transient_drop_s: float,
) -> tuple[list[dict[str, float]], list[dict[str, float]], float]:
    """Drop samples falling inside the initial `transient_drop_s` window of a block."""
    if transient_drop_s <= 0.0:
        return list(gpu_samples), list(vk_samples), 0.0

    elapsed_s = 0.0
    drop_idx = 0
    for idx, sample in enumerate(gpu_samples):
        elapsed_s += (sample["frames"] * sample["interval_ms"]) / 1000.0
        drop_idx = idx + 1
        if elapsed_s >= transient_drop_s:
            break

    dropped_frames = sum(s["frames"] for s in gpu_samples[:drop_idx])
    vk_drop = 0
    while vk_drop < len(vk_samples) and dropped_frames > 0:
        dropped_frames -= vk_samples[vk_drop]["frames"]
        vk_drop += 1

    return gpu_samples[drop_idx:], vk_samples[vk_drop:], round(elapsed_s, 3)


def _pair_blocks_abba(
    blocks: list[dict[str, Any]],
    arm_a: str,
    arm_b: str,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Pair blocks into matched `(A, B)` pairs respecting ABBA `(A0,B0)` & `(A1,B1)`."""
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    by_id = {int(b["block"]): b for b in blocks}
    for start in sorted(i for i in by_id if i % 4 == 0):
        chunk = [by_id.get(start + pos) for pos in range(4)]
        if [b["arm"] if b else None for b in chunk] == [arm_a, arm_b, arm_b, arm_a]:
            pairs.extend(((chunk[0], chunk[1]), (chunk[3], chunk[2])))
    return pairs


def parse_live_abba_log(
    log_text: str,
    *,
    transient_drop_s: float = 1.5,
    max_entry_draws_diff_pct: float = 5.0,
    min_crop_ssim: float = 0.90,
    max_start_gpu0_c: float = 35.0,
    block_metadata: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Parse `XDROID-BENCH-LIVE`, `GpuFrame`, `VkFrameSync`, and `XDROID-XSAV` from `xe.log`."""
    meta_map = block_metadata or {}
    blocks_by_id: dict[int, dict[str, Any]] = {}
    active_block_id: int | None = None
    xsav_events: list[dict[str, Any]] = []

    for line in log_text.splitlines():
        if xm := XSAV_RE.search(line):
            ev: dict[str, Any] = {"event": xm.group(1), "raw": xm.group(0)}
            for kv in xm.group(2).split():
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    if k in ("bytes", "compressed_bytes", "frame"):
                        with contextlib.suppress(ValueError):
                            ev[k] = int(v)
                    elif k == "elapsed_ms":
                        with contextlib.suppress(ValueError):
                            ev[k] = float(v)
                    else:
                        ev[k] = v
            xsav_events.append(ev)

        if lm := LIVE_MARK_RE.search(line):
            phase = lm.group(1)
            arm = lm.group(2)
            blk = int(lm.group(3))
            tick = int(lm.group(4))
            frame = int(lm.group(5))
            draws = int(lm.group(6))
            rec = blocks_by_id.setdefault(
                blk,
                {
                    "block": blk,
                    "arm": arm,
                    "entry_tick": tick,
                    "entry_frame": frame,
                    "entry_draws": draws,
                    "end_tick": None,
                    "end_frame": None,
                    "end_draws": None,
                    "gpu_samples": [],
                    "vk_samples": [],
                },
            )
            if phase == "begin":
                rec["arm"] = arm
                rec["entry_tick"] = tick
                rec["entry_frame"] = frame
                rec["entry_draws"] = draws
                active_block_id = blk
            elif phase == "end":
                rec["end_tick"] = tick
                rec["end_frame"] = frame
                rec["end_draws"] = draws
                if active_block_id == blk:
                    active_block_id = None
            continue

        if active_block_id is None:
            continue

        if gm := GPU_FRAME_RE.search(line):
            blocks_by_id[active_block_id]["gpu_samples"].append(
                {
                    "frames": float(gm.group(1)),
                    "interval_ms": float(gm.group(2)),
                    "interval_max_ms": float(gm.group(3)),
                    "cp_exec_ms": float(gm.group(4)),
                    "draws": float(gm.group(5)),
                    "cp_draw_ms": float(gm.group(6)),
                    "cp_swap_ms": float(gm.group(7)),
                    "cp_stall_ms": float(gm.group(8)),
                }
            )
        if vm := VK_FRAME_SYNC_RE.search(line):
            subs = float(vm.group(2))
            blocks_by_id[active_block_id]["vk_samples"].append(
                {
                    "frames": float(vm.group(1)),
                    "submissions": subs,
                    "resolves": float(vm.group(3)),
                    "gpu_exec_ms": float(vm.group(4)) * subs,
                    "gpu_gap_ms": float(vm.group(6)) * subs,
                    "draws": float(vm.group(7)),
                    "rp_begins": float(vm.group(8)),
                    "splits": float(vm.group(9)),
                    "replay_ms": float(vm.group(10)),
                }
            )

    block_summaries: list[dict[str, Any]] = []
    arm_order: list[str] = []
    for blk_id in sorted(blocks_by_id):
        rec = blocks_by_id[blk_id]
        if rec["arm"] not in arm_order:
            arm_order.append(rec["arm"])
        gpu_clean, vk_clean, dropped_s = _trim_transient_samples(
            rec["gpu_samples"], rec["vk_samples"], transient_drop_s
        )
        fps_samples = [
            1000.0 / s["interval_ms"] for s in gpu_clean if s["interval_ms"] > 0.0
        ]
        cp_exec_samples = [s["cp_exec_ms"] for s in gpu_clean]
        draws_samples = [s["draws"] for s in gpu_clean] or [s["draws"] for s in vk_clean]
        gpu_exec_samples = [s["gpu_exec_ms"] for s in vk_clean]
        gpu_gap_samples = [s["gpu_gap_ms"] for s in vk_clean]

        bmeta = meta_map.get(blk_id, {})
        gpu0_c = bmeta.get("gpu0_c")
        crop_ssim = bmeta.get("crop_ssim")
        end_crop_ssim = bmeta.get("end_crop_ssim")
        entry_draws = bmeta.get("entry_draws", rec["entry_draws"])
        block_reasons: list[str] = []
        if rec["end_frame"] is None:
            block_reasons.append("missing_end_marker")
        if not isinstance(gpu0_c, (int, float)) or not math.isfinite(gpu0_c):
            block_reasons.append("missing_gpu0_c")
        elif gpu0_c > max_start_gpu0_c:
            block_reasons.append(f"thermal_gpu0_c={gpu0_c:.1f}>{max_start_gpu0_c:.1f}")
        if not isinstance(crop_ssim, (int, float)) or not math.isfinite(crop_ssim):
            block_reasons.append("missing_crop_ssim")
        elif crop_ssim < min_crop_ssim:
            block_reasons.append(f"crop_ssim={crop_ssim:.4f}<{min_crop_ssim:.4f}")
        if end_crop_ssim is not None:
            if not isinstance(end_crop_ssim, (int, float)) or not math.isfinite(end_crop_ssim):
                block_reasons.append("invalid_end_crop_ssim")
            elif end_crop_ssim < min_crop_ssim:
                block_reasons.append(f"end_crop_ssim={end_crop_ssim:.4f}<{min_crop_ssim:.4f}")
        if not fps_samples:
            block_reasons.append("no_gpuframe_samples")

        block_summaries.append(
            {
                "block": blk_id,
                "arm": rec["arm"],
                "entry_tick": rec["entry_tick"],
                "entry_frame": rec["entry_frame"],
                "entry_draws": int(entry_draws),
                "end_frame": rec["end_frame"],
                "transient_dropped_s": dropped_s,
                "n_gpuframe_raw": len(rec["gpu_samples"]),
                "n_gpuframe_clean": len(gpu_clean),
                "n_vk_clean": len(vk_clean),
                "gpu0_c": gpu0_c,
                "crop_ssim": crop_ssim,
                "end_crop_ssim": end_crop_ssim,
                "guest_fps_med": round(summarize_samples(fps_samples)["median"], 3)
                if fps_samples
                else 0.0,
                "guest_fps_p10": round(
                    sorted(fps_samples)[max(0, int(0.10 * len(fps_samples)) - 1)], 3
                )
                if fps_samples
                else 0.0,
                "cp_exec_med_ms": round(summarize_samples(cp_exec_samples)["median"], 3)
                if cp_exec_samples
                else 0.0,
                "draws_med": round(summarize_samples(draws_samples)["median"], 1)
                if draws_samples
                else 0.0,
                "gpu_exec_med_ms": round(
                    summarize_samples(gpu_exec_samples)["median"], 3
                )
                if gpu_exec_samples
                else 0.0,
                "gpu_gap_med_ms": round(summarize_samples(gpu_gap_samples)["median"], 3)
                if gpu_gap_samples
                else 0.0,
                "block_rejected": bool(block_reasons),
                "rejection_reasons": block_reasons,
            }
        )

    pairs_report: list[dict[str, Any]] = []
    accepted_a: list[dict[str, Any]] = []
    accepted_b: list[dict[str, Any]] = []
    rejected_pairs = 0

    if len(arm_order) >= 2:
        arm_a, arm_b = arm_order[0], arm_order[1]
        for pair_idx, (blk_a, blk_b) in enumerate(
            _pair_blocks_abba(block_summaries, arm_a, arm_b)
        ):
            ed_a = float(blk_a["entry_draws"])
            ed_b = float(blk_b["entry_draws"])
            if ed_a > 0:
                entry_diff_pct = abs(ed_b - ed_a) / ed_a * 100.0
            else:
                entry_diff_pct = 0.0 if ed_b == 0 else 100.0

            reasons = list(blk_a["rejection_reasons"]) + list(blk_b["rejection_reasons"])
            if entry_diff_pct > max_entry_draws_diff_pct:
                reasons.append(
                    f"entry_draws_divergence={entry_diff_pct:.2f}%>{max_entry_draws_diff_pct:.2f}%"
                )
            accepted = len(reasons) == 0
            if accepted:
                accepted_a.append(blk_a)
                accepted_b.append(blk_b)
            else:
                rejected_pairs += 1
            pairs_report.append(
                {
                    "pair_index": pair_idx,
                    "block_a": blk_a["block"],
                    "block_b": blk_b["block"],
                    "entry_draws_a": int(ed_a),
                    "entry_draws_b": int(ed_b),
                    "entry_draws_diff_pct": round(entry_diff_pct, 2),
                    "accepted": accepted,
                    "rejection_reasons": reasons,
                }
            )
    else:
        arm_a = arm_order[0] if arm_order else ""
        arm_b = ""

    metrics_abba: dict[str, Any] = {}
    if accepted_a and accepted_b:
        for key in (
            "guest_fps_med",
            "guest_fps_p10",
            "cp_exec_med_ms",
            "gpu_exec_med_ms",
            "gpu_gap_med_ms",
            "draws_med",
        ):
            vals_a = [float(b[key]) for b in accepted_a]
            vals_b = [float(b[key]) for b in accepted_b]
            if any(vals_a) or any(vals_b):
                metrics_abba[key] = summarize_abba_metric(vals_a, vals_b)

    restore_ms = [
        float(e["elapsed_ms"])
        for e in xsav_events
        if e.get("event") == "restored"
        and e.get("op") != "restore_file"
        and isinstance(e.get("elapsed_ms"), (int, float))
    ]
    file_restore_ms = [
        float(e["elapsed_ms"])
        for e in xsav_events
        if e.get("event") == "restored"
        and e.get("op") == "restore_file"
        and isinstance(e.get("elapsed_ms"), (int, float))
    ]
    xsav_failures = [
        e for e in xsav_events
        if e.get("event") == "failed" and e.get("op") != "restore_file"
    ]
    file_restore_failures = [
        e for e in xsav_events
        if e.get("event") == "failed" and e.get("op") == "restore_file"
    ]

    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "blocks": block_summaries,
        "pairs": pairs_report,
        "accepted_pairs": len(accepted_a),
        "rejected_pairs": rejected_pairs,
        "abba_metrics": metrics_abba,
        "xsav": {
            "events": len(xsav_events),
            "restores": len(restore_ms),
            "restore_ms": summarize_samples(restore_ms),
            "restore_latencies_ms": restore_ms,
            "file_restores": len(file_restore_ms),
            "file_restore_failures": len(file_restore_failures),
            "failures": len(xsav_failures),
        },
    }


def _wait_for_log_match(
    dev: AdbDevice,
    log_remote: str,
    pattern: re.Pattern[str],
    *,
    start_line: int = 0,
    timeout_s: float = 30.0,
    poll_s: float = 0.25,
) -> tuple[re.Match[str] | None, int]:
    deadline = time.monotonic() + timeout_s
    last_line = start_line
    while time.monotonic() < deadline:
        tail = dev.shell(
            f"tail -n +{last_line + 1} {shlex.quote(log_remote)} 2>/dev/null || true",
            check=False,
        )
        if tail:
            lines = tail.splitlines()
            for idx, ln in enumerate(lines):
                if m := pattern.search(ln):
                    return m, last_line + idx + 1
            last_line += len(lines)
        time.sleep(poll_s)
    return None, last_line


def run_live_abba_adb(
    *,
    serial: str | None,
    adb_bin: str | None,
    package: str,
    arms_spec: str,
    out_dir: pathlib.Path,
    game_uri: str | None = None,
    rounds: int = 2,
    block_s: float = 11.0,
    transient_drop_s: float = 1.5,
    max_start_gpu0_c: float = 35.0,
    max_entry_draws_diff_pct: float = 5.0,
    min_crop_ssim: float = 0.90,
    use_xsav: bool = False,
    entry_frame: int | None = None,
    restore_file: str | None = None,
    deterministic_capture: bool = True,
    capture_end_tick: int | None = None,
    pad_script_path: pathlib.Path | None = None,
    settle_s: float = 5.0,
    cooldown_timeout_s: int = 300,
) -> dict[str, Any]:
    """Run live in-process (or XSAV checkpoint-reset) A-B-B-A benchmark over ADB."""
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = parse_arm_specs(arms_spec)
    arm_a, props_a = arms[0]
    arm_b, props_b = arms[1]
    arm_props = {arm_a: props_a, arm_b: props_b}
    schedule = build_abba_schedule(arm_a, arm_b, rounds=rounds)
    restore_file_rel: str | None = None
    if restore_file is not None:
        restore_file_rel = normalize_xsav_relpath(restore_file)
        use_xsav = True
    if entry_frame is not None and (not use_xsav or entry_frame < 0):
        raise ValueError("--entry-frame requires --use-xsav and a nonnegative frame")
    if capture_end_tick is not None and (not use_xsav or capture_end_tick <= 0):
        raise ValueError("--capture-end-tick requires --use-xsav and a positive tick")
    if not 10 <= block_s <= 12 or not 1 <= transient_drop_s <= 2:
        raise ValueError("live ABBA requires 10–12 s blocks with 1–2 s discarded")
    if not 0 < max_start_gpu0_c <= 35:
        raise ValueError("live ABBA requires gpu0_c <= 35 C")

    dev = AdbDevice(serial=serial, adb_bin=adb_bin)
    root = dev.storage_root(package)
    log_remote = f"{root}/xe.log"
    saved_notif = dev.suppress_notifications()
    block_metadata: dict[int, dict[str, Any]] = {}
    ref_entry_png = out_dir / "ref_entry.png"
    ref_end_png = out_dir / "ref_end.png"
    restore_file_status: str | None = None
    xsav_paused = False

    try:
        # 1. Strict pre-clean thermal gate (gpu0_c <= 35 C) while app is cool/idle.
        if game_uri:
            dev.force_stop(package)
            dev.clear_debug_props()
        therm_t0 = dev.wait_cooldown(
            max_start_gpu0_c, timeout_s=cooldown_timeout_s, poll_s=10, require_gpu0=True
        )
        if not therm_t0.get("cooled", False):
            return {
                "verdict": "FAIL",
                "summary": (
                    f"Thermal gate failed before clean window: "
                    f"gpu0_c={therm_t0.get('gpu0_c')} > {max_start_gpu0_c}"
                ),
                "metrics": {"gpu0_c_start": therm_t0.get("gpu0_c")},
                "details": {"thermal_t0": therm_t0},
            }

        dev.set_prop("debug.xendroid.live_bench", "1")
        if pad_script_path and pad_script_path.is_file():
            remote_pad = f"{root}/pad/{pad_script_path.name}"
            dev.shell(f"mkdir -p {shlex.quote(f'{root}/pad')}", check=False)
            dev.push_text(
                remote_pad,
                pad_script_path.read_text(encoding="utf-8"),
                filename=pad_script_path.name,
            )
            dev.set_prop("debug.xendroid.pad_script", f"pad/{pad_script_path.name}")

        if game_uri:
            dev.shell(f"rm -f {shlex.quote(log_remote)}", check=False)
            escaped_uri = game_uri.replace("'", "'\\''")
            dev.shell(
                f"am start -n {package}/{DEFAULT_ACTIVITY} -a {DEFAULT_ACTION} "
                f"--es game_uri '{escaped_uri}'"
            )
            time.sleep(max(1.0, settle_s))

        # Attach mode may point at an existing xe.log with old ABBA rounds.
        wc_raw = dev.shell(
            f"wc -l < {shlex.quote(log_remote)} 2>/dev/null || echo 0",
            check=False,
        ).strip()
        start_line = int(wc_raw) if wc_raw.isdigit() else 0
        log_cursor = start_line
        xsav_paused = False

        def _pause_for_cool() -> bool:
            nonlocal log_cursor, xsav_paused
            if xsav_paused:
                return True
            p_nonce = uuid.uuid4().hex[:8]
            dev.set_prop("debug.xendroid.xsav_cmd", f"pause#{p_nonce}")
            pm, log_cursor = _wait_for_log_match(
                dev,
                log_remote,
                re.compile(rf"XDROID-XSAV:\s*paused\b.*\bnonce={p_nonce}\b"),
                start_line=log_cursor,
                timeout_s=15.0,
            )
            if pm is None:
                return False
            xsav_paused = True
            return True

        def _resume_if_paused() -> bool:
            nonlocal log_cursor, xsav_paused
            if not xsav_paused:
                return True
            r_nonce = uuid.uuid4().hex[:8]
            dev.set_prop("debug.xendroid.xsav_cmd", f"resume#{r_nonce}")
            rm, log_cursor = _wait_for_log_match(
                dev,
                log_remote,
                re.compile(rf"XDROID-XSAV:\s*resumed\b.*\bnonce={r_nonce}\b"),
                start_line=log_cursor,
                timeout_s=15.0,
            )
            if rm is None:
                return False
            xsav_paused = False
            return True

        if use_xsav:
            need_boot_save = True
            if restore_file_rel is not None:
                remote_xsav = f"{root}/xsav/{restore_file_rel}"
                probe = dev.shell(
                    f"test -s {shlex.quote(remote_xsav)} && echo EXISTS || echo MISSING",
                    check=False,
                ).strip()
                if probe == "EXISTS":
                    rf_nonce = uuid.uuid4().hex[:8]
                    dev.set_prop(
                        "debug.xendroid.xsav_cmd",
                        f"restore_file:{restore_file_rel}#{rf_nonce}",
                    )
                    rf_m, log_cursor = _wait_for_log_match(
                        dev,
                        log_remote,
                        re.compile(rf"XDROID-XSAV:\s*(restored|failed)\b.*\bnonce={rf_nonce}\b"),
                        start_line=log_cursor,
                        timeout_s=30.0,
                    )
                    if rf_m is not None and rf_m.group(1) == "restored":
                        xsav_paused = False
                        restore_file_status = "restored"
                        # Pause before save_mem so RAM snapshot and ref_entry.png capture the exact same frame.
                        _pause_for_cool()
                        # Snapshot restored disk state into RAM for fast per-block restore_mem.
                        sm_nonce = uuid.uuid4().hex[:8]
                        dev.set_prop("debug.xendroid.xsav_cmd", f"save_mem#{sm_nonce}")
                        saved_m, log_cursor = _wait_for_log_match(
                            dev,
                            log_remote,
                            re.compile(rf"XDROID-XSAV:\s*(saved|failed)\b.*\bnonce={sm_nonce}\b"),
                            start_line=log_cursor,
                            timeout_s=30.0,
                        )
                        if saved_m is None or saved_m.group(1) != "saved":
                            return {
                                "verdict": "FAIL",
                                "summary": (
                                    saved_m.group()
                                    if saved_m
                                    else "XSAV save_mem timed out after restore_file"
                                ),
                                "metrics": {"restore_file_status": restore_file_status},
                                "details": {},
                            }
                        need_boot_save = False
                    else:
                        restore_file_status = "fallback_incompatible"
                else:
                    restore_file_status = "fallback_missing"

            if need_boot_save:
                nonce = uuid.uuid4().hex[:8]
                frame_suffix = "" if entry_frame is None else f"@{entry_frame}"
                dev.set_prop("debug.xendroid.xsav_cmd", f"save_mem{frame_suffix}#{nonce}")
                saved_m, log_cursor = _wait_for_log_match(
                    dev,
                    log_remote,
                    re.compile(rf"XDROID-XSAV:\s*(saved|failed)\b.*\bnonce={nonce}\b"),
                    start_line=log_cursor,
                    timeout_s=240.0 if entry_frame is not None else 30.0,
                )
                if saved_m is None or saved_m.group(1) != "saved":
                    return {
                        "verdict": "FAIL",
                        "summary": saved_m.group() if saved_m else "XSAV save_mem timed out",
                        "metrics": {"restore_file_status": restore_file_status},
                        "details": {},
                    }
                if restore_file_rel is not None:
                    # Persist newly created compatible checkpoint to disk for future runs.
                    sf_nonce = uuid.uuid4().hex[:8]
                    dev.set_prop(
                        "debug.xendroid.xsav_cmd",
                        f"save_file:{restore_file_rel}#{sf_nonce}",
                    )
                    sf_m, log_cursor = _wait_for_log_match(
                        dev,
                        log_remote,
                        re.compile(rf"XDROID-XSAV:\s*(saved|failed)\b.*\bnonce={sf_nonce}\b"),
                        start_line=log_cursor,
                        timeout_s=60.0,
                    )
                    if sf_m is None or sf_m.group(1) != "saved":
                        return {
                            "verdict": "FAIL",
                            "summary": (
                                sf_m.group()
                                if sf_m
                                else f"XSAV fallback save_file:{restore_file_rel} timed out"
                            ),
                            "metrics": {"restore_file_status": restore_file_status},
                            "details": {},
                        }
            if not _pause_for_cool():
                return {
                    "verdict": "FAIL",
                    "summary": "XSAV pause timed out after save_mem",
                    "metrics": {"restore_file_status": restore_file_status},
                    "details": {},
                }
            dev.screencap(ref_entry_png)

        for idx, item in enumerate(schedule):
            blk = int(item["block"])
            arm = str(item["arm"])
            nonce = uuid.uuid4().hex[:8]
            if not xsav_paused:
                pre_therm = dev.read_thermal_state()
                pre_g = pre_therm.get("gpu0_c")
                if not isinstance(pre_g, (int, float)) or pre_g > max_start_gpu0_c:
                    _pause_for_cool()
            blk_therm = dev.wait_cooldown(
                max_start_gpu0_c,
                timeout_s=cooldown_timeout_s,
                poll_s=10,
                require_gpu0=True,
            )
            if not blk_therm["cooled"]:
                return {"verdict": "FAIL", "summary": f"Block {blk}: GPU0 did not cool",
                        "metrics": {}, "details": {"thermal": blk_therm}}
            for prop_name, prop_val in arm_props[arm].items():
                dev.set_prop(prop_name, prop_val)
            mark_paused_entry = False
            if use_xsav:
                mark_paused_entry = bool(deterministic_capture)
                pause_suffix = ":pause" if mark_paused_entry else ""
                dev.set_prop(
                    "debug.xendroid.bench_mark",
                    f"{arm}:{blk}:restore_begin{pause_suffix}#{nonce}",
                )
                dev.set_prop("debug.xendroid.xsav_cmd", f"restore_mem#{nonce}")
                rest_m, log_cursor = _wait_for_log_match(
                    dev,
                    log_remote,
                    re.compile(rf"XDROID-XSAV:\s*(restored|failed)\b.*\bnonce={nonce}\b"),
                    start_line=log_cursor,
                    timeout_s=20.0,
                )
                if rest_m is None or rest_m.group(1) != "restored":
                    return {"verdict": "FAIL", "summary": f"Block {blk}: restore failed or timed out",
                            "metrics": {}, "details": {"ack": rest_m.group() if rest_m else None}}
                xsav_paused = False
            else:
                if not _resume_if_paused():
                    return {"verdict": "FAIL", "summary": f"Block {blk}: resume timed out",
                            "metrics": {}, "details": {}}
                dev.set_prop("debug.xendroid.bench_mark", f"{arm}:{blk}:begin#{nonce}")

            began, log_cursor = _wait_for_log_match(
                dev,
                log_remote,
                re.compile(rf"XDROID-BENCH-LIVE: phase=begin .*?\bnonce={nonce}\b"),
                start_line=log_cursor,
                timeout_s=5.0,
            )
            if began is None:
                return {"verdict": "FAIL", "summary": f"Block {blk}: begin marker timed out",
                        "metrics": {}, "details": {}}

            # Thermal reading at block start + visual crop_ssim check on post-restore swap.
            # When mark_paused_entry is active, the device holds frame +1 pixel-exact
            # on SurfaceFlinger until debug.xendroid.bench_mark is cleared below.
            blk_crop_ssim: float | None = None
            entry_png = out_dir / f"block_{blk:02d}_{arm}_entry.png"
            dev.screencap(entry_png)
            if entry_png.is_file():
                if blk == 0 and (not use_xsav or mark_paused_entry):
                    ref_entry_png.write_bytes(entry_png.read_bytes())
                cmp_entry = compare_images(
                    ref_entry_png,
                    entry_png,
                    metric="crop_ssim",
                    ssim_threshold=min_crop_ssim,
                )
                blk_crop_ssim = cmp_entry.get("crop_ssim")
            elif ref_entry_png.is_file():
                blk_crop_ssim = 0.0

            if mark_paused_entry:
                # Release deterministic +1 frame freeze and start clean block timer.
                dev.set_prop("debug.xendroid.bench_mark", "")

            end_time = time.monotonic() + block_s
            block_metadata[blk] = {
                "gpu0_c": blk_therm.get("gpu0_c"),
                "crop_ssim": blk_crop_ssim,
            }

            if capture_end_tick is not None:
                # Deterministic +N (e.g. +300) capture: arm on-device tick freeze
                # so screencap captures the exact tick without Wi-Fi timing jitter.
                end_pause_nonce = f"end{blk}_{nonce}"
                dev.set_prop(
                    "debug.xendroid.xsav_cmd",
                    f"pause@+{capture_end_tick}#{end_pause_nonce}",
                )
                pm, log_cursor = _wait_for_log_match(
                    dev,
                    log_remote,
                    re.compile(rf"XDROID-XSAV:\s*paused\b.*\bnonce={end_pause_nonce}\b"),
                    start_line=log_cursor,
                    timeout_s=max(30.0, block_s * 3.0),
                )
                if pm is None:
                    return {
                        "verdict": "FAIL",
                        "summary": f"Block {blk}: deterministic pause@+{capture_end_tick} timed out",
                        "metrics": {},
                        "details": {},
                    }
                xsav_paused = True
                end_png = out_dir / f"block_{blk:02d}_{arm}_end.png"
                dev.screencap(end_png)
                end_crop_ssim: float | None = None
                if end_png.is_file():
                    if blk == 0:
                        ref_end_png.write_bytes(end_png.read_bytes())
                    cmp_end = compare_images(
                        ref_end_png,
                        end_png,
                        metric="crop_ssim",
                        ssim_threshold=min_crop_ssim,
                    )
                    end_crop_ssim = cmp_end.get("crop_ssim")
                elif ref_end_png.is_file():
                    end_crop_ssim = 0.0
                block_metadata[blk]["end_crop_ssim"] = end_crop_ssim

                pre_end_cursor = log_cursor
                dev.set_prop("debug.xendroid.bench_mark", f"{arm}:{blk}:end#{nonce}")
                if not _resume_if_paused():
                    return {
                        "verdict": "FAIL",
                        "summary": f"Block {blk}: resume after end capture timed out",
                        "metrics": {},
                        "details": {},
                    }
                ended, end_cursor = _wait_for_log_match(
                    dev,
                    log_remote,
                    re.compile(rf"XDROID-BENCH-LIVE: phase=end .*?\bnonce={nonce}\b"),
                    start_line=pre_end_cursor,
                    timeout_s=5.0,
                )
                log_cursor = max(log_cursor, end_cursor)
            else:
                time.sleep(max(0.0, end_time - time.monotonic()))
                dev.set_prop("debug.xendroid.bench_mark", f"{arm}:{blk}:end#{nonce}")
                ended, log_cursor = _wait_for_log_match(
                    dev,
                    log_remote,
                    re.compile(rf"XDROID-BENCH-LIVE: phase=end .*?\bnonce={nonce}\b"),
                    start_line=log_cursor,
                    timeout_s=5.0,
                )

            if ended is None:
                return {"verdict": "FAIL", "summary": f"Block {blk}: end marker timed out",
                        "metrics": {}, "details": {}}
            if idx + 1 < len(schedule):
                _pause_for_cool()

        raw_log = dev.run(["exec-out", "tail", "-n", f"+{start_line + 1}", log_remote], binary=False)
        log_text = raw_log if isinstance(raw_log, str) else ""
        (out_dir / "xe.log").write_text(log_text, encoding="utf-8")
        (out_dir / "block_metadata.json").write_text(json.dumps(block_metadata), encoding="utf-8")
    finally:
        if xsav_paused:
            with contextlib.suppress(Exception):
                dev.set_prop("debug.xendroid.xsav_cmd", "resume#cleanup")
                time.sleep(0.1)
        with contextlib.suppress(Exception):
            dev.set_prop("debug.xendroid.live_bench", "0")
        with contextlib.suppress(Exception):
            dev.set_prop("debug.xendroid.bench_mark", "")
        with contextlib.suppress(Exception):
            dev.set_prop("debug.xendroid.xsav_cmd", "")
        with contextlib.suppress(Exception):
            if pad_script_path is not None:
                dev.set_prop("debug.xendroid.pad_script", "stop")
        with contextlib.suppress(Exception):
            dev.restore_notifications(saved_notif)

    parsed = parse_live_abba_log(
        log_text,
        transient_drop_s=transient_drop_s,
        max_entry_draws_diff_pct=max_entry_draws_diff_pct,
        min_crop_ssim=min_crop_ssim,
        max_start_gpu0_c=max_start_gpu0_c,
        block_metadata=block_metadata,
    )

    accepted = parsed["accepted_pairs"]
    rejected = parsed["rejected_pairs"]
    fps_ci = (parsed["abba_metrics"].get("guest_fps_med") or {}).get("delta_ci")
    xsav = parsed["xsav"]
    complete = accepted + rejected == len(schedule) // 2
    restores_ok = not use_xsav or (xsav["restores"] == len(schedule)
                                   and not xsav["failures"] and xsav["restore_ms"]["max"] < 2000)
    verdict = "PASS" if accepted and complete and restores_ok else "FAIL"
    summary = (
        f"Live ABBA ({parsed['arm_a']} vs {parsed['arm_b']}): "
        f"{accepted} accepted pair(s), {rejected} rejected"
    )
    if fps_ci:
        summary += (
            f" | guest_fps delta={fps_ci['estimate']:+.2f} "
            f"[{fps_ci['ci_low']:+.2f}, {fps_ci['ci_high']:+.2f}]"
        )
    if restore_file_rel is not None:
        parsed["restore_file"] = {
            "path": restore_file_rel,
            "status": restore_file_status,
        }
    return {
        "verdict": verdict,
        "summary": summary,
        "metrics": {
            "accepted_pairs": accepted,
            "rejected_pairs": rejected,
            "guest_fps_delta_med": fps_ci["estimate"] if fps_ci else None,
            "guest_fps_ci_low": fps_ci["ci_low"] if fps_ci else None,
            "guest_fps_ci_high": fps_ci["ci_high"] if fps_ci else None,
            "xsav_restores": parsed["xsav"]["restores"],
            "xsav_restore_ms_med": parsed["xsav"]["restore_ms"]["median"],
            "restore_file_status": restore_file_status,
        },
        "details": parsed,
    }
