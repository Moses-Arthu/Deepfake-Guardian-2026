"""
Deepfake Guardian 2026 — Strict Blink Forensics

Counting blinks per minute is no longer enough: modern generators add blinks.
Real blinks, though, have a physiological signature that is hard to fake, so this
module measures every individual blink from the left/right Eye Aspect Ratio (EAR)
series and checks:

  - duration          real blinks last ~100–400 ms
  - close/open speed  eyelids close fast and reopen more slowly (ratio ~1.2–3)
  - left/right sync   both eyes reach their minimum within ~1 frame (≈40 ms)
  - completeness      most blinks close the eye (EAR drops ≥ 25% below open level;
                      shallower dips are counted as partial "flutter" blinks)
  - rhythm            gaps between blinks are irregular (coefficient of variation ≥ 0.3)
  - rate              ~8–30 blinks per minute (only judged on clips ≥ 10 s)

Each check returns pass / warn / fail with a plain-language explanation; the
suspicion score is the share of failed checks (warnings count half), and it is
only reported as "judgeable" when the clip shows a face long enough to see blinks.
"""

import numpy as np


def _smooth(x, k=3):
    x = np.asarray(x, dtype=float)
    if len(x) < k:
        return x
    pad = k // 2  # pad with edge values (zero padding would look like closed eyes at clip edges)
    return np.convolve(np.pad(x, pad, mode="edge"), np.ones(k) / k, mode="valid")


def _find_blinks(ear, baseline, noise, fps):
    """
    Eyelid dips below the open-eye baseline. A dip counts if it drops more than
    max(12% of baseline, 4x the measurement noise); it is a *full* blink if it goes
    below 75% of baseline, otherwise a *partial* (half) blink. Dips closer than
    2 frames are merged so noise doesn't split one blink into two.
    """
    thr = baseline - max(0.12 * baseline, 4.0 * noise)
    below = np.nan_to_num(ear, nan=baseline) < thr
    segs, i, n = [], 0, len(ear)
    while i < n:
        if below[i]:
            j = i
            while j + 1 < n and below[j + 1]:
                j += 1
            if segs and i - segs[-1][1] <= 2:
                segs[-1][1] = j
            else:
                segs.append([i, j])
            i = j + 1
        else:
            i += 1
    blinks = []
    for s, e in segs:
        dur = (e - s + 1) / fps
        if dur > 1.5:  # eyes closed / looking down, not a blink
            continue
        seg = ear[s:e + 1]
        m = s + int(np.nanargmin(seg))
        blinks.append({"start": s, "min": m, "end": e, "duration": dur,
                       "full": bool(np.nanmin(seg) < baseline * 0.75)})
    return blinks


def analyze_blinks(left_ear, right_ear, fps, face_ratio=1.0):
    """
    left_ear / right_ear: per-frame EAR (np.nan where no face). fps: frames per second.
    Returns dict with 'judgeable', 'suspicion' (0-1), 'checks' list and summary stats.
    """
    left = np.asarray(left_ear, dtype=float)
    right = np.asarray(right_ear, dtype=float)
    fps = float(fps) if fps and fps > 0 else 30.0
    n = len(left)
    duration = n / fps
    valid = ~(np.isnan(left) | np.isnan(right))
    result = {"judgeable": False, "suspicion": 0.0, "checks": [], "blinks": 0,
              "duration_s": duration, "face_ratio": float(face_ratio)}

    if valid.sum() < fps * 3 or face_ratio < 0.5:
        result["reason"] = "Not enough face footage (need ~3 s with a visible face) to analyze blinks."
        return result

    avg = (left + right) / 2.0
    avg_s = _smooth(np.where(valid, avg, np.nanmedian(avg[valid])))
    baseline = float(np.percentile(avg_s[valid], 75))  # open-eye level
    if baseline <= 0.05:
        result["reason"] = "Eyes not measurable (closed, occluded or tiny in frame)."
        return result

    open_vals = avg_s[valid & (avg_s >= np.percentile(avg_s[valid], 40))]
    noise = float(np.median(np.abs(open_vals - np.median(open_vals))) * 1.4826) if len(open_vals) else 0.01
    blinks = _find_blinks(np.where(valid, avg_s, np.nan), baseline, noise, fps)
    result["blinks"] = len(blinks)
    result["judgeable"] = True
    checks = []

    def add(name, status, value, detail):
        checks.append({"name": name, "status": status, "value": value, "detail": detail})

    # --- Rate (needs a reasonably long clip) ---
    face_seconds = valid.sum() / fps
    rate = len(blinks) / face_seconds * 60.0
    result["blinks_per_minute"] = rate
    if not blinks:
        if face_seconds >= 20:
            add("Blink rate", "fail", "0 blinks", f"No blinks in {face_seconds:.0f} s of visible face — very unusual for a real person.")
        else:
            add("Blink rate", "warn", "0 blinks", f"No blinks in {face_seconds:.0f} s; real people sometimes go 10–15 s without blinking.")
    elif face_seconds >= 10:
        if 6 <= rate <= 45:
            add("Blink rate", "pass", f"{rate:.1f}/min", "Within the normal human range (incl. faster blinking while talking).")
        elif 3 <= rate < 6 or 45 < rate <= 60:
            add("Blink rate", "warn", f"{rate:.1f}/min", "Slightly outside the usual range.")
        else:
            add("Blink rate", "fail", f"{rate:.1f}/min", "Far outside the normal human blink rate.")

    # Shape checks need several measurable blinks (≥ 2 frames each)
    measurable = [b for b in blinks if b["end"] - b["start"] >= 1]
    if len(measurable) >= 3:
        blinks = measurable
        frame_ms = 1000.0 / fps
        # --- Duration ---
        durs = np.array([b["duration"] * 1000 for b in blinks])
        odd = np.mean((durs < 60) | (durs > 500))
        dur_txt = f"{np.median(durs):.0f} ms median"
        if odd <= 0.2:
            add("Blink duration", "pass", dur_txt, "Blink lengths look human (~100–400 ms).")
        elif odd <= 0.5:
            add("Blink duration", "warn", dur_txt, "Some blinks are unusually short or long.")
        else:
            add("Blink duration", "fail", dur_txt, "Most blinks are too short or too long to be natural.")

        # --- Close/open speed asymmetry (needs ≥ 3 frames per blink to measure) ---
        ratios = []
        for b in blinks:
            close_t = b["min"] - b["start"] + 1
            open_t = b["end"] - b["min"] + 1
            if b["end"] - b["start"] >= 2:
                ratios.append(open_t / close_t)
        if len(ratios) >= 2 and fps >= 20:
            r = float(np.median(ratios))
            if r >= 1.1:
                add("Close vs open speed", "pass", f"opens {r:.1f}× slower",
                    "Eyelids close quickly and reopen more slowly, like real blinks.")
            elif r >= 0.8:
                add("Close vs open speed", "warn", f"ratio {r:.1f}",
                    "Closing and opening take about the same time — slightly mechanical.")
            else:
                add("Close vs open speed", "fail", f"ratio {r:.1f}",
                    "Eyes reopen faster than they close, the reverse of natural blinks.")

        # --- Left/right synchronization ---
        offsets = []
        for b in blinks:
            s, e = max(0, b["start"] - 3), min(n, b["end"] + 4)  # widen: a lagging eye may fall outside
            l_seg, r_seg = _smooth(left[s:e]), _smooth(right[s:e])
            if np.isnan(l_seg).any() or np.isnan(r_seg).any():
                continue
            offsets.append(abs(int(np.argmin(l_seg)) - int(np.argmin(r_seg))) * frame_ms)
        if offsets:
            off = float(np.median(offsets))
            if off <= 45:
                add("Left/right eye sync", "pass", f"{off:.0f} ms apart", "Both eyes blink together.")
            elif off <= 90:
                add("Left/right eye sync", "warn", f"{off:.0f} ms apart", "Eyes are slightly out of step.")
            else:
                add("Left/right eye sync", "fail", f"{off:.0f} ms apart",
                    "The two eyes blink at different moments — a common generation artifact.")

        # --- Completeness ---
        full = float(np.mean([b["full"] for b in blinks]))
        if full >= 0.6:
            add("Blink completeness", "pass", f"{full*100:.0f}% full blinks", "Most blinks close the eye properly.")
        elif full >= 0.3:
            add("Blink completeness", "warn", f"{full*100:.0f}% full blinks", "Many blinks are shallow half-blinks.")
        else:
            add("Blink completeness", "fail", f"{full*100:.0f}% full blinks",
                "Blinks barely close the eye — typical of synthesized 'flutter' blinks.")

        # --- Rhythm (needs ≥ 4 blinks) ---
        if len(blinks) >= 4:
            gaps = np.diff([b["min"] for b in blinks]) / fps
            cv = float(np.std(gaps) / (np.mean(gaps) + 1e-6))
            if cv >= 0.3:
                add("Blink rhythm", "pass", f"variation {cv:.2f}", "Gaps between blinks are irregular, as in real people.")
            elif cv >= 0.15:
                add("Blink rhythm", "warn", f"variation {cv:.2f}", "Blinks are fairly evenly spaced.")
            else:
                add("Blink rhythm", "fail", f"variation {cv:.2f}",
                    "Blinks are metronome-regular — real blinking is irregular.")

    result["checks"] = checks
    if checks:
        weight = {"pass": 0.0, "warn": 0.5, "fail": 1.0}
        result["suspicion"] = float(np.mean([weight[c["status"]] for c in checks]))
        result["fails"] = sum(c["status"] == "fail" for c in checks)
    return result
