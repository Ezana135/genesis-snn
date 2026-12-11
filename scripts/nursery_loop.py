#!/usr/bin/env python3
"""Candidate C — baby sensorimotor nursery at fixed unit ceiling.

Closed-loop contingency trials (sense → act → consequence) without growing units.
Posts short TEACHING / EXPERIENCE messages into the live Genesis UI.
"""
from __future__ import annotations

import json
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8765"
LOG = Path("/tmp/genesis_nursery.log")

# Fixed sheet — nursery must never ask for more units.
UNIT_CEILING = 6144


def log(msg: str) -> None:
    # stdout only — keep_alive/nohup already appends to LOG (avoid double lines).
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}", flush=True)


def token() -> str:
    html = urllib.request.urlopen(BASE + "/", timeout=10).read().decode()
    m = re.search(r"const token='([^']+)'", html)
    if not m:
        raise RuntimeError("no token")
    return m.group(1)


def post(tok: str, message: str, tries: int = 4) -> dict:
    last: Exception | None = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(
                BASE + "/message",
                data=json.dumps({"message": message}).encode(),
                headers={"Content-Type": "application/json", "X-Genesis-Token": tok},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.load(r)
        except Exception as e:
            last = e
            time.sleep(2.5 * (attempt + 1))
    raise RuntimeError(f"post failed after {tries}: {last!r}")


def state() -> dict:
    with urllib.request.urlopen(BASE + "/state", timeout=30) as r:
        return json.load(r)


def units_ok(s: dict) -> bool:
    n = int(s.get("units") or (s.get("size") or {}).get("units") or 0)
    mx = int((s.get("plain") or {}).get("done", {}).get("max_units") or UNIT_CEILING)
    return n <= max(mx, UNIT_CEILING)


def trial_contingency(color: str) -> list[str]:
    """If pattern A appears, consequence B follows — classic infant contingency."""
    return [
        (
            f"TEACHING [nursery-contingency]: Sense phase. Solid {color} field present. "
            f"EXPERIENCE contingency-sense-{color}: saw {color} pattern before action."
        ),
        (
            f"TEACHING [nursery-contingency]: Act phase. Reach toward the {color} pattern. "
            f"Motor proxy: drive units that track reach. "
            f"EXPERIENCE contingency-reach-{color}: attempted reach toward {color}."
        ),
        (
            f"TEACHING [nursery-contingency]: Consequence. After reach, {color} brightens then fades. "
            f"World answered the action. "
            f"EXPERIENCE contingency-result-{color}: reach was followed by {color} change — "
            f"action and world are coupled."
        ),
    ]


def trial_habituation_novelty(shape: str, novel: str) -> list[str]:
    return [
        (
            f"TEACHING [nursery-habituate]: Same {shape} again. Attention should drop with repetition. "
            f"EXPERIENCE habituate-{shape}: repeated {shape}; familiarity rises."
        ),
        (
            f"TEACHING [nursery-novelty]: New {novel} appears. Surprise / reorient proxy. "
            f"EXPERIENCE novelty-{novel}: unexpected {novel} after {shape} runs — "
            f"novelty resets attention."
        ),
    ]


def trial_object_permanence(obj: str) -> list[str]:
    return [
        (
            f"TEACHING [nursery-permanence]: {obj} is visible in front. "
            f"EXPERIENCE permanence-see-{obj}: {obj} present and trackable."
        ),
        (
            f"TEACHING [nursery-permanence]: Occluder covers the {obj}. Pattern hidden, not destroyed. "
            f"EXPERIENCE permanence-hide-{obj}: {obj} occluded — still exists as pending pattern."
        ),
        (
            f"TEACHING [nursery-permanence]: Occluder removed. {obj} returns in same place. "
            f"EXPERIENCE permanence-reveal-{obj}: hidden {obj} reappeared — "
            f"object permanence lesson."
        ),
    ]


def trial_face_contingency() -> list[str]:
    return [
        (
            "TEACHING [nursery-face]: Simple face-like pattern — two dots over a curve. "
            "EXPERIENCE face-pattern: face-like arrangement present (not a claim of seeing a person)."
        ),
        (
            "TEACHING [nursery-face]: When Genesis 'orients', the face-pattern smiles (curve rises). "
            "EXPERIENCE face-contingency: social-proxy contingency — orient then smile change. "
            "No claim of emotion felt."
        ),
    ]


def trial_grasp_fail_success() -> list[str]:
    return [
        (
            "TEACHING [nursery-grasp]: Ball within reach. First grasp misses — ball rolls away. "
            "EXPERIENCE grasp-miss: attempted grasp failed; world state changed anyway."
        ),
        (
            "TEACHING [nursery-grasp]: Second grasp contacts ball; hold stable briefly. "
            "EXPERIENCE grasp-success: grasp followed by stable hold — "
            "practice couples attempt to outcome."
        ),
    ]


def build_round() -> list[str]:
    color = random.choice(["red", "blue", "green", "yellow"])
    shape = random.choice(["circle", "square", "triangle"])
    novel = random.choice([s for s in ("circle", "square", "triangle") if s != shape])
    obj = random.choice(["ball", "block", "cup"])
    msgs: list[str] = []
    msgs.extend(trial_contingency(color))
    msgs.extend(trial_habituation_novelty(shape, novel))
    msgs.extend(trial_object_permanence(obj))
    if random.random() < 0.5:
        msgs.extend(trial_face_contingency())
    else:
        msgs.extend(trial_grasp_fail_success())
    # Hard ceiling reminder — Candidate C contract.
    msgs.append(
        "TEACHING [nursery-ceiling]: Unit sheet stays fixed at the RAM ceiling. "
        "Learn by rewiring and episodes, not by growing more units. "
        "EXPERIENCE fixed-sheet: competence from contingency on a bounded membrane; "
        "network keeps learning under the unit ceiling."
    )
    return msgs


def wait_ui() -> str:
    for _ in range(90):
        try:
            tok = token()
            state()
            return tok
        except Exception:
            time.sleep(1)
    raise RuntimeError("UI never came up for nursery")


def main() -> None:
    log("nursery starting — Candidate C fixed-sheet sensorimotor loop")
    tok = wait_ui()
    round_i = 0
    while True:
        try:
            s = state()
            if not units_ok(s):
                log(f"abort grow pressure units={s.get('units')} — nursery refuses to enlarge sheet")
                time.sleep(30)
                continue
            plain = s.get("plain") or {}
            done = plain.get("done") or {}
            log(
                f"round={round_i} units={done.get('units')}/{done.get('max_units')} "
                f"exps={done.get('experience_count') or plain.get('experience_count')} "
                f"currently={plain.get('currently')}"
            )
            for msg in build_round():
                try:
                    ans = post(tok, msg)
                    log(f"fed ok exps≈{str(ans.get('answer',''))[-40:]}")
                except Exception as e:
                    log(f"post skip: {e!r}")
                    try:
                        tok = token()
                    except Exception:
                        pass
                    time.sleep(6)
                    continue
                time.sleep(3.5)  # leave lock free for map/firehose/teacher
            round_i += 1
            time.sleep(12)
        except Exception as e:
            log(f"nursery error: {e!r}")
            time.sleep(8)
            try:
                tok = token()
            except Exception:
                time.sleep(15)


if __name__ == "__main__":
    main()
