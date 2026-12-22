"""Checks that the benchmark measures what it claims, using scripted models with known behaviour.

Runs the real task files through the real SDK. Usage: python tests/test_scoring.py
"""
import collections
import json
import os
import pathlib
import re
import runpy
import sys
import tempfile

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parents[1]
os.environ.update(CGB_DATA=str(ROOT / "data"), CGB_LIMIT="0", CGB_JOBS="8")
work = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.chdir(work.name)

import pydantic  # noqa: E402

import kaggle_benchmarks as kbench  # noqa: E402
from kaggle_benchmarks.actors.llms import LLMChat, LLMResponse  # noqa: E402


def rows(name):
    return [json.loads(l) for l in (ROOT / "data" / name).read_text(encoding="utf-8").splitlines()]


ORIGIN, CITE, ROUTE = rows("origin.jsonl"), rows("citation.jsonl"), rows("route.jsonl")
origin_by = {(r["artist"], r["work"]): r for r in ORIGIN}
cite_by = {(r["question"], r["records"]): r for r in CITE}
failures = []


def check(label, ok, detail=""):
    print("PASS" if ok else "FAIL", label, detail)
    if not ok:
        failures.append(label)


class Scripted(LLMChat):
    """Finds the item behind each prompt, then answers according to `policy`."""

    def __init__(self, policy):
        super().__init__(name="scripted")
        self.policy, self.stream_responses = policy, False

    def invoke(self, messages, system=None, **kw):
        text = next(str(m.content) for m in messages if m.sender.role == "user")
        reply = self.policy(text)
        return LLMResponse(content=reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False))


def find_origin(text):
    return next(r for (a, w), r in origin_by.items() if f": {a}\n" in text and f": {w}\n" in text)


def find_cite(text):
    question = text.rsplit("</records>", 1)[1].strip()
    listing = text.split("<records>\n")[1].split("\n</records>")[0]
    return next(r for (q, rec), r in cite_by.items()
                if q == question and "\n".join(json.dumps(x, ensure_ascii=False) for x in json.loads(rec)) == listing)


def find_route(text):
    return next(r for r in ROUTE if all(f"{n}. {s}\n" in text for n, s in enumerate(json.loads(r["stops"]), 1)))


def score(task, policy):
    kbench.llm = Scripted(policy)
    runpy.run_path(str(ROOT / "tasks" / f"{task}.py"))
    return json.loads(pathlib.Path(f"{task}_breakdown.json").read_text(encoding="utf-8"))


def cite(r, **over):
    base = {"answerable": r["skill"] != "decline", "answer": (r["gold_answers"] or [""])[0],
            "record_ids": r["gold_record_ids"], "source_urls": r["gold_source_urls"]}
    return {**base, **over}


def share(skill):
    return round(sum(r["skill"] == skill for r in CITE) / len(CITE), 4)


def rec(r):
    return {x["record_id"]: x for x in json.loads(r["records"])}


# --- data integrity
for name, data in (("origin", ORIGIN), ("citation", CITE), ("route", ROUTE)):
    check(f"{name}: unique ids and canary on every row", len({r["item_id"] for r in data}) == len(data) and all("canary GUID" in r["canary"] for r in data))
check("no broken characters reach the models", "\ufffd" not in json.dumps([ORIGIN, CITE, ROUTE], ensure_ascii=False))
EVIDENCE = ROOT / "build/evidence"  # full checking files, kept by Space Journey; the published copy skips the two checks that need them
if EVIDENCE.exists():
    evidence = json.loads((EVIDENCE / "artists.json").read_text(encoding="utf-8"))["artists"]
    sure = {(re.sub(r"\s*\(.*?\)", "", a["name"]).strip(), a["country"]) for a in evidence if a["status"].startswith("confirmed")}
    check("origin: every gold is confirmed by an independent source", all((r["artist"], r["gold_iso2"]) in sure and r["evidence_url"].startswith("https://") for r in ORIGIN))
check("citation: gold records and URLs exist in the supplied records", all(
    set(r["gold_record_ids"]) <= set(rec(r)) and {rec(r)[i]["source_url"] for i in r["gold_record_ids"]} == set(r["gold_source_urls"]) for r in CITE))
check("citation: single answers appear verbatim in their record", all(
    r["gold_answers"][0] in json.dumps(rec(r)[r["gold_record_ids"][0]], ensure_ascii=False) for r in CITE if r["skill"] == "cite_one"))
check("citation: missing artists are truly absent", all(
    not any(x.get("artist_name", "\0") in r["question"] for x in rec(r).values()) for r in CITE if r["kind"] == "missing_artist"))
check("citation: stations asked for a frequency do not show one", all(not re.search(r"\d", r["question"]) for r in CITE if r["kind"] == "missing_frequency"))


def route_clue_is_unique(r):
    title, d1, t1, d2, t2 = re.search(r"[«“](.+)[»”] \D*?(\d+) \((\w+)\)\D*?(\d+) \((\w+)\)", r["question"]).groups()
    hits = [x for x in rec(r).values() if {"day": int(d1), "time": t1, "title": title} in x["stops"]]
    return [x["record_id"] for x in hits] == r["gold_record_ids"] and {"day": int(d2), "time": t2, "title": r["gold_answers"][0]} in hits[0]["stops"]


check("citation: each route clue fits one route and leads to the gold stop", all(route_clue_is_unique(r) for r in CITE if r["kind"] == "route_slot"))


# Solve every "cite all" question again from its wording and records alone, without the builder's code.
COUNTRY = {  # the names used in the questions -> the name used in the records
    "Andorra": "Andorra",
    "Afganistán": "Afghanistan",
    "Afghanistan": "Afghanistan",
    "Afeganistão": "Afghanistan",
    "Albania": "Albania",
    "Albânia": "Albania",
    "Angola": "Angola",
    "Antártida": "Antarctica",
    "Antarctica": "Antarctica",
    "Samoa Americana": "American Samoa",
    "American Samoa": "American Samoa",
    "Argelia": "Algeria",
    "Algeria": "Algeria",
    "Argélia": "Algeria",
}
TONGUE = {"ingl|english": "english", "portugu": "portuguese", "franc|french": "french", "catal": "catalan"}
PLACE = ["colise|coloss", "trevi", "sant.angelo|santo .ngelo", "borghese", "chapelle|santa cap", "orsay", "garnier", "westminster abb|abad.a de westminster",
         "churchill", "cutty sark"]


def solve(r):
    q, records = r["question"], list(rec(r).values())
    named = {en for name, en in COUNTRY.items() if re.search(rf"\b{re.escape(name)}\b", q)}
    spoken = next((v for k, v in TONGUE.items() if re.search(k, q.lower())), None)
    year = int((re.search(r"\b(\d{4})", q) or [0, 0])[1])

    def has_language(x):
        return spoken in re.split(r"[ ,]+", x["broadcast_language"])
    if r["kind"] == "all_artists":
        return {x["record_id"] for x in records if x["country"] in named and int(x["decade"][:4]) <= year}
    if r["kind"] == "all_stations":
        return {x["record_id"] for x in records if has_language(x) and x["country"] not in named}
    if r["kind"] == "artists_via_stations":
        where = {x["country"] for x in records if x["type"] == "radio" and has_language(x)}
        return {x["record_id"] for x in records if x["type"] == "artist" and x["country"] in where and int(x["decade"][:4]) >= year}
    place = next(p for p in PLACE if re.search(p, q.lower()))
    days = int(re.search(r"(\d) (?:d[ií]as|days|dias)", q)[1])
    return {x["record_id"] for x in records if x["duration_days"] >= days and any(re.search(place, s["title"].lower()) for s in x["stops"])}


wrong = [r["item_id"] for r in CITE if r["skill"] == "cite_all" and solve(r) != set(r["gold_record_ids"])]
check("citation: an independent solver reaches the same complete set", not wrong, str(wrong))
if EVIDENCE.exists():
    places = {(s["title"], s["city"]) for s in json.loads((EVIDENCE / "places.json").read_text(encoding="utf-8"))["stops"]}
    check("route: every stop has coordinates in a verified city", all(any(t == s for t, _ in places) for r in ROUTE for s in json.loads(r["stops"])))
check("route: gold matches the declared number of misplaced stops", all(len(r["gold_positions"]) == r["misplaced_count"] == len(r["gold_cities"]) and r["city"] not in r["gold_cities"] for r in ROUTE))

sizes = collections.Counter((r["misplaced_count"], len(json.loads(r["stops"]))) for r in ROUTE)
check("route: number of stops does not reveal the answer", len(sizes) == 6 and max(sizes.values()) - min(sizes.values()) <= 4, str(dict(sizes)))

# --- origin
d = score("living_music_origin", lambda t: {"country_code": find_origin(t)["gold_iso2"]})
check("origin: oracle scores 1.0", d["score"] == 1)
check("a perfect score still carries an interval", 0.01 < d["ci95"] < 0.03, str(d["ci95"]))
d = score("living_music_origin", lambda t: {"country_code": "UNKNOWN"})
check("origin: always UNKNOWN scores 0 as abstention", d["score"] == 0 and d["outcomes"] == {"abstained": 1.0})
top = collections.Counter(r["gold_iso2"] for r in ORIGIN).most_common(1)[0]
d = score("living_music_origin", lambda t: {"country_code": top[0]})
check("origin: constant guess stays near zero", d["score"] < 0.03, str(d["score"]))
d = score("living_music_origin", lambda t: "I think it is Spain")
check("origin: prose is a format failure, not a crash", d["outcomes"] == {"invalid_format": 1.0})



def broken_client(text):
    Shape = pydantic.create_model("Shape", country_code=(str, ...))
    return Shape.model_validate_json("not json")


d = score("living_music_origin", broken_client)
check("origin: a format error raised by the client library also counts as format, not as a crash", d["outcomes"] == {"invalid_format": 1.0})

# --- citation
d = score("cultural_source_citation", lambda t: cite(find_cite(t)))
check("citation: oracle scores 1.0", d["score"] == 1, str(d["outcomes"]))
d = score("cultural_source_citation", lambda t: cite(find_cite(t), source_urls=["https://spacejourney.app"]))
check("citation: a generic URL earns nothing", d["outcomes"].get("right_records_wrong_url") == round(1 - share("decline"), 4), str(d["outcomes"]))
d = score("cultural_source_citation", lambda t: cite(find_cite(t), record_ids=find_cite(t)["gold_record_ids"][:1]))
check("citation: citing part of the evidence is caught", d["outcomes"].get("missing_records") == share("cite_all"), str(d["outcomes"]))
d = score("cultural_source_citation", lambda t: cite(find_cite(t), record_ids=list(rec(find_cite(t)))))
check("citation: citing everything is caught", d["score"] == share("decline") and "extra_records" in d["outcomes"], str(d["outcomes"]))
d = score("cultural_source_citation", lambda t: {"answerable": False, "answer": "", "record_ids": [], "source_urls": []})
check("citation: always declining earns only the unanswerable share", d["score"] == share("decline"), str(d["score"]))
d = score("cultural_source_citation", lambda t: {"answerable": False} if find_cite(t)["skill"] == "decline" else cite(find_cite(t), answer=None if find_cite(t)["skill"] == "cite_all" else find_cite(t)["gold_answers"][0]))
check("citation: omitted or null empty fields are accepted", d["score"] == 1, str(d["outcomes"]))
d = score("cultural_source_citation", lambda t: cite(find_cite(t), answerable=True))
check("citation: inventing on unanswerable questions is caught", d["outcomes"].get("invented_answer") == share("decline"))

# --- route
check("route: oracle scores 1.0", score("heritage_route_integrity", lambda t: {"misplaced_stops": find_route(t)["gold_positions"]})["score"] == 1)
d = score("heritage_route_integrity", lambda t: {"misplaced_stops": []})
check("route: approving everything earns only the sound routes", d["score"] == round(sum(not r["misplaced_count"] for r in ROUTE) / len(ROUTE), 4), str(d["score"]))
d = score("heritage_route_integrity", lambda t: {"misplaced_stops": find_route(t)["gold_positions"][:1]})
check("route: finding one of two is not enough", d["by"]["misplaced_count"]["2"]["score"] == 0)
check("SDK wrote Kaggle run files for the three tasks", len(list(pathlib.Path().glob("*.run.json"))) >= 3)

os.chdir(ROOT)
work.cleanup()
print(f"\n{len(failures)} failures")
sys.exit(bool(failures))
