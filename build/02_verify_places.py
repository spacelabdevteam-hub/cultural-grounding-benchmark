"""Step 2 - Corroborate itinerary stops against Wikidata coordinates (CC0).

Each entry maps a distinctive fragment of a published stop title to the place it
names. The place only becomes gold if Wikidata puts it within 60 km of the city
the itinerary claims.

Output: build/evidence/places.json
"""
import concurrent.futures as cf
import json
import math
import pathlib
import sys
import time
import urllib.parse
import urllib.request

from places_map import PLACES

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parents[1]
ITIN = ROOT.parents[1] / "docs" / "kaggle-sensory-earth" / "sensory_public_itineraries.jsonl"
OUT = ROOT / "build" / "evidence" / "places.json"
UA = "cultural-grounding-benchmark-builder/0.1"
MAX_KM = 60
LANGS = ["en", "mul", "es", "fr", "it", "pt", "de"]

CITY = {
    "Rome": (41.9028, 12.4964), "Paris": (48.8566, 2.3522), "Mexico City": (19.4326, -99.1332),
    "Bogotá": (4.7110, -74.0721), "Kyoto": (35.0116, 135.7681), "London": (51.5074, -0.1278),
    "Amsterdam": (52.3676, 4.9041), "Vienna": (48.2082, 16.3738), "Lisbon": (38.7223, -9.1393),
    "Venice": (45.4408, 12.3155), "Moscow": (55.7558, 37.6173), "Dortmund": (51.5136, 7.4653),
    "Buenos Aires": (-34.6037, -58.3816),
}


def sparql(query):
    body = urllib.parse.urlencode({"query": query, "format": "json"}).encode()
    for n in range(4):
        try:
            req = urllib.request.Request("https://query.wikidata.org/sparql", data=body,
                                         headers={"User-Agent": UA, "Accept": "application/sparql-results+json"})
            return json.loads(urllib.request.urlopen(req, timeout=58).read())["results"]["bindings"]
        except Exception as exc:
            if n == 3:
                raise RuntimeError(f"Wikidata query failed: {exc}") from exc
            time.sleep(5 * (n + 1))


def km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 12742 * math.asin(math.sqrt(h))


def locate(entries):
    """Exact-label lookup in one grouped query; keep the best-known match near the city."""
    names = sorted({term for _, term in entries})
    values = " ".join(f"{json.dumps(n, ensure_ascii=False)}@{l}" for n in names for l in LANGS)
    rows = sparql(f"""SELECT DISTINCT ?name ?item ?sl ?c WHERE {{
      VALUES ?name {{ {values} }}
      ?item rdfs:label|skos:altLabel ?name ; wdt:P625 ?c ; wikibase:sitelinks ?sl . }}""")
    best = {}
    for r in rows:
        lon, lat = map(float, r["c"]["value"][6:-1].split())
        for entry in entries:
            if entry[1] != r["name"]["value"]:
                continue
            d, sl = km(CITY[entry[0]], (lat, lon)), int(r["sl"]["value"])
            if d <= MAX_KM and sl > best.get(entry, {"sitelinks": -1})["sitelinks"]:
                best[entry] = {"qid": r["item"]["value"].rsplit("/", 1)[1], "label": entry[1],
                               "km_from_city": round(d, 1), "sitelinks": sl}
    return {e: best.get(e) for e in entries}


def main():
    entries = sorted(set(PLACES.values()))
    located = {}
    with cf.ThreadPoolExecutor(2) as ex:
        for part in ex.map(locate, [entries[::2], entries[1::2]]):
            located.update(part)
    for entry, hit in located.items():
        print("ok " if hit else "NO ", entry, hit or "")

    stops, skipped = {}, set()
    for line in ITIN.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["is_multi_destination"] or r["primary_destination"] not in CITY:
            continue
        for d in r["days"]:
            for s in d["stops"]:
                title = s["title"].strip()
                keys = [k for k in PLACES if k in title.lower().replace("’", "'")]
                cities = {PLACES[k][0] for k in keys}
                if "\ufffd" in title or not keys or cities != {r["primary_destination"]}:
                    skipped.add(title)
                    continue
                hit = located[PLACES[keys[0]]]
                if hit:
                    stops[(title, r["language"])] = {"title": title, "language": r["language"],
                                                     "city": r["primary_destination"], **hit}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"retrieved": time.strftime("%Y-%m-%d"), "source": "Wikidata (CC0)", "max_km": MAX_KM,
                               "stops": sorted(stops.values(), key=lambda s: (s["city"], s["title"], s["language"]))},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    tally = {}
    for s in stops.values():
        tally.setdefault(s["language"], {}).setdefault(s["city"], 0)
        tally[s["language"]][s["city"]] += 1
    print(len(stops), "verified stop titles;", len(skipped), "not used\n", tally)


main()
