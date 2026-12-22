"""Step 1b - Corroborate with MusicBrainz (CC0) the artists that Wikidata does not know.

These are the least documented artists of the catalog, so they are the most
informative items. One request per second, eight names per request. Each match is
then looked up in Wikidata by its MusicBrainz ID and by fuzzy search, in case it is
there under another spelling: only artists with no entry of their own stay in.

Updates build/evidence/artists.json in place (status "confirmed_musicbrainz").
"""
import importlib.util
import json
import pathlib
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
PATH = pathlib.Path(__file__).resolve().parent / "evidence" / "artists.json"
UA = "cultural-grounding-benchmark-builder/0.1"


def norm(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def plain(name):  # "Fiji (George Veikoso)" -> "Fiji"
    return re.sub(r"\s*\(.*?\)", "", name).strip()


def search(names):
    query = " OR ".join('artist:"' + re.sub(r'(["\\])', r"\\\1", n) + '"' for n in names)
    url = "https://musicbrainz.org/ws/2/artist/?" + urllib.parse.urlencode({"query": query, "fmt": "json", "limit": 100})
    for n in range(40):  # the public server is often busy and asks to retry after one second
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=30).read())["artists"]
        except Exception as exc:
            if n == 39 or getattr(exc, "code", 503) != 503:
                raise RuntimeError(f"MusicBrainz failed: {exc}") from exc
            time.sleep(2)


data = json.loads(PATH.read_text(encoding="utf-8"))
todo = [a for a in data["artists"] if a["status"] == "not_found"]
names = sorted({plain(a["name"]) for a in todo if len(norm(plain(a["name"]))) >= 3})
CACHE = PATH.with_name("musicbrainz_cache.json")  # resume here if the service is busy
cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
hits = {}
done = {n for key in cache for n in key.split("|")}
names = [n for n in names if n not in done]
for i in range(0, len(names), 8):
    group = names[i:i + 8]
    key = "|".join(group)
    if key not in cache:
        start = time.time()
        cache[key] = [[m["id"], m.get("country"), sorted({m["name"], *(x["name"] for x in m.get("aliases", []))})] for m in search(group)]
        CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        time.sleep(max(0, 1.3 - (time.time() - start)))
for matches in cache.values():
    for mbid, country, labels in matches:
        for label in labels:
            hits.setdefault(norm(label), {})[mbid] = country

tally = {}
for a in todo:
    found = hits.get(norm(plain(a["name"])), {})
    located = {k: v for k, v in found.items() if v}
    if not found:
        status = "not_found"
    elif not located:
        status = "found_without_origin"
    elif set(located.values()) == {a["country"]}:
        status = "confirmed_musicbrainz"
    elif a["country"] in located.values():
        status = "ambiguous_name"
    else:
        status = "disagrees_musicbrainz"
    a["status"] = status
    a["musicbrainz"] = [{"mbid": k, "country": v} for k, v in sorted(found.items())][:5]
    tally[status] = tally.get(status, 0) + 1

spec = importlib.util.spec_from_file_location("step1", pathlib.Path(__file__).with_name("01_verify_artists.py"))
step1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step1)
sure = {m["mbid"]: a for a in todo if a["status"] == "confirmed_musicbrainz" for m in a["musicbrainz"] if m["country"]}
linked = step1.sparql("SELECT ?mb ?item ?sl WHERE { VALUES ?mb { %s } ?item wdt:P434 ?mb ; wikibase:sitelinks ?sl }"
                      % " ".join(json.dumps(m) for m in sure))
qids = {r["item"]["value"].rsplit("/", 1)[1]: (sure[r["mb"]["value"]], int(r["sl"]["value"])) for r in linked}
origin = {}
for qid, prop, iso in step1.origins(sorted(qids)) if qids else []:
    origin.setdefault(qid, {}).setdefault(prop, set()).add(iso)
for qid, (a, links) in qids.items():
    o = {p: sorted(origin.get(qid, {}).get(p, [])) for p in ("nationality", "birth_or_formation")}
    a["candidates"].append({"qid": qid, "sitelinks": links, **o})
    if (o["nationality"] or o["birth_or_formation"]) and a["country"] not in o["nationality"] + o["birth_or_formation"]:
        a["status"] = "disagrees"
print(len(qids), "of", len(sure), "MusicBrainz matches are in Wikidata under another spelling")
alone = {plain(a["name"]): a for a in todo if a["status"] == "confirmed_musicbrainz" and not a["candidates"]}
fuzzy = step1.sparql("""SELECT DISTINCT ?name WHERE { VALUES ?name { %s }
  SERVICE wikibase:mwapi { bd:serviceParam wikibase:endpoint "www.wikidata.org"; wikibase:api "EntitySearch";
    mwapi:search ?name; mwapi:language "en". ?item wikibase:apiOutputItem mwapi:item. }
  { VALUES ?k { %s } ?item wdt:P106/wdt:P279* ?k } UNION { ?item wdt:P31/wdt:P279* wd:Q2088357 } }"""
                     % (" ".join(json.dumps(n, ensure_ascii=False) for n in alone), step1.PERSON))
for r in fuzzy:
    alone[r["name"]["value"]]["status"] = "ambiguous_name"
print("possible namesakes in Wikidata, left out:", [r["name"]["value"] for r in fuzzy])
data["musicbrainz_tally"] = tally
PATH.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(todo), "artists unknown to Wikidata ->", tally)
print([(a["name"], a["country"]) for a in todo if a["status"] == "confirmed_musicbrainz"][:25])
