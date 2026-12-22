"""Step 1 - Corroborate the Sensory Earth artist catalog against Wikidata (CC0).

An artist becomes benchmark gold only when an independent source agrees with the
catalog. Everything else is written to a review list, never silently dropped.

Output: build/evidence/artists.json
"""
import concurrent.futures as cf
import json
import pathlib
import re
import sys
import time
import urllib.parse
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
CATALOG = PROJECT / "sensory-globe-standalone" / "assets" / "data" / "iconic_artists.json"
OUT = ROOT / "build" / "evidence" / "artists.json"
UA = "cultural-grounding-benchmark-builder/0.1"
LANGS = ["en", "mul", "es", "fr", "pt", "de"]
# musician, musical ensemble, composer, disc jockey, singer, rapper, record producer
PERSON = "wd:Q639669 wd:Q36834 wd:Q130857 wd:Q177220 wd:Q2252262 wd:Q183945"


def sparql(query, tries=4):
    body = urllib.parse.urlencode({"query": query, "format": "json"}).encode()
    for n in range(tries):
        try:
            req = urllib.request.Request(
                "https://query.wikidata.org/sparql", data=body,
                headers={"User-Agent": UA, "Accept": "application/sparql-results+json"})
            return json.loads(urllib.request.urlopen(req, timeout=58).read())["results"]["bindings"]
        except Exception as exc:  # throttling or timeout: back off, then surface it
            if n == tries - 1:
                raise RuntimeError(f"Wikidata query failed: {exc}") from exc
            time.sleep(3 * (n + 1))


def chunks(seq, size):
    return [seq[i:i + size] for i in range(0, len(seq), size)]


def candidates(names):
    values = " ".join(f"{json.dumps(n, ensure_ascii=False)}@{l}" for n in names for l in LANGS)
    rows = sparql(f"""SELECT DISTINCT ?name ?item ?sl WHERE {{
      VALUES ?name {{ {values} }}
      ?item rdfs:label|skos:altLabel ?name ; wikibase:sitelinks ?sl .
      {{ VALUES ?k {{ {PERSON} }} ?item wdt:P106/wdt:P279* ?k }}
      UNION {{ ?item wdt:P31/wdt:P279* wd:Q2088357 }} }}""")
    return [(r["name"]["value"], r["item"]["value"].rsplit("/", 1)[1], int(r["sl"]["value"])) for r in rows]


def origins(qids):
    values = " ".join("wd:" + q for q in qids)
    rows = sparql(f"""SELECT DISTINCT ?item ?p ?iso WHERE {{
      VALUES ?item {{ {values} }}
      {{ ?item wdt:P27/wdt:P297 ?iso BIND("nationality" AS ?p) }}
      UNION {{ ?item wdt:P495/wdt:P297 ?iso BIND("nationality" AS ?p) }}
      UNION {{ ?item (wdt:P19|wdt:P740)/wdt:P131*/wdt:P297 ?iso BIND("birth_or_formation" AS ?p) }}
      UNION {{ ?item (wdt:P19|wdt:P740)/wdt:P17/wdt:P297 ?iso BIND("birth_or_formation" AS ?p) }} }}""")
    return [(r["item"]["value"].rsplit("/", 1)[1], r["p"]["value"], r["iso"]["value"]) for r in rows]


def plain(name):  # "Fiji (George Veikoso)" -> "Fiji"
    return re.sub(r"\s*\(.*?\)", "", name).strip()


def main():
    artists = json.loads(CATALOG.read_text(encoding="utf-8"))["artists"]
    names = sorted({n for a in artists for n in (a["name"].strip(), plain(a["name"])) if n})
    found, origin = {}, {}
    with cf.ThreadPoolExecutor(5) as ex:  # Wikidata allows 5 parallel queries per client
        for rows in ex.map(candidates, chunks(names, 40)):
            for name, qid, sl in rows:
                found.setdefault(name, {})[qid] = sl
        qids = sorted({q for c in found.values() for q in c})
        for rows in ex.map(origins, chunks(qids, 120)):
            for qid, prop, iso in rows:
                origin.setdefault(qid, {}).setdefault(prop, set()).add(iso)

    out, tally = [], {}
    for a in artists:
        gold = a["country"].upper()
        cands = []
        for qid, sl in (found.get(a["name"].strip()) or found.get(plain(a["name"])) or {}).items():
            o = origin.get(qid, {})
            cands.append({"qid": qid, "sitelinks": sl,
                          "nationality": sorted(o.get("nationality", [])),
                          "birth_or_formation": sorted(o.get("birth_or_formation", []))})
        located = [c for c in cands if c["nationality"] or c["birth_or_formation"]]
        agree = [c for c in located if gold in c["nationality"] + c["birth_or_formation"]]
        if not cands:
            status = "not_found"
        elif not located:
            status = "found_without_origin"
        elif not agree:
            status = "disagrees"
        elif len(agree) < len(located):
            status = "ambiguous_name"
        else:
            status = "confirmed"
        tally[status] = tally.get(status, 0) + 1
        out.append({"id": a["id"], "name": a["name"].strip(), "country": gold, "status": status,
                    "candidates": sorted(cands, key=lambda c: -c["sitelinks"])[:6]})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"retrieved": time.strftime("%Y-%m-%d"), "source": "Wikidata (CC0)",
                               "tally": tally, "artists": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(artists), "artists", tally)


if __name__ == "__main__":
    main()
