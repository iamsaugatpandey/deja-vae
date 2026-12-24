"""E6: false alarms on photographs from recent phones (2023-2026 models), from Wikimedia Commons.

Addresses the age of VISION (2012-2016 devices). Sampling, fixed before any detector sees the images:
  * 20 recent phone models (four brands) via Commons' automatic "Taken with <model>" categories;
  * per model, files in random order (seed 0); keep a file only if
      - it is a JPEG with an open licence (CC0, public domain, CC BY, CC BY-SA),
      - EXIF Make/Model are present and DateTimeOriginal is 2023 or later,
      - EXIF Software is absent or a camera/firmware string (no editing software: Photoshop, Lightroom, GIMP, ...),
      - it has 8-50 megapixels (no downscaled copies; skips 200 MP modes);
  * at most 4 files per uploader per model, 40 files per model.
Files are downloaded as stored on Commons (the uploaded original, not a thumbnail).
    anchor/bin/python -I e6_commons.py select    -> ~/anchor_data/ext/commons_phones/selection.csv
    anchor/bin/python -I e6_commons.py download  -> ~/anchor_data/ext/commons_phones/img/*.jpg
    anchor/bin/python -I e6_commons.py manifest  -> runs/e6/manifest.csv, runs/e6/idx_all.npy
"""
import csv, json, os, random, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = Path.home() / "anchor_data" / "ext" / "commons_phones"
API = "https://commons.wikimedia.org/w/api.php"
# Wikimedia's User-Agent policy asks for contact information: set COMMONS_CONTACT to your e-mail address before running.
UA = f"deja-vae-research/1.0 (https://github.com/iamsaugatpandey/deja-vae; {os.environ.get('COMMONS_CONTACT', 'no contact given')}) python-urllib"
MODELS = [
    "Taken with iPhone 15", "Taken with iPhone 15 Pro", "Taken with iPhone 15 Pro Max", "Taken with iPhone 16",
    "Taken with iPhone 16 Pro", "Taken with iPhone 16 Pro Max", "Taken with iPhone 17 Pro", "Taken with iPhone 17 Pro Max",
    "Taken with Samsung Galaxy S23", "Taken with Samsung Galaxy S23 Ultra", "Taken with Samsung Galaxy S24",
    "Taken with Samsung Galaxy S24 Ultra", "Taken with Samsung Galaxy S25 Ultra", "Taken with Samsung Galaxy S26 Ultra",
    "Taken with Google Pixel 8 Pro", "Taken with Google Pixel 9", "Taken with Google Pixel 9 Pro",
    "Taken with Google Pixel 10 Pro", "Taken with Xiaomi 14 Ultra", "Taken with Xiaomi 15 Ultra",
]
PER_MODEL, PER_USER = 40, 4
EDITORS = re.compile(r"photoshop|lightroom|gimp|snapseed|darktable|affinity|luminar|dxo|picasa|photoscape|capture one|"
                     r"adobe|paint|pixelmator|acdsee|rawtherapee|photos? editor|vsco|picsart|faceapp|topaz|meitu|polarr|"
                     r"windows photo|imagemagick|irfanview|digikam|on1|canva|lens|remini", re.I)
LICENCES = re.compile(r"^(cc0|public domain|pd|cc by(-sa)? \d\.\d|cc by(-sa)?)", re.I)


def get(params, tries=6):
    params = dict(params, format="json", maxlag=5)
    url = API + "?" + urllib.parse.urlencode(params)
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                d = json.loads(r.read())
            if "error" in d and d["error"].get("code") == "maxlag":
                time.sleep(10); continue
            return d
        except Exception:
            time.sleep(5 * (k + 1))
    raise RuntimeError("API failed: " + url)


def members(cat):
    out, cont = [], {}
    while True:
        d = get(dict(action="query", list="categorymembers", cmtitle="Category:" + cat, cmtype="file", cmlimit=500, **cont))
        out += [m["title"] for m in d["query"]["categorymembers"]]
        if "continue" not in d:
            return out
        cont = {"cmcontinue": d["continue"]["cmcontinue"]}; time.sleep(1)


def meta(md, key):
    for m in md or []:
        if m.get("name") == key:
            return str(m.get("value"))
    return ""


def check(ii):
    """Return (ok, reason, fields)."""
    if ii.get("mime") != "image/jpeg":
        return False, "not jpeg", {}
    md = ii.get("metadata") or []
    make, model, dto, sw = meta(md, "Make"), meta(md, "Model"), meta(md, "DateTimeOriginal"), meta(md, "Software")
    lic = (ii.get("extmetadata") or {}).get("LicenseShortName", {}).get("value", "")
    mp = ii.get("width", 0) * ii.get("height", 0) / 1e6
    if not LICENCES.match(lic.strip()):
        return False, "licence", {}
    if not make or not model:
        return False, "no exif", {}
    y = re.match(r"(\d{4})", dto)
    if not y or int(y.group(1)) < 2023:
        return False, "date", {}
    if sw and EDITORS.search(sw):
        return False, "edited", {}
    if not 8 <= mp <= 50:
        return False, "size", {}
    return True, "", dict(make=make, model=model, datetime=dto, software=sw, licence=lic, mp=round(mp, 1),
                          width=ii["width"], height=ii["height"], user=ii.get("user", ""), sha1=ii.get("sha1", ""),
                          url=ii["url"], descriptionurl=ii.get("descriptionurl", ""))


def select():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, log = [], {}
    for cat in MODELS:
        titles = members(cat); random.Random(0).shuffle(titles)
        kept, users, why = [], {}, {}
        for b in range(0, len(titles), 50):
            if len(kept) >= PER_MODEL:
                break
            d = get(dict(action="query", prop="imageinfo", titles="|".join(titles[b:b + 50]),
                         iiprop="url|size|mime|metadata|extmetadata|user|sha1", iiextmetadatafilter="LicenseShortName"))
            pages = sorted(d["query"]["pages"].values(), key=lambda p: titles.index(p["title"]) if p["title"] in titles else 0)
            for p in pages:
                if len(kept) >= PER_MODEL or "imageinfo" not in p:
                    continue
                ok, reason, f = check(p["imageinfo"][0])
                if not ok:
                    why[reason] = why.get(reason, 0) + 1; continue
                if users.get(f["user"], 0) >= PER_USER:
                    why["uploader cap"] = why.get("uploader cap", 0) + 1; continue
                users[f["user"]] = users.get(f["user"], 0) + 1
                kept.append(dict(device=cat.replace("Taken with ", ""), title=p["title"], **f))
            time.sleep(1)
        rows += kept; log[cat] = dict(members=len(titles), kept=len(kept), uploaders=len(users), rejected=why)
        print(cat, log[cat], flush=True)
    with open(OUT / "selection.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(log, open(OUT / "selection_log.json", "w"), indent=1)
    print(len(rows), "files selected")


def download(pause=5.0):
    """Sequential, polite download: one file at a time, a pause between files, and on HTTP 429 the server's Retry-After
    (or an increasing wait, up to 15 minutes) is honoured. Files already present with the right SHA-1 are skipped."""
    import hashlib, urllib.error
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(OUT / "selection.csv")))
    missing = []
    for i, r in enumerate(rows):
        p = OUT / "img" / f"{i:04d}.jpg"
        if p.exists() and hashlib.sha1(p.read_bytes()).hexdigest() == r["sha1"]:
            continue
        wait, ok = 60, False
        for k in range(8):
            try:
                with urllib.request.urlopen(urllib.request.Request(r["url"], headers={"User-Agent": UA}), timeout=120) as f:
                    b = f.read()
                if hashlib.sha1(b).hexdigest() != r["sha1"]:
                    raise ValueError("sha1 mismatch")
                p.write_bytes(b); ok = True; break
            except urllib.error.HTTPError as e:
                ra = e.headers.get("Retry-After") if e.headers else None
                w = int(ra) if ra and ra.isdigit() else wait
                print(f"file {i}: HTTP {e.code}, waiting {w}s", flush=True); time.sleep(w); wait = min(wait * 2, 900)
            except Exception as e:
                print(f"file {i}: {e}, waiting {wait}s", flush=True); time.sleep(wait); wait = min(wait * 2, 900)
        if not ok:
            missing.append(i)
        if i % 25 == 0:
            print(i, "/", len(rows), flush=True)
        time.sleep(pause)
    print("download done;", len(missing), "files could not be downloaded", missing[:20])


def manifest():
    import numpy as np
    from PIL import Image
    rows = list(csv.DictReader(open(OUT / "selection.csv")))
    out, bad = [], 0
    for i, r in enumerate(rows):
        p = OUT / "img" / f"{i:04d}.jpg"
        try:
            with Image.open(p) as im:
                im.load()
        except Exception:
            bad += 1; continue
        out.append(dict(path=str(p), label=0, split="test", source="commons", device=r["device"], scene=f"c{i:04d}"))
    d = ROOT / "runs" / "e6"; d.mkdir(parents=True, exist_ok=True)
    with open(d / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "label", "split", "source", "device", "scene"]); w.writeheader(); w.writerows(out)
    np.save(d / "idx_all.npy", np.arange(len(out)))
    print(len(out), "rows;", bad, "unreadable")


if __name__ == "__main__":
    {"select": select, "download": download, "manifest": manifest}[sys.argv[1]]()
