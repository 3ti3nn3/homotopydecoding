"""
Downloads parity check matrices of quantum Tanner codes from
https://aleverrier.github.io/qtanner-search/best_codes/ into qtanner_data/.

Run once (not at import time), e.g.
    python -m homotopydecoding.code.qtanner_fetch --track 633 --n-min 288 --n-max 288

Whole-release alternative (no filtering, files need moving into qtanner_data/<track>/):
    gh release download best-codes-matrices-633 -R aleverrier/qtanner-search -p '633__*.mtx'
"""
import argparse
import csv
import json
import ssl
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# local folder, index columns and remote locations of the database
DATA_DIR = Path(__file__).parent / "qtanner_data"
INDEX_FIELDS = ["code_id", "track", "group", "n", "k", "d_ub"]
SITE = "https://aleverrier.github.io/qtanner-search"
RELEASES = "https://github.com/aleverrier/qtanner-search/releases/download"
# track -> (data.json url, release tag)
TRACKS = {
    "633": (f"{SITE}/best_codes/data.json", "best-codes-matrices-633"),
    "844": (f"{SITE}/best_codes_844/data.json", "best-codes-matrices-844"),
    "212": (f"{SITE}/best_codes_212/data.json", "best-codes-matrices-212"),
}


# downloading single files
def _ssl_context():
    """
    An SSL context with CA certificates, since python.org builds on macOS ship without them.

    RETURN
        context (ssl.SSLContext): from certifi if installed, otherwise from the system bundle
    """
    # python.org builds on macOS ship without CA certificates: prefer certifi, then the system bundle
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        systemBundle = Path("/etc/ssl/cert.pem")
        return ssl.create_default_context(cafile=systemBundle if systemBundle.exists() else None)


# shared by all downloads, needs _ssl_context above
_CONTEXT = _ssl_context()


def _download(url, path):
    """
    Downloads url to path, printing the HTTP error code instead of raising.

    PARAMETERS
        url (str): the file to download
        path (Path): where to write it
    RETURN
        ok (bool): True if the download succeeded
    """
    try:
        with urllib.request.urlopen(url, context=_CONTEXT) as resp:
            path.write_bytes(resp.read())
        return True
    except urllib.error.HTTPError as e:
        print(f"  {e.code} for {url}")
        return False


# downloading a filtered set of codes
def fetch(track="633", n_min=None, n_max=None, k=None, min_d=None, group=None, limit=None, workers=8):
    """
    Downloads Hx and Hz of all codes of a track matching the filters into qtanner_data/<track>/ and updates
    qtanner_data/index.csv. Files already present are skipped.

    PARAMETERS
        track (str): local code of the database, key of TRACKS
        n_min (int | None): minimal number of qubits
        n_max (int | None): maximal number of qubits
        k (int | None): number of logical qubits
        min_d (int | None): minimal distance upper bound
        group (str | None): substring of the group the code is built from
        limit (int | None): at most this many codes
        workers (int): number of parallel downloads
    RETURN
        codeIds (list[str]): the codes for which both matrices are available
    """
    dataUrl, tag = TRACKS[track]
    with urllib.request.urlopen(dataUrl, context=_CONTEXT) as resp:
        codes = json.load(resp)["codes"]

    def keep(c):
        """ Whether code c passes all filters. """
        return ((n_min is None or c["n"] >= n_min) and (n_max is None or c["n"] <= n_max)
                and (k is None or c["k"] == k) and (min_d is None or c["d_ub"] >= min_d)
                and (group is None or group in c["group"]))
    codes = [c for c in codes if keep(c)][:limit]

    outDir = DATA_DIR / track
    outDir.mkdir(parents=True, exist_ok=True)

    def get(c):
        """ Downloads the missing matrices of code c, True if both are available. """
        ok = True
        for kind in ("Hx", "Hz"):
            name = f"{track}__{c['code_id']}__{kind}.mtx"
            path = outDir / f"{c['code_id']}__{kind}.mtx"
            if not path.exists():
                ok &= _download(f"{RELEASES}/{tag}/{name}", path)
        return ok

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(get, codes))
    good = [c for c, ok in zip(codes, results) if ok]

    indexPath = DATA_DIR / "index.csv"
    rows = {}
    if indexPath.exists():
        with open(indexPath, newline="") as f:
            rows = {(r["track"], r["code_id"]): r for r in csv.DictReader(f)}
    for c in good:
        rows[(track, c["code_id"])] = dict(code_id=c["code_id"], track=track, group=c["group"],
                                           n=c["n"], k=c["k"], d_ub=c["d_ub"])
    with open(indexPath, "w", newline="") as f:
        writer = csv.DictWriter(f, INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda r: (r["track"], int(r["n"]), int(r["k"]))))

    print(f"{len(good)}/{len(codes)} codes fetched into {outDir}")
    return [c["code_id"] for c in good]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", default="633", choices=list(TRACKS))
    p.add_argument("--n-min", type=int)
    p.add_argument("--n-max", type=int)
    p.add_argument("--k", type=int)
    p.add_argument("--min-d", type=int)
    p.add_argument("--group")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    fetch(a.track, a.n_min, a.n_max, a.k, a.min_d, a.group, a.limit)
