"""v3's search-query pools: real search queries for the labels that chats rarely hold. Natural Questions (Google) and
MS MARCO (Bing) give fact lookups; ORCAS (Bing queries with the page clicked) gives navigational queries, which the
other two left out.

Each source's licence or terms were read from the URL in its "terms" on 2026-12-02 (task 3's report quotes them). A
source whose "use" is False is skipped: download fetches nothing for it, sample takes nothing from it, and v3-pools and
MANIFEST.json say so. Without ORCAS, Navigational comes from synthetic chats only.

Every file is pinned: a Hub revision, or a URL and the file's sha256. The files are read as data (Parquet and TSV), and
nothing in them runs.
"""

import gzip
import hashlib
import random
from pathlib import Path
from typing import Iterable, Iterator, Sequence
from urllib.parse import urlsplit
from urllib.request import urlopen

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from chatcls import store
from chatcls.items import Item, Turn

# In the order a query repeated across sources is kept from: the first that has it.
SOURCES: dict[str, dict] = {
    "nq": {
        "repo": "google-research-datasets/nq_open", "config": "nq_open",
        "revision": "5dd9790a83002ad084ddeb7c420dc716852c6f28",
        "files": ("nq_open/train-00000-of-00001.parquet",),     # the train split: 87,925 questions, 4.5 MB
        "licence": "CC BY-SA 3.0",
        "terms": "https://huggingface.co/datasets/google-research-datasets/nq_open",
        "use": True,
    },
    "msmarco": {
        "repo": "microsoft/ms_marco", "config": "v2.1",
        "revision": "a47ee7aae8d7d466ba15f9f0bfac3b3681087b3a",
        # The train split: 808,731 queries in 7 files, 1.7 GB.
        "files": tuple(f"v2.1/train-{k:05d}-of-00007.parquet" for k in range(7)),
        "licence": "MS MARCO terms and conditions: non-commercial research purposes only, no licence granted",
        "terms": "https://microsoft.github.io/msmarco/",
        "use": True,
    },
    "orcas": {
        "url": "https://msmarco-gkbqakfehxgtezgg.b01.azurefd.net/msmarcoranking/orcas.tsv.gz",
        # 329,653,181 bytes, 18,823,602 rows; its md5 is the one the ORCAS page lists, 4b9350bf997c5c0eaa562be81c796981.
        "sha256": "b0345e7b61e410b0727a1f58ec5bfcded6f97fb8f1d59ead7b2e74b0fb3f30ba",
        "files": ("orcas.tsv.gz",),
        "licence": "MS MARCO and ORCAS terms and conditions: non-commercial research purposes only, no licence granted",
        "terms": "https://microsoft.github.io/msmarco/ORCAS",
        "use": True,
    },
}
SIZES = {"nq": 3000, "msmarco": 3000, "orcas": 4000}
MSMARCO_TYPES = ("description", "numeric", "entity", "location", "person")
TEST_SHARE = 0.2
SEED = 20261202

PLATFORM = "search"
_TIMEOUT = 60    # seconds a read of the ORCAS download may wait


def normalize(query: str) -> str:
    """query lowercased, each whitespace run made one space, and none at the ends."""
    return " ".join(query.lower().split())


def navigational(query: str, url: str) -> bool:
    """Whether the query names the host it clicked: a label of the url's host, other than the last and other than www,
    with at least 3 characters, is in the query lowercased with its spaces removed. "chase login" on www.chase.com is;
    "how to tie a tie" on www.wikihow.com is not."""
    return _named_host(query, url) is not None


def _named_host(query: str, url: str) -> str | None:
    """The url's host if the query names it (navigational), else None. A url with no host names none."""
    try:
        host = urlsplit(url).hostname    # lowercased
    except ValueError:                   # a broken [IPv6] host, which urlsplit refuses
        return None
    if not host:
        return None
    squeezed = normalize(query).replace(" ", "")
    labels = host.split(".")[:-1]
    return host if any(len(label) >= 3 and label != "www" and label in squeezed for label in labels) else None


def read_nq(paths: Sequence[Path]) -> Iterator[str]:
    """The questions of Natural Questions' (nq_open) Parquet files, file by file in the order given."""
    for path in paths:
        for (question,) in _columns(path, ("question",)):
            yield question


def read_msmarco(paths: Sequence[Path]) -> Iterator[tuple[str, str]]:
    """(query, query_type lowercased) for each row of MS MARCO's Parquet files. Raises ValueError for a type outside
    MSMARCO_TYPES."""
    for path in paths:
        for n, (query, query_type) in enumerate(_columns(path, ("query", "query_type")), 1):
            if query_type.lower() not in MSMARCO_TYPES:
                raise ValueError(f"{Path(path).name} row {n}: query_type {query_type!r} is not one of "
                                 f"{', '.join(MSMARCO_TYPES)}")
            yield query, query_type.lower()


def _columns(path: Path, columns: Sequence[str]) -> Iterator[tuple[str, ...]]:
    """The columns' values, row by row. Raises ValueError for a file without one of them, or a value not a string."""
    names = pq.read_schema(path).names
    missing = [column for column in columns if column not in names]
    if missing:
        raise ValueError(f"{Path(path).name} has no {', '.join(missing)} column (it has {', '.join(names)})")
    table = pq.read_table(path, columns=list(columns))
    for n, values in enumerate(zip(*(table.column(column).to_pylist() for column in columns)), 1):
        wrong = [f"{column} is {value!r}" for column, value in zip(columns, values) if not isinstance(value, str)]
        if wrong:
            raise ValueError(f"{Path(path).name} row {n}: {'; '.join(wrong)}, not a string")
        yield values


def read_orcas(path: Path) -> Iterator[tuple[str, str]]:
    """(query, url) for each row of ORCAS's TSV, gzipped when its name ends in .gz. A row is query id, query,
    document id and url; the real file ends each line with \\r\\n. Raises ValueError for a row of another column count."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    # newline="\n": a line ends only at \n, so a stray \r inside a row cannot split it.
    with opener(path, "rt", encoding="utf-8", newline="\n") as f:
        for n, line in enumerate(f, 1):
            fields = line.removesuffix("\n").removesuffix("\r").split("\t")
            if len(fields) != 4:
                raise ValueError(f"{path.name} line {n}: {len(fields)} columns, not ORCAS's 4 "
                                 "(query id, query, document id, url)")
            yield fields[1], fields[3]


def candidates(nq: Iterable[str] | None, msmarco: Iterable[tuple[str, str]] | None,
               orcas: Iterable[tuple[str, str]] | None) -> dict[str, dict[str, tuple[str, dict | None]]]:
    """Each source in use's candidate queries, by normalized query: (the query as first written, its meta).

    Natural Questions' are its questions; MS MARCO's, its queries with their query_type; ORCAS's, the queries of its
    navigational rows with the clicked host. A query belongs to the first source in SOURCES' order that has it, and is
    no candidate of a later one; within a source it counts once, as first written. A query that normalizes to nothing
    is no candidate. The rows of a source whose use is False are not read (pass None). Raises ValueError for a source in
    use with no rows given, a query that is not a string, or an MS MARCO type outside MSMARCO_TYPES.
    """
    given = {"nq": nq, "msmarco": msmarco, "orcas": orcas}
    found: dict[str, dict[str, tuple[str, dict | None]]] = {}
    taken: set[str] = set()
    for name, source in SOURCES.items():
        if not source["use"]:
            continue
        if given[name] is None:
            raise ValueError(f"{name} is in use, but no rows were given for it")
        queries: dict[str, tuple[str, dict | None]] = {}
        for query, meta in _with_meta(name, given[name]):
            if not isinstance(query, str):
                raise ValueError(f"{name}: a query is {query!r}, not a string")
            key = normalize(query)
            if key and key not in taken and key not in queries:
                queries[key] = (query, meta)
        found[name] = queries
        # Natural Questions and MS MARCO make every row a candidate, so these are all the queries they have.
        taken |= queries.keys()
    return found


def _with_meta(name: str, rows: Iterable) -> Iterator[tuple[str, dict | None]]:
    if name == "nq":
        for question in rows:
            yield question, None
    elif name == "msmarco":
        for query, query_type in rows:
            kind = query_type.lower()
            if kind not in MSMARCO_TYPES:
                raise ValueError(f"msmarco: query_type {query_type!r} is not one of {', '.join(MSMARCO_TYPES)}")
            yield query, {"query_type": kind}
    else:
        for query, url in rows:
            host = _named_host(query, url)
            if host is not None:
                yield query, {"host": host}


def draw(found: dict[str, dict[str, tuple[str, dict | None]]], *, seed: int = SEED,
         sizes: dict = SIZES) -> list[Item]:
    """sizes[source] of each source's candidates, uniformly: random.Random(f"{seed}:{source}") samples the sorted
    normalized queries, so the draw does not depend on the rows' order. MS MARCO's size goes in five equal parts, one
    per query_type. Raises ValueError for a source with no size, a size that does not split in five (MS MARCO), or too
    few candidates."""
    items = []
    for name, queries in found.items():
        if name not in sizes:
            raise ValueError(f"no size for {name}")
        rng = random.Random(f"{seed}:{name}")
        if name == "msmarco":
            if sizes[name] % len(MSMARCO_TYPES):
                raise ValueError(f"msmarco's size {sizes[name]} does not split into five equal parts, one per query_type")
            picked = []
            for kind in MSMARCO_TYPES:
                keys = sorted(key for key, (_, meta) in queries.items() if meta["query_type"] == kind)
                picked += _pick(rng, keys, sizes[name] // len(MSMARCO_TYPES), f"msmarco: {len(keys)} {kind} queries")
        else:
            picked = _pick(rng, sorted(queries), sizes[name], f"{name}: {len(queries)} candidates")
        items += [_item(name, *queries[key]) for key in picked]
    return items


def _pick(rng: random.Random, keys: list[str], k: int, what: str) -> list[str]:
    if len(keys) < k:
        raise ValueError(f"{what}, fewer than the {k} the sample needs")
    return rng.sample(keys, k)


def _item(source: str, query: str, meta: dict | None) -> Item:
    digest = hashlib.sha256(normalize(query).encode("utf-8")).hexdigest()[:16]
    return Item(f"{source}-{digest}", source, PLATFORM, (Turn("user", query),), meta=meta)


def sample(nq: Iterable[str] | None, msmarco: Iterable[tuple[str, str]] | None, orcas: Iterable[tuple[str, str]] | None,
           *, seed: int = SEED, sizes: dict = SIZES) -> list[Item]:
    """draw over candidates: each source's sample as one-turn items, id <source>-<first 16 hex digits of the sha256 of
    the normalized query>, platform search, the query as written, meta {"query_type"} (MS MARCO) or {"host"} (ORCAS)."""
    return draw(candidates(nq, msmarco, orcas), seed=seed, sizes=sizes)


def query_of(item: Item) -> str:
    """A search item's normalized query. Raises ValueError for an item that is not one user turn on platform search
    from a source in SOURCES."""
    if item.source not in SOURCES or item.platform != PLATFORM or len(item.turns) != 1 or item.turns[0].role != "user":
        raise ValueError(f"item {item.item_id} is not a search query: one user turn on platform {PLATFORM}, "
                         f"from {', '.join(SOURCES)}")
    return normalize(item.turns[0].text)


def split(items: Sequence[Item]) -> tuple[list[Item], list[Item]]:
    """(test, train), each in the order given. A query goes to test when the first 8 hex digits of
    sha256("v3-search-test:" + its normalized query), over 2^32, are below TEST_SHARE: the query alone decides, so the
    same query always lands on the same side."""
    test: list[Item] = []
    train: list[Item] = []
    for item in items:
        (test if _fraction("v3-search-test:" + query_of(item)) < TEST_SHARE else train).append(item)
    return test, train


def _fraction(key: str) -> float:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / 2 ** 32


def download(dest: Path) -> dict[str, list[Path]]:
    """Each source in use's files, under dest/<source>/, fetched unless they are there. A Hub dataset comes through
    snapshot_download at its pinned revision, its train split's Parquet files only; ORCAS through urllib, kept only if
    it hashes to its pinned sha256. An ORCAS file already there is hashed too.

    Raises FileNotFoundError when a Hub download leaves a file out, and ValueError for an ORCAS file whose sha256 is
    not the pin (a fetched one is not kept).
    """
    dest = Path(dest)
    paths: dict[str, list[Path]] = {}
    for name, source in SOURCES.items():
        if not source["use"]:
            continue
        folder = dest / name
        files = [folder / file for file in source["files"]]
        if "repo" in source:
            if not all(path.is_file() for path in files):
                snapshot_download(repo_id=source["repo"], repo_type="dataset", revision=source["revision"],
                                  allow_patterns=list(source["files"]), local_dir=folder)
                missing = [file for file, path in zip(source["files"], files) if not path.is_file()]
                if missing:
                    raise FileNotFoundError(f"the download of {source['repo']} left out {', '.join(missing)} in {folder}")
        else:
            [path] = files
            if path.is_file():
                _check(path, source["sha256"])
            else:
                _fetch(source["url"], path, source["sha256"])
        paths[name] = files
    return paths


def _check(path: Path, sha256: str) -> None:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        raise ValueError(f"{path} hashes to {digest.hexdigest()}, not its pinned sha256 {sha256}: find what changed it, "
                         "or remove it to fetch it again")


def _fetch(url: str, path: Path, sha256: str) -> None:
    digest = hashlib.sha256()
    # A temporary file beside path becomes path only once its hash matches; otherwise it is removed.
    with store._replacing(path) as tmp:
        with urlopen(url, timeout=_TIMEOUT) as response, open(tmp, "wb") as f:
            while chunk := response.read(1 << 20):
                digest.update(chunk)
                f.write(chunk)
        if digest.hexdigest() != sha256:
            raise ValueError(f"{url} hashes to {digest.hexdigest()}, not its pinned sha256 {sha256}; nothing was kept")
