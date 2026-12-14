"""Load the synthetic Northfield Health chart corpus (Markdown with front matter) and the FHIR-style JSON.

Everything here is SYNTHETIC / FICTIONAL teaching data.

Only `data/charts/<patient>/*.md` is retrievable. The facilitator-only `data/FAILURE_MODES.md` and the
policy documents in `data/policies/` are deliberately **excluded** from retrieval.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHARTS_DIR = DATA_DIR / "charts"
FHIR_DIR = DATA_DIR / "fhir"
POLICIES_DIR = DATA_DIR / "policies"
EXCLUDED_FROM_RETRIEVAL = {"FAILURE_MODES.md"}

_FRONT_MATTER = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


def slugify(heading: str) -> str:
    """Section heading → stable anchor used in citations, e.g. 'Assessment and Plan' → 'assessment-and-plan'."""
    cleaned = re.sub(r"[^a-z0-9\s-]", "", heading.lower().strip().lstrip("#").strip())
    return re.sub(r"[\s-]+", "-", cleaned).strip("-")


@dataclass
class Section:
    anchor: str
    heading: str
    text: str


@dataclass
class ChartDoc:
    doc_id: str
    patient_id: str
    doc_type: str
    author_role: str
    date: str
    department: str
    title: str
    body: str
    path: Path
    meta: dict = field(default_factory=dict)

    @property
    def sections(self) -> list[Section]:
        return split_sections(self.body)

    def metadata(self) -> dict:
        """Flat, filterable metadata attached to every chunk (Chroma needs scalar values)."""
        return {
            "doc_id": self.doc_id,
            "patient_id": self.patient_id,
            "doc_type": self.doc_type,
            "author_role": self.author_role,
            "date": self.date,
            "department": self.department,
            "title": self.title,
        }


def split_sections(body: str) -> list[Section]:
    """Split a Markdown body on `## ` headings. Text before the first `##` becomes section 'header'."""
    parts = re.split(r"(?m)^## ", body)
    out: list[Section] = []
    head = parts[0].strip()
    if head:
        out.append(Section("header", "header", head))
    for part in parts[1:]:
        heading, _, text = part.partition("\n")
        out.append(
            Section(
                slugify(heading),
                heading.strip(),
                f"## {heading.strip()}\n{text.strip()}",
            )
        )
    return out


def _require_chart_identity(path: Path, doc_id: str, patient_id: str) -> None:
    """Reject a chart file whose identity does not match its path or the roster."""
    if normalize_patient_id(patient_id) is None:
        raise ValueError(
            f"{path}: patient_id {patient_id!r} is not an approved roster ID"
        )
    if path.parent.name != patient_id:
        raise ValueError(
            f"{path}: patient_id {patient_id!r} does not match folder {path.parent.name!r}"
        )
    if path.stem != doc_id:
        raise ValueError(
            f"{path}: doc_id {doc_id!r} does not match filename {path.stem!r}"
        )


def parse_doc(path: Path) -> ChartDoc:
    raw = path.read_text(encoding="utf-8")
    m = _FRONT_MATTER.match(raw)
    if not m:
        raise ValueError(f"{path} has no front matter")
    meta = yaml.safe_load(m.group(1))
    body = raw[m.end() :].strip()
    title_match = re.search(r"(?m)^# (.+)$", body)
    doc_id = str(meta["doc_id"])
    patient_id = str(meta["patient_id"])
    _require_chart_identity(path, doc_id, patient_id)
    return ChartDoc(
        doc_id=doc_id,
        patient_id=patient_id,
        doc_type=str(meta["doc_type"]),
        author_role=str(meta.get("author_role", "")),
        date=str(meta["date"]),
        department=str(meta.get("department", "")),
        title=title_match.group(1).strip() if title_match else doc_id,
        body=body,
        path=path,
        meta=meta,
    )


@lru_cache(maxsize=1)
def load_documents() -> tuple[ChartDoc, ...]:
    """All retrievable chart documents, sorted by patient then date."""
    docs = [
        parse_doc(p)
        for p in sorted(CHARTS_DIR.glob("*/*.md"))
        if p.name not in EXCLUDED_FROM_RETRIEVAL
    ]
    return tuple(sorted(docs, key=lambda d: (d.patient_id, d.date, d.doc_id)))


def documents_by_id() -> dict[str, ChartDoc]:
    return {d.doc_id: d for d in load_documents()}


def patient_ids() -> list[str]:
    return sorted({d.patient_id for d in load_documents()})


@lru_cache(maxsize=1)
def roster() -> dict:
    data = json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


_PATIENT_ID = re.compile(r"^NH-\d{4}$")


def normalize_patient_id(value: object) -> str | None:
    """Return a roster `NH-####` ID, or None if the value is missing or not approved.

    Whitespace is stripped first. The ID must match `NH-\\d{4}` and appear in the
    approved roster. Callers must reject a None result before any filesystem use.
    """
    if not isinstance(value, str):
        return None
    pid = value.strip()
    if not pid or not _PATIENT_ID.fullmatch(pid):
        return None
    if pid not in roster():
        return None
    return pid


def fhir_record_path(patient_id: object) -> Path:
    """Filesystem path for a roster patient's FHIR JSON, confined to `FHIR_DIR`.

    Raises ValueError for an invalid identifier and KeyError if the roster ID has
    no file. The path is resolved only after the identifier is accepted.
    """
    pid = normalize_patient_id(patient_id)
    if pid is None:
        raise ValueError("Invalid patient identifier.")
    root = FHIR_DIR.resolve()
    path = (root / f"{pid}.json").resolve()
    if not path.is_relative_to(root):
        raise ValueError("Invalid patient identifier.")
    if not path.is_file():
        raise KeyError(f"No structured record for {pid!r}")
    return path


_FHIR_CACHE: dict[str, tuple[tuple[int, int], str, dict]] = {}
_FHIR_CACHE_LOCK = threading.Lock()
_FHIR_READ_ATTEMPTS = 8


def _fhir_signature(stat) -> tuple[int, int]:
    return (stat.st_mtime_ns, stat.st_size)


def _fhir_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _clear_fhir_cache() -> None:
    with _FHIR_CACHE_LOCK:
        _FHIR_CACHE.clear()


def load_fhir(patient_id: str) -> dict:
    """Load a roster patient's FHIR-style JSON.

    Parsed records are cached in process. Each call re-reads the file and compares
    a content hash, so a same-size replacement that preserves modification time is
    still visible on the next call without restarting.
    """
    path = fhir_record_path(patient_id)
    pid = path.stem
    last_error: Exception | None = None
    for _attempt in range(_FHIR_READ_ATTEMPTS):
        try:
            before = path.stat()
        except FileNotFoundError as exc:
            with _FHIR_CACHE_LOCK:
                _FHIR_CACHE.pop(pid, None)
            raise KeyError(f"No structured record for {pid!r}") from exc
        signature = _fhir_signature(before)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            with _FHIR_CACHE_LOCK:
                _FHIR_CACHE.pop(pid, None)
            raise KeyError(f"No structured record for {pid!r}") from exc
        try:
            after = path.stat()
        except FileNotFoundError as exc:
            with _FHIR_CACHE_LOCK:
                _FHIR_CACHE.pop(pid, None)
            raise KeyError(f"No structured record for {pid!r}") from exc
        if _fhir_signature(after) != signature:
            last_error = RuntimeError(f"{path.name} changed while it was being read")
            continue
        digest = _fhir_digest(text)
        with _FHIR_CACHE_LOCK:
            cached = _FHIR_CACHE.get(pid)
            if cached and cached[0] == signature and cached[1] == digest:
                return cached[2]
        record = json.loads(text)
        patient = record.get("patient") if isinstance(record, dict) else None
        embedded_id = patient.get("id") if isinstance(patient, dict) else None
        if embedded_id != pid:
            raise ValueError(
                f"{path.name}: patient.id {embedded_id!r} does not match filename {pid!r}"
            )
        with _FHIR_CACHE_LOCK:
            _FHIR_CACHE[pid] = (signature, digest, record)
        return record
    raise RuntimeError(
        f"Could not read a stable version of {path.name} after {_FHIR_READ_ATTEMPTS} attempts"
    ) from last_error


load_fhir.cache_clear = _clear_fhir_cache  # type: ignore[attr-defined]


def load_policy(name: str) -> str:
    """Read one Markdown policy from `POLICIES_DIR`.

    `name` must be a single filename. Parent references, separators, and absolute
    paths are rejected so a caller cannot read files outside the policy directory.
    """
    if not isinstance(name, str):
        raise ValueError("Policy name must be a single filename.")
    filename = name.strip()
    if (
        not filename
        or filename in {".", ".."}
        or Path(filename).name != filename
        or "/" in filename
        or "\\" in filename
    ):
        raise ValueError("Policy name must be a single filename.")
    root = POLICIES_DIR.resolve()
    path = (root / filename).resolve()
    if path.parent != root or not path.is_file():
        raise ValueError(f"Unknown policy file {filename!r}.")
    return path.read_text(encoding="utf-8")
