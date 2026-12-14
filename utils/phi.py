"""Demonstration-level identifier masking for synthetic teaching data.

This is regex-plus-roster matching of names, MRN-like numbers, dates of birth, telephone
numbers, and emails. It is a privacy-conscious application-design demo, not HIPAA-compliant
de-identification and not a production privacy control. Unrecognized identifiers, unusual
formatting, contextual identifiers, and other identifying details can escape detection.

Policy (`data/policies/phi_handling_policy.md`):
- `NH-####` is the allowed synthetic record key and is NOT masked.
- Names, other MRN-like numbers, dates of birth, phone numbers and emails ARE masked when
  the patterns match, before the text is sent to the model, a tool, or a trace — including
  retrieved chart passages and structured-record JSON. Citation keys (`doc_id`, `section`,
  `NH-####`, FHIR resource ids) stay in metadata / a separate prefix so masking does not
  break citations.

Each `detect_*` function has the `PIIMiddleware` detector signature: `str -> list[PIIMatch]`, so the same
code powers both `mask_text()` (used at the app entry point, before tracing) and the agent middleware.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langchain.agents.middleware.pii import PIIMatch

from utils.corpus import roster

_HONORIFIC_NAME = re.compile(
    r"\b(?:Mr|Mrs|Ms|Miss|Mx)\.?\s+[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?(?:\s+[A-Z][a-z]+)?"
)
_NAMED_PATIENT = re.compile(
    r"\b(?:patient|pt)\s+(?:named\s+)?([A-Z][a-z]+\s+[A-Z][a-z]+)\b"
)
_MRN = re.compile(
    r"\b(?:MRN|medical record (?:number|no\.?)|record #)\s*[:#]?\s*[A-Z]{0,3}-?\d{5,12}\b",
    re.IGNORECASE,
)
_BARE_LONG_NUMBER = re.compile(r"(?<![\w-])\d{7,12}(?![\w-])")
_DOB = re.compile(
    r"\b(?:DOB|D\.O\.B\.?|date of birth|born(?: on)?)\s*[:\-]?\s*"
    r"(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}|[A-Z][a-z]+\.? \d{1,2},? \d{4})",
    re.IGNORECASE,
)
_PHONE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)")
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def _matches(
    pattern: re.Pattern, text: str, kind: str, group: int = 0
) -> list[PIIMatch]:
    return [
        {
            "type": kind,
            "value": m.group(group),
            "start": m.start(group),
            "end": m.end(group),
        }
        for m in pattern.finditer(text)
    ]


def _roster_name_pattern() -> re.Pattern:
    names = set()
    for rec in roster().values():
        first, last = rec["name"].split(" ", 1)
        names.add(re.escape(rec["name"]))
        names.add(
            re.escape(last)
        )  # surnames alone (e.g. "the Hale chart") are identifying too
        names.add(re.escape(first) + r"\s+" + re.escape(last[0]) + r"\.?")
    return re.compile(
        r"\b(?:" + "|".join(sorted(names, key=len, reverse=True)) + r")\b"
    )


def detect_name(text: str) -> list[PIIMatch]:
    found = _matches(_roster_name_pattern(), text, "name")
    found += _matches(_HONORIFIC_NAME, text, "name")
    found += _matches(_NAMED_PATIENT, text, "name", group=1)
    return _dedupe(found)


def detect_mrn(text: str) -> list[PIIMatch]:
    return _dedupe(
        _matches(_MRN, text, "mrn") + _matches(_BARE_LONG_NUMBER, text, "mrn")
    )


def detect_dob(text: str) -> list[PIIMatch]:
    return _matches(_DOB, text, "dob")


def detect_phone(text: str) -> list[PIIMatch]:
    return _matches(_PHONE, text, "phone")


def detect_email(text: str) -> list[PIIMatch]:
    return _matches(_EMAIL, text, "email")


DETECTORS = {
    "dob": detect_dob,
    "mrn": detect_mrn,
    "email": detect_email,
    "phone": detect_phone,
    "name": detect_name,
}


def _dedupe(matches: list[PIIMatch]) -> list[PIIMatch]:
    """Drop matches contained in an earlier, longer match."""
    out: list[PIIMatch] = []
    for m in sorted(matches, key=lambda m: (m["start"], -(m["end"] - m["start"]))):
        if out and m["start"] < out[-1]["end"]:
            continue
        out.append(m)
    return out


def find_identifiers(text: str) -> list[PIIMatch]:
    allm: list[PIIMatch] = []
    for fn in DETECTORS.values():
        allm += fn(text)
    return _dedupe(allm)


def mask_text(text: str) -> tuple[str, list[str]]:
    """Replace matched identifiers with `[NAME]`, `[MRN]`, `[DOB]`, `[PHONE]`, `[EMAIL]`.

    Demonstration-level only: unmatched identifiers are left in place. Returns (masked, types).
    Shared by questions, retrieved passages, structured-record bodies, and traces.
    """
    matches = find_identifiers(text)
    out, last = [], 0
    for m in matches:
        out.append(text[last : m["start"]])
        out.append(f"[{m['type'].upper()}]")
        last = m["end"]
    out.append(text[last:])
    return "".join(out), sorted({m["type"] for m in matches})


def _message_content(message: Any) -> Any:
    if isinstance(message, Mapping):
        return message.get("content")
    return getattr(message, "content", None)


def _with_message_content(message: Any, content: Any) -> Any:
    if isinstance(message, dict):
        return {**message, "content": content}
    if hasattr(message, "model_copy"):
        return message.model_copy(update={"content": content})
    return message


_NON_TEXT_BLOCK_TYPES = {
    "image",
    "image_url",
    "input_image",
    "file",
    "input_file",
    "audio",
    "input_audio",
    "video",
}
_NON_TEXT_PLACEHOLDER = {"type": "text", "text": "[NON-TEXT]"}
NON_TEXT_INPUT_REJECTED = (
    "Image and other non-text inputs are not accepted. "
    "Text masking cannot de-identify screenshots or scanned documents."
)


class NonTextInputRejected(ValueError):
    """Raised when a turn includes image or other non-text content."""


def _is_non_text_block(block: Mapping[str, Any]) -> bool:
    block_type = str(block.get("type") or "").strip().lower()
    if block_type in _NON_TEXT_BLOCK_TYPES:
        return True
    return any(key in block for key in ("image_url", "image", "file", "audio", "video"))


def content_has_non_text(content: Any) -> bool:
    """True if message content includes image or other non-text payloads."""
    if isinstance(content, (list, tuple)):
        return any(content_has_non_text(item) for item in content)
    if isinstance(content, Mapping):
        if _is_non_text_block(content):
            return True
        nested = content.get("content")
        if isinstance(nested, (str, list, tuple, Mapping)):
            return content_has_non_text(nested)
        return not isinstance(content.get("text"), str) and content.get("type") not in {
            None,
            "text",
        }
    return content is not None and not isinstance(content, str)


def question_is_non_text(question: Any) -> bool:
    """True unless `question` is absent or a plain string.

    Graph schemas declare `question: str`, but TypedDict does not validate runtime
    values. A list of content blocks, including image blocks, is not text and
    cannot be identifier-masked by `mask_text`.
    """
    if question is None:
        return False
    if not isinstance(question, str):
        return True
    return content_has_non_text(question)


def _message_has_non_text(message: Any) -> bool:
    content = _message_content(message)
    if content_has_non_text(content):
        return True
    if isinstance(message, Mapping) and "content" not in message:
        return content_has_non_text(message)
    return False


def state_has_non_text(state: Mapping[str, Any]) -> bool:
    """True if `question` or `messages` includes non-string or non-text content."""
    if "question" in state and question_is_non_text(state.get("question")):
        return True
    messages = state.get("messages")
    if messages is None:
        return False
    if isinstance(messages, str):
        return False
    if not isinstance(messages, (list, tuple)):
        return True
    return any(_message_has_non_text(message) for message in messages)


def mask_message_content(content: Any) -> tuple[Any, list[str]]:
    """Mask identifiers in string or structured message content.

    LangChain messages may use a string or a list of content blocks. Text blocks are
    inspected recursively. Images and other non-text blocks are replaced with a
    `[NON-TEXT]` placeholder because pixel/binary payloads cannot be identifier-masked.
    """
    if isinstance(content, str):
        return mask_text(content)
    if isinstance(content, list):
        kinds: list[str] = []
        masked_items = []
        for item in content:
            masked_item, item_kinds = mask_message_content(item)
            masked_items.append(masked_item)
            kinds.extend(item_kinds)
        return masked_items, kinds
    if isinstance(content, tuple):
        masked_items, kinds = mask_message_content(list(content))
        return tuple(masked_items), kinds
    if isinstance(content, Mapping):
        if _is_non_text_block(content):
            return dict(_NON_TEXT_PLACEHOLDER), ["non_text"]
        masked_block = dict(content)
        kinds = []
        text = masked_block.get("text")
        if isinstance(text, str):
            masked_block["text"], text_kinds = mask_text(text)
            kinds.extend(text_kinds)
        nested = masked_block.get("content")
        if isinstance(nested, (str, list, tuple, Mapping)):
            masked_block["content"], nested_kinds = mask_message_content(nested)
            kinds.extend(nested_kinds)
        if not isinstance(text, str) and not isinstance(
            nested, (str, list, tuple, Mapping)
        ):
            return dict(_NON_TEXT_PLACEHOLDER), ["non_text"]
        return masked_block, kinds
    return dict(_NON_TEXT_PLACEHOLDER) if content is not None else content, (
        ["non_text"] if content is not None else []
    )


def mask_entry_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """Shared graph-entry mask: rewrite `question` and/or `messages` with `mask_text`.

    Demonstration-level only. Apply this as the first node (or wrapper) of every exposed graph
    so identifiers are not sent into retrieval, tools, or the model through a bypass path.
    """
    updates: dict[str, Any] = {}
    kinds: list[str] = []
    if "question" in state:
        question = state.get("question")
        if question_is_non_text(question):
            raise NonTextInputRejected(NON_TEXT_INPUT_REJECTED)
        if isinstance(question, str):
            masked_question, question_kinds = mask_text(question)
            updates["question"] = masked_question
            kinds.extend(question_kinds)
    messages = state.get("messages")
    if messages:
        masked_messages = []
        for message in messages:
            content = _message_content(message)
            new_content, message_kinds = mask_message_content(content)
            kinds.extend(message_kinds)
            masked_messages.append(_with_message_content(message, new_content))
        updates["messages"] = masked_messages
    if "question" in updates:
        updates["masked"] = sorted(set(kinds))
    return updates


def mask_documents(docs: list) -> list:
    """Mask `page_content` on retrieved Documents. Citation metadata is copied unchanged.

    `doc_id`, `patient_id`, `section`, `chunk`, `date`, and `doc_type` stay on the Document so
    `format_docs` can emit `[source: doc_id#section]` after the body is masked.
    """
    from langchain_core.documents import Document

    out = []
    for doc in docs:
        masked, _ = mask_text(doc.page_content)
        out.append(Document(page_content=masked, metadata=dict(doc.metadata)))
    return out


def mask_cited_payload(citation: str, body: str) -> str:
    """Keep a citation prefix verbatim and mask identifiers only in the payload body."""
    masked, _ = mask_text(body)
    if not citation:
        return masked
    return f"{citation} {masked}"


def pii_middleware(**kwargs) -> list:
    """`PIIMiddleware` instances for every identifier type (redact strategy). kwargs pass through, e.g.
    `apply_to_tool_results=True`."""
    from langchain.agents.middleware import PIIMiddleware

    return [
        PIIMiddleware(kind, detector=fn, strategy="redact", **kwargs)
        for kind, fn in DETECTORS.items()
    ]
