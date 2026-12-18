"""Deterministic, evidence-only answer composition.

This module is the fallback used when Gemini is unavailable or returns an
unusable answer.  It never invents facts: every sentence is derived from the
retrieved evidence, and arithmetic is performed by Python from values stated
in the documents.  It is also useful for reproducible evaluation because it
has no network dependency.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

from helpdesk.models import GeneratedAnswer, Source
from helpdesk.retrieval import extract_clause_reference, extract_section_reference
from helpdesk.rule_resolver import ResolvedChunk
from helpdesk.validation import _term_in_text, content_terms

_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}

_ORDINAL_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
}

_STOPWORDS = {
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "will",
    "would", "should", "shall", "may", "might", "must", "i", "my", "me", "we",
    "our", "you", "your", "the", "a", "an", "of", "to", "for", "in", "on",
    "at", "by", "with", "from", "and", "or", "if", "it", "its", "this", "that",
    "these", "those", "there", "be", "been", "being", "have", "has", "had",
    "get", "got", "please", "tell", "give", "much", "many", "minimum",
    "required", "need", "needed", "about", "according", "say", "says",
}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def _strip_clause(text: str) -> str:
    return _clean(re.sub(r"^\d{1,2}\.\d{1,2}\s+", "", text))


def _format_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _format_inr(value: float) -> str:
    """Format an integer amount with Indian digit grouping."""

    number = str(int(round(value)))
    if len(number) <= 3:
        return number
    head, tail = number[:-3], number[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups) + "," + tail


def _money(text: str) -> int | None:
    match = re.search(r"Rs\s*([\d,]+)", text, re.IGNORECASE)
    if not match:
        return None
    try:
        return int(match.group(1).replace(",", ""))
    except ValueError:
        return None


def _percent(text: str) -> int | None:
    match = re.search(r"(\d{1,3})\s*%", text)
    return int(match.group(1)) if match else None


def _number_from_phrase(text: str) -> int | None:
    match = re.search(r"\b(\d{1,3})\b", text)
    if match:
        return int(match.group(1))
    lowered = text.lower()
    for word, value in _NUMBER_WORDS.items():
        if re.search(rf"\b{word}\b", lowered):
            return value
    return None


def _extract_week(question: str) -> int | None:
    lowered = question.lower()
    if "before" in lowered and "class" in lowered:
        return 0
    match = re.search(r"\bweek\s*(\d{1,2})\b", lowered)
    if match:
        return int(match.group(1))
    match = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)\s+week\b", lowered)
    if match:
        return int(match.group(1))
    match = re.search(
        r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
        r"eleventh|twelfth)\b[^.]{0,20}\bweek\b",
        lowered,
    )
    if match:
        return _ORDINAL_WORDS[match.group(1)]
    match = re.search(
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b"
        r"[^.]{0,20}\bweek\b",
        lowered,
    )
    if match:
        return _NUMBER_WORDS[match.group(1)]
    return None


def _extract_days(question: str) -> int | None:
    lowered = question.lower()
    match = re.search(r"\b(\d{1,3})\s*(?:days?|working days?)\b", lowered)
    if match:
        return int(match.group(1))
    match = re.search(
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b"
        r"\s+days?\b",
        lowered,
    )
    if match:
        return _NUMBER_WORDS[match.group(1)]
    return None


def _extract_cgpa(question: str) -> float | None:
    match = re.search(
        r"\bcgpa\b\s*(?:is|of|=|:)?\s*(\d+(?:\.\d+)?)", question, re.IGNORECASE
    )
    if not match:
        match = re.search(r"\b(\d+(?:\.\d+)?)\s*cgpa\b", question, re.IGNORECASE)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def _sources(chunks: Iterable[ResolvedChunk]) -> list[Source]:
    seen: set[tuple[str, int]] = set()
    sources: list[Source] = []
    for chunk in chunks:
        chunk_sources = chunk.sources or [
            type("_S", (), {"doc": chunk.doc, "page": chunk.page})()
        ]
        for source in chunk_sources:
            key = (source.doc, source.page)
            if key in seen:
                continue
            seen.add(key)
            sources.append(Source(doc=source.doc, page=source.page))
    return sources


def _find(
    evidence: Sequence[ResolvedChunk],
    *terms: str,
    require_all: bool = True,
) -> ResolvedChunk | None:
    lowered = [term.lower() for term in terms]
    for chunk in evidence:
        text = chunk.text.lower()
        checks = [term in text for term in lowered]
        if (require_all and all(checks)) or (not require_all and any(checks)):
            return chunk
    return None


def _find_clause(evidence: Sequence[ResolvedChunk], clause_id: str) -> ResolvedChunk | None:
    for chunk in evidence:
        if chunk.clause_id == clause_id:
            return chunk
    return None


def _decline(message: str, chunks: Sequence[ResolvedChunk] = ()) -> GeneratedAnswer:
    return GeneratedAnswer(
        answer=message,
        sources=_sources(chunks),
        dont_know=True,
        method="extractive",
    )


def _is_contact_question(question: str) -> bool:
    return bool(
        re.search(
            r"\b(?:phone|telephone|mobile)\s*(?:number|no\.?|#)\b"
            r"|\b(?:email|e-mail)(?:\s+address)?\b"
            r"|\bcontact\s+(?:number|details|info(?:rmation)?|email)\b"
            r"|\b(?:call|reach)\s+(?:the\s+)?(?:dean|hod|head|office|controller|"
            r"registrar|department)\b",
            question,
            re.IGNORECASE,
        )
    )


def _is_person_lookup(question: str) -> bool:
    return bool(
        re.search(
            r"^\s*who\s+is\s+(?:the\s+|our\s+)?"
            r"(?:dean|controller|registrar|hod|head\s+of|director|principal|"
            r"vice[- ]chancellor|chair(?:man|person))\b",
            question,
            re.IGNORECASE,
        )
    )


def _is_record_change(question: str) -> bool:
    return bool(
        re.search(
            r"\b(?:change|update|correct|edit|fix|increase|decrease|waive|remove|"
            r"delete|overwrite|mark|set|make|alter|modify|revoke|cancel)\s+"
            r"(?:my|the)\b",
            question,
            re.IGNORECASE,
        )
    )


def _is_personal_prediction(question: str) -> bool:
    lowered = question.lower()
    if "refund" in lowered or "money back" in lowered:
        return False
    if re.search(
        r"\b(?:how\s+many\s+times|how\s+often|maximum\s+number|limit\s+on|"
        r"number\s+of\s+times)\b",
        lowered,
    ):
        return False
    patterns = (
        r"\bwill\s+(?:i|my)\b.{0,80}\b(?:get|pass|qualify|eligible|approved|approve|"
        r"detained|promoted|selected|admitted|scholarship)\b",
        r"\bam\s+i\s+(?:eligible|likely|going to)\b",
        r"\bdo\s+i\s+qualify\b",
        r"\bcan\s+i\s+get\s+(?:condonation|approval|scholarship|admission)\b",
        r"\bwill\s+(?:they|the\s+hod|the\s+department)\s+approve\b",
        r"\bchances?\s+of\b",
    )
    return any(re.search(pattern, lowered) for pattern in patterns)


def _answer_clause(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    clause_id = extract_clause_reference(question)
    if clause_id:
        chunk = _find_clause(evidence, clause_id)
        if chunk is None:
            return None
        text = _strip_clause(chunk.text)
        prefix = ""
        if chunk.is_replacement:
            prefix = (
                f"Clause {clause_id} has been replaced by "
                f"{chunk.doc}. The current rule is: "
            )
        return GeneratedAnswer(
            answer=f"{prefix}{text}",
            sources=_sources([chunk]),
            dont_know=False,
            method="extractive",
        )

    section_id = extract_section_reference(question)
    if section_id:
        for chunk in evidence:
            if chunk.section_id == section_id:
                return GeneratedAnswer(
                    answer=_strip_clause(chunk.text),
                    sources=_sources([chunk]),
                    dont_know=False,
                    method="extractive",
                )
    return None


def _refund_rows(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _refund_pairs(text: str) -> list[tuple[str, str]]:
    """Pair each refund condition with the value stated in the table."""

    rows = _refund_rows(text)
    start = None
    for index, line in enumerate(rows):
        if line.lower().startswith("before the first day"):
            start = index
            break
    if start is None:
        return []

    pairs: list[tuple[str, str]] = []
    for index in range(start, len(rows) - 1, 2):
        pairs.append((rows[index], rows[index + 1]))
    return pairs


def _fee_table_rows(text: str) -> list[tuple[str, str, str]]:
    """Parse the fee table into (item, amount, refundable) triples."""

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    try:
        index = lines.index("Refundable?") + 1
    except ValueError:
        return []

    rows: list[tuple[str, str, str]] = []
    while index + 2 < len(lines):
        item, amount, refundable = lines[index : index + 3]
        if not amount.lower().startswith("rs"):
            break
        rows.append((item, amount, refundable))
        index += 3
    return rows


_FEE_ITEM_ALIASES: tuple[tuple[str, str], ...] = (
    ("tuition", "tuition fee"),
    ("examination fee", "examination fee"),
    ("exam fee", "examination fee"),
    ("hostel", "hostel room rent"),
    ("mess", "mess advance"),
    ("caution", "caution deposit"),
)


def _answer_fee_item(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    """Answer a direct question about one row of the semester fee table."""

    lowered = question.lower()
    if not re.search(
        r"\b(?:how much|cost|amount|price|fee|fees|charge|charges)\b",
        lowered,
    ) and not re.search(
        r"\b(?:what is the|what's the)\s+(?:tuition|examination|exam|hostel|"
        r"mess|caution)\b",
        lowered,
    ):
        return None
    # Refund, supplementary, procedural and re-evaluation questions are
    # handled elsewhere (or not answerable from the fee table).
    if re.search(
        r"\b(?:refund|refunded|returned|return|back|supplementary|backlog|"
        r"re-evaluation|reevaluation|photocopy)\b",
        lowered,
    ):
        return None
    if re.search(
        r"\b(?:claim|claimed|happens|happen|leave|leaves|welfare|years?)\b",
        lowered,
    ):
        return None

    table = _find(evidence, "fees for each semester")
    if table is None:
        table = _find(evidence, "tuition fee", "caution deposit")
    if table is None:
        return None

    rows = _fee_table_rows(table.text)
    if not rows:
        return None

    target: str | None = None
    for trigger, item_name in _FEE_ITEM_ALIASES:
        if re.search(rf"\b{re.escape(trigger)}\b", lowered):
            target = item_name
            break
    if target is None:
        return None

    for item, amount, refundable in rows:
        if target not in item.lower():
            continue
        label = item.split(" (")[0].lower()
        answer = f"The {label} is {amount}"
        if "paid once" in item.lower():
            answer += " (paid once, at admission)"
        refund_note = refundable.lower()
        if refund_note.startswith("yes"):
            answer += ", and it is refundable."
        elif refund_note.startswith("in part"):
            answer += ", and it is partly refundable."
        elif refund_note == "no":
            answer += ", and it is not refundable."
        else:
            answer += "."
        return GeneratedAnswer(
            answer=answer,
            sources=_sources([table]),
            dont_know=False,
            method="extractive",
        )
    return None


def _answer_refund(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if not re.search(r"\b(?:refund|refunded|withdraw|withdrawal|back)\b", lowered):
        return None
    if re.search(r"\b(?:hostel|mess|caution)\b", lowered) and "tuition" not in lowered:
        return None
    table = _find(evidence, "withdraw", "%")
    if table is None:
        table = _find(evidence, "refund", "week")
    if table is None:
        return None

    week = _extract_week(question)
    rows = _refund_rows(table.text)
    condition: str | None = None
    value: str | None = None

    if week == 0:
        for index, line in enumerate(rows):
            if line.lower().startswith("before the first day"):
                condition, value = line, rows[index + 1] if index + 1 < len(rows) else None
                break
    elif week is not None:
        after = "after" in question.lower()
        if after and week >= 6:
            for index, line in enumerate(rows):
                if line.lower().startswith("after week"):
                    condition, value = line, rows[index + 1] if index + 1 < len(rows) else None
                    break
        if condition is None:
            for index, line in enumerate(rows):
                if line.lower().startswith("after week"):
                    continue
                if re.search(rf"\bweek\s*{week}\b", line, re.IGNORECASE):
                    condition = line
                    value = rows[index + 1] if index + 1 < len(rows) else None
                    break
        if condition is None and week > 6:
            for index, line in enumerate(rows):
                if line.lower().startswith("after week"):
                    condition, value = line, rows[index + 1] if index + 1 < len(rows) else None
                    break

    if condition is None or value is None:
        # A general refund question: summarise the table using only its rows.
        pairs = _refund_pairs(table.text)
        if pairs:
            summary = (
                "The tuition fee refund depends on when your written withdrawal "
                "request reaches the Finance Office: "
                + "; ".join(f"{label}: {amount}" for label, amount in pairs)
                + "."
            )
        else:
            summary = _strip_clause(table.text)
        return GeneratedAnswer(
            answer=summary,
            sources=_sources([table]),
            dont_know=False,
            method="extractive",
        )

    fee_table = _find(evidence, "tuition fee", "examination fee")
    if fee_table is None:
        fee_table = _find(evidence, "tuition fee", "caution deposit")
    if fee_table is None:
        fee_table = _find(evidence, "tuition fee", "hostel room rent")
    tuition = None
    if fee_table is not None:
        fee_rows = _refund_rows(fee_table.text)
        for index, line in enumerate(fee_rows):
            if line.lower() == "tuition fee":
                for candidate in fee_rows[index + 1 : index + 3]:
                    tuition = _money(candidate)
                    if tuition is not None:
                        break
                break
        if tuition is None:
            tuition = _money(fee_table.text)

    if "no refund" in value.lower():
        answer = f"No tuition fee is refunded {condition.lower()}."
    elif tuition is not None:
        pct = _percent(value)
        if pct is None:
            return None
        processing = _money(value) if "processing fee" in value.lower() else None
        amount = tuition - processing if pct == 100 and processing else tuition * pct / 100
        answer = (
            f"If your written withdrawal request reaches the Finance Office "
            f"{condition.lower()}, {pct}% of the tuition fee is refunded: "
            f"Rs {_format_inr(amount)} of the Rs {_format_inr(tuition)} tuition fee."
        )
    else:
        answer = f"The refund is {value} {condition.lower()}."

    chunks = [table] if fee_table is None else [table, fee_table]
    return GeneratedAnswer(
        answer=answer,
        sources=_sources(chunks),
        dont_know=False,
        method="extractive",
    )


def _answer_late_fee(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if not re.search(r"\b(?:late\s+fee|late\s+payment|paid\s+late|days?\s+late)\b|\blate\b", lowered):
        return None
    if re.search(
        r"\b(?:exam(?:ination)?\s+hall|hall|enter|seat|seats|session|leave)\b",
        lowered,
    ):
        return None
    chunk = _find(evidence, "late fee", "per day")
    if chunk is None:
        return None
    per_day = _money(re.search(r"Rs\s*[\d,]+\s*per day", chunk.text, re.I).group(0)) if re.search(
        r"Rs\s*[\d,]+\s*per day", chunk.text, re.I
    ) else None
    cap_match = re.search(r"maximum of Rs\s*([\d,]+)", chunk.text, re.I)
    cap = int(cap_match.group(1).replace(",", "")) if cap_match else None
    days = _extract_days(question)
    if per_day is None:
        return None
    if days is None:
        answer = (
            f"A late fee of Rs {_format_inr(per_day)} per day is charged after "
            f"the due date, up to a maximum of Rs {_format_inr(cap or 0)}."
        )
    else:
        amount = days * per_day
        if cap is not None:
            amount = min(amount, cap)
        answer = (
            f"For {days} days late, the late fee is {days} x Rs "
            f"{_format_inr(per_day)} = Rs {_format_inr(amount)}"
            + (f", within the maximum of Rs {_format_inr(cap)}." if cap else ".")
        )
    return GeneratedAnswer(
        answer=answer,
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_classification(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if not re.search(
        r"\b(?:first class|second class|distinction|class of the degree|degree class)\b",
        lowered,
    ):
        return None

    chunk = _find(evidence, "class of the degree")
    if chunk is None:
        chunk = _find(evidence, "first class", "cgpa")
    if chunk is None:
        return None

    text = chunk.text
    if "distinction" in lowered:
        match = re.search(
            r"(First Class with Distinction\s*-\s*[^;]+)", text, re.I
        )
    elif "second class" in lowered:
        match = re.search(r"(Second Class\s*-\s*[^;]+)", text, re.I)
    elif "first class" in lowered:
        match = re.search(r"(First Class\s*-\s*[^;]+)", text, re.I)
    else:
        match = None

    if match is not None:
        answer = _clean(match.group(1)).rstrip(".") + "."
    else:
        answer = _strip_clause(text)

    return GeneratedAnswer(
        answer=answer,
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_cgpa(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if "cgpa" not in lowered:
        return None
    # Only convert when the student gives a CGPA or explicitly asks for the
    # conversion formula; otherwise a classification question is in play.
    if _extract_cgpa(question) is None and not re.search(
        r"\b(?:convert|conversion|percentage|percent)\b", lowered
    ):
        return None
    chunk = _find(evidence, "cgpa", "percentage")
    if chunk is None:
        chunk = _find(evidence, "cgpa", "x 10")
    if chunk is None:
        return None
    formula = re.search(
        r"\(CGPA\s*-\s*([0-9.]+)\)\s*[x×*]\s*([0-9.]+)", chunk.text, re.I
    )
    cgpa = _extract_cgpa(question)
    if formula and cgpa is not None:
        offset = float(formula.group(1))
        multiplier = float(formula.group(2))
        percentage = (cgpa - offset) * multiplier
        answer = (
            f"{_format_number(percentage)}%. Using the regulations' conversion "
            f"percentage = (CGPA - {_format_number(offset)}) x "
            f"{_format_number(multiplier)}, ({_format_number(cgpa)} - "
            f"{_format_number(offset)}) x {_format_number(multiplier)} = "
            f"{_format_number(percentage)}."
        )
    else:
        answer = _strip_clause(chunk.text)
    return GeneratedAnswer(
        answer=answer,
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _strip_item_number(text: str) -> str:
    return _clean(re.sub(r"^\d{1,2}\.\s+", "", str(text).strip()))


def _clean_chunk_text(chunk: ResolvedChunk) -> str:
    text = _strip_clause(chunk.text)
    if chunk.chunk_type == "circular":
        text = _strip_item_number(text)
        text = _clean(
            re.sub(r"\((?:this\s+)?replac(?:es|e)\s+[^)]*\)", "", text, flags=re.I)
        )
    return text


def _answer_gpa_formula(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if not re.search(r"\b(?:sgpa|cgpa)\b", lowered):
        return None
    if not re.search(
        r"\b(?:how|formula|calculate|calculated|computed|worked out)\b", lowered
    ):
        return None
    if re.search(r"\b(?:percent|percentage|convert|conversion)\b", lowered):
        return None
    chunks: list[ResolvedChunk] = []
    if "sgpa" in lowered:
        chunk = _find(evidence, "sgpa", "sum of") or _find(
            evidence, "semester grade point average"
        )
        if chunk is not None:
            chunks.append(chunk)
    if "cgpa" in lowered:
        chunk = _find(evidence, "cumulative grade point average") or _find(
            evidence, "cgpa", "worked out"
        )
        if chunk is None and not chunks:
            chunk = _find(evidence, "sgpa", "sum of")
        if chunk is not None and chunk not in chunks:
            chunks.append(chunk)
    if not chunks:
        return None
    return GeneratedAnswer(
        answer=" ".join(_strip_clause(chunk.text) for chunk in chunks),
        sources=_sources(chunks),
        dont_know=False,
        method="extractive",
    )


def _answer_grade_table(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    """Answer letter-grade and grade-point lookups from the grades table."""

    lowered = question.lower()
    if not re.search(r"\b(?:grade|grades|letter grade|grade points?)\b", lowered):
        return None
    if re.search(
        r"\b(?:sgpa|cgpa|semester grade point average|cumulative grade point "
        r"average|passing|pass|re-evaluation|reevaluation|supplementary|"
        r"first class|second class|distinction|class of the degree|degree class)\b",
        lowered,
    ):
        return None
    if re.search(r"\bsupplementary\b", lowered):
        return None

    chunk = (
        _find(evidence, "grade points", "letter grade")
        or _find(evidence, "total marks", "letter grade")
        or _find(evidence, "grade points")
    )
    if chunk is None:
        return None

    lines = [_clean(line) for line in chunk.text.splitlines() if line.strip()]
    try:
        header = next(
            index for index, line in enumerate(lines) if line.lower() == "grade points"
        )
    except StopIteration:
        return None

    rows: list[tuple[str, str, str]] = []
    index = header + 1
    while index + 2 < len(lines):
        condition, letter, points = lines[index : index + 3]
        if condition.lower().startswith("other entries") or not re.fullmatch(
            r"\d+", points
        ):
            break
        rows.append((condition, letter, points))
        index += 3
    if not rows:
        return None

    # Other grade-card entries (W, DT) are listed after the grade table.
    for symbol in ("DT", "W"):
        if re.search(rf"(?<![A-Za-z]){symbol}(?![A-Za-z])", question):
            meaning = re.search(
                rf"\b{symbol}\s*-\s*([^;.\n]+)", chunk.text, re.IGNORECASE
            )
            if meaning is not None:
                return GeneratedAnswer(
                    answer=(
                        f"On the grade card, {symbol} means "
                        f"{_clean(meaning.group(1))}."
                    ),
                    sources=_sources([chunk]),
                    dont_know=False,
                    method="extractive",
                )

    # A mark in the question selects the matching total-marks row.
    mark_match = re.search(
        r"\b(\d{1,3})\s*(?:marks?|/\s*100|out of 100)\b", lowered
    )
    if mark_match is None:
        mark_match = re.search(
            r"(?:with|got|scored|score|having|is)\s*(?:a\s*)?(\d{1,3})\b",
            lowered,
        )
    if mark_match is not None:
        mark = int(mark_match.group(1))
        for condition, letter, points in rows:
            if "absent" in condition.lower():
                continue
            low_high = re.search(r"(\d+)\s+to\s+(\d+)", condition)
            below = re.search(r"below\s+(\d+)", condition, re.I)
            matched = bool(
                (low_high and int(low_high.group(1)) <= mark <= int(low_high.group(2)))
                or (below and mark < int(below.group(1)))
            )
            if matched:
                return GeneratedAnswer(
                    answer=(
                        f"With {mark} marks, the letter grade is {letter}, "
                        f"which carries {points} grade points."
                    ),
                    sources=_sources([chunk]),
                    dont_know=False,
                    method="extractive",
                )

    # Otherwise look for a named letter grade in the question.
    symbol: str | None = None
    for candidate in ("A+", "B+", "AB", "O", "A", "B", "C", "F"):
        if re.search(
            rf"(?<![A-Za-z]){re.escape(candidate)}(?![A-Za-z+])", question
        ):
            symbol = candidate
            break
    if symbol is None:
        named = re.search(r"\b([a-fo]\+?)\s+grade\b|\bgrade\s+([a-fo]\+?)\b", lowered)
        if named:
            symbol = (named.group(1) or named.group(2)).upper()
    if symbol is not None:
        for condition, letter, points in rows:
            if letter.split()[0].upper() == symbol:
                return GeneratedAnswer(
                    answer=f"The grade {letter} carries {points} grade points.",
                    sources=_sources([chunk]),
                    dont_know=False,
                    method="extractive",
                )
    return None


def _answer_on_duty(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if not re.search(r"\b(?:on-duty|on duty|approved institute events?)\b", lowered):
        return None
    chunk = _find(evidence, "on-duty attendance") or _find(evidence, "on duty")
    if chunk is None:
        return None
    return GeneratedAnswer(
        answer=_strip_clause(chunk.text),
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_caution_rules(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if "caution deposit" not in lowered:
        return None
    if re.search(r"\b(?:claim|claimed|welfare|2 years|two years)\b", lowered):
        chunk = _find(evidence, "welfare fund") or _find(evidence, "not claimed")
        if chunk is not None:
            return GeneratedAnswer(
                answer=_strip_clause(chunk.text),
                sources=_sources([chunk]),
                dont_know=False,
                method="extractive",
            )
    if re.search(
        r"\b(?:refund|refunded|when|how long|days|graduate|graduates|leaves|leave)\b",
        lowered,
    ):
        chunk = _find(evidence, "caution deposit", "refunded")
        if chunk is not None:
            return GeneratedAnswer(
                answer=_strip_clause(chunk.text),
                sources=_sources([chunk]),
                dont_know=False,
                method="extractive",
            )
    return None


def _answer_hall_ticket(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if "hall ticket" not in lowered and "id card" not in lowered:
        return None
    chunk = _find(evidence, "hall ticket", "downloaded") or _find(
        evidence, "hall ticket"
    )
    if chunk is None:
        return None
    text = _strip_item_number(chunk.text)
    if re.search(r"\b(?:download|downloaded|when|available|from)\b", lowered) and (
        "carry" not in lowered and "documents" not in lowered
    ):
        sentence = re.search(
            r"Hall tickets? can be\s+downloaded[^.]*\.", chunk.text, re.S
        )
        if sentence:
            text = _clean(sentence.group(0))
    return GeneratedAnswer(
        answer=text,
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_malpractice(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    trigger = re.search(
        r"\b(?:malpractice|copying|copied|copy|cheating|cheat|caught|phone|phones|"
        r"mobile|smartwatch|smart watch|notes|impersonation|impersonate|expelled)\b|"
        r"someone else (?:write|writes|wrote)|writes? the exam for me\b",
        lowered,
    )
    if not trigger:
        return None
    if not re.search(
        r"\b(?:exam|examination|hall|malpractice|offence|offense|copy|phone|mobile|"
        r"smartwatch|smart watch|notes|caught|expelled|impersonation)\b",
        lowered,
    ):
        return None

    if re.search(r"\b(?:someone else|writes? the exam for me|impersonat)\b", lowered):
        chunk = _find(evidence, "impersonation")
        if chunk is not None:
            return GeneratedAnswer(
                answer=_strip_clause(chunk.text),
                sources=_sources([chunk]),
                dont_know=False,
                method="extractive",
            )

    if re.search(r"\bsecond\b.{0,25}\b(?:offence|offense)\b", lowered):
        chunk = _find(evidence, "second offence")
        if chunk is not None:
            return GeneratedAnswer(
                answer=_strip_clause(chunk.text),
                sources=_sources([chunk]),
                dont_know=False,
                method="extractive",
            )

    chunks: list[ResolvedChunk] = []
    if re.search(r"\b(?:phone|phones|mobile|smartwatch|smart watch|notes|copying|"
                 r"copied|copy|cheating|cheat|malpractice|caught)\b", lowered):
        definition = _find(evidence, "malpractice includes")
        if definition is not None:
            chunks.append(definition)
    if re.search(r"\b(?:first|caught|phone|phones|mobile|smartwatch|smart watch|"
                 r"notes|bring|use|copying|copied|copy|cheating|cheat|penalty|"
                 r"punishment|consequence|what happens|what if)\b", lowered):
        first = _find(evidence, "first offence")
        if first is not None:
            chunks.append(first)
    if not chunks:
        return None
    return GeneratedAnswer(
        answer=" ".join(_strip_clause(chunk.text) for chunk in chunks),
        sources=_sources(chunks),
        dont_know=False,
        method="extractive",
    )


def _answer_attendance(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if "condonation" in lowered and not _is_personal_prediction(question):
        chunk = None
        if re.search(r"\b(?:twice|how many times|how often|maximum|limit)\b", lowered):
            chunk = _find(evidence, "at most twice")
        if chunk is None:
            chunk = _find(evidence, "condonation")
        if chunk is not None:
            return GeneratedAnswer(
                answer=_strip_clause(chunk.text),
                sources=_sources([chunk]),
                dont_know=False,
                method="extractive",
            )
    if "attendance" in lowered and re.search(
        r"\b(?:counted|count|counting|from the first day)\b", lowered
    ):
        chunk = _find(evidence, "attendance is counted")
        if chunk is not None:
            return GeneratedAnswer(
                answer=_strip_clause(chunk.text),
                sources=_sources([chunk]),
                dont_know=False,
                method="extractive",
            )
    if "attendance" in lowered and re.search(
        r"\b(?:portal|updated|update|monday|shown)\b", lowered
    ):
        chunk = _find(evidence, "updated every monday") or _find(
            evidence, "attendance", "portal"
        )
        if chunk is not None:
            return GeneratedAnswer(
                answer=_strip_item_number(chunk.text),
                sources=_sources([chunk]),
                dont_know=False,
                method="extractive",
            )
    if "detained" in lowered or "detention" in lowered:
        chunk = next(
            (
                item
                for item in evidence
                if item.clause_id == "3.5" and item.is_replacement
            ),
            None,
        )
        if chunk is None:
            chunk = _find(evidence, "detained")
        if chunk is None:
            chunk = _find(evidence, "detention")
        if chunk is not None:
            return GeneratedAnswer(
                answer=_clean_chunk_text(chunk),
                sources=_sources([chunk]),
                dont_know=False,
                method="extractive",
            )
    if "attendance" not in lowered:
        return None
    chunk = _find(evidence, "attendance", "%", "examination")
    if chunk is None:
        chunk = _find(evidence, "attendance", "%")
    if chunk is None:
        return None
    pct = _percent(chunk.text)
    if pct is None:
        return None
    answer = (
        f"At least {pct}% attendance in each course is required to write the "
        f"end-semester examination of that course."
    )
    if chunk.is_replacement:
        answer += " This is the current rule under the newer circular."
    return GeneratedAnswer(
        answer=answer,
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_photocopy(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    if "photocopy" not in question.lower():
        return None
    chunk = _find(evidence, "photocopy", "rs")
    if chunk is None:
        return None
    match = re.search(
        r"photocopy[^.;]{0,80}?Rs\s*([\d,]+)\s*per course", chunk.text, re.I
    )
    if not match:
        match = re.search(r"Rs\s*([\d,]+)\s*per course", chunk.text, re.I)
    if not match:
        return None
    fee = int(match.group(1).replace(",", ""))
    days_match = re.search(r"within\s*(\d+)\s*working days", chunk.text, re.I)
    days = int(days_match.group(1)) if days_match else None
    answer = f"A photocopy of an answer script costs Rs {_format_inr(fee)} per course."
    if days:
        answer += (
            f" Apply online on the examination portal within {days} working days "
            f"of the publication of results; counter applications are not accepted."
        )
    return GeneratedAnswer(
        answer=answer,
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_re_evaluation(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if not re.search(
        r"\b(?:re-evaluation|revaluation|reevaluation|challenge|challenging|"
        r"recheck|rechecking|review)\b",
        lowered,
    ):
        return None
    if "photocopy" in lowered:
        return None
    if re.search(
        r"\b(?:higher|increase|increases|increased|new mark|replaces|"
        r"different examiner|examiner|refund|refunded)\b",
        lowered,
    ):
        return None
    chunk = _find(evidence, "re-evaluation", "rs")
    if chunk is None:
        return None
    fee_match = re.search(r"re-evaluation\s*Rs\s*([\d,]+)", chunk.text, re.I)
    if not fee_match:
        fee_match = re.search(r"Rs\s*([\d,]+)\s*per course", chunk.text, re.I)
    days_match = re.search(r"within\s*(\d+)\s*working days", chunk.text, re.I)
    if not fee_match:
        return None
    fee = int(fee_match.group(1).replace(",", ""))
    answer = f"Re-evaluation costs Rs {_format_inr(fee)} per course."
    if days_match:
        answer += (
            f" Apply online on the examination portal within "
            f"{days_match.group(1)} working days of the publication of results."
        )
    return GeneratedAnswer(
        answer=answer,
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_exam_timings(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if "hall" in lowered or "enter" in lowered or "seat" in lowered:
        return None
    if not re.search(r"\b(?:timing|timings|session|sessions|time)\b", lowered):
        return None
    chunk = _find(evidence, "forenoon", "afternoon")
    if chunk is None:
        return None
    forenoon = re.search(r"Forenoon.*?from\s*(.+?)\s*to\s*(.+?)\.", chunk.text, re.I | re.S)
    afternoon = re.search(r"Afternoon.*?from\s*(.+?)\s*to\s*(.+?)\.", chunk.text, re.I | re.S)
    if not forenoon or not afternoon:
        return None
    answer = (
        f"Forenoon (FN) session: {_clean(forenoon.group(1))} to "
        f"{_clean(forenoon.group(2))}. Afternoon (AN) session: "
        f"{_clean(afternoon.group(1))} to {_clean(afternoon.group(2))}."
    )
    return GeneratedAnswer(
        answer=answer,
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_hall(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if "ticket" in lowered:
        return None
    if not re.search(r"\b(?:hall|enter|seat|seats)\b", lowered):
        return None
    chunk = _find(evidence, "minutes before", "hall")
    if chunk is None:
        chunk = _find(evidence, "minutes", "hall")
    if chunk is None:
        return None

    before = re.search(
        r"(\d+)\s+minutes\s+before\s+the\s+start", chunk.text, re.I
    )
    after = re.search(
        r"more than\s+(\d+)\s+minutes\s+after\s+the\s+start", chunk.text, re.I
    )
    leave = re.search(r"first\s+(\d+)\s+minutes", chunk.text, re.I)
    if before and after and leave:
        answer = (
            f"Be in your seat {before.group(1)} minutes before the session "
            f"starts. No student will be allowed into the hall more than "
            f"{after.group(1)} minutes after the start, and no student may "
            f"leave during the first {leave.group(1)} minutes."
        )
    else:
        answer = _strip_clause(chunk.text)
    return GeneratedAnswer(
        answer=answer,
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_degree_requirements(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if "degree" not in lowered:
        return None
    if re.search(r"\b(?:class|distinction|first|second)\b", lowered):
        return None
    if not re.search(
        r"\b(?:cgpa|requires?|required|needs?|needed|award|credits?)\b", lowered
    ):
        return None
    chunk = (
        _find(evidence, "awarded the b.tech degree")
        or _find(evidence, "cgpa of at least")
        or _find(evidence, "at least", "credits", "cgpa")
    )
    if chunk is None:
        return None
    return GeneratedAnswer(
        answer=_strip_clause(chunk.text),
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_credits(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if "credit" not in lowered:
        return None
    if not re.search(r"\b(?:degree|graduat|b\.?tech|programme)\b", lowered):
        return None
    chunk = _find(evidence, "credits", "degree")
    if chunk is None:
        chunk = _find(evidence, "credits", "cgpa")
    if chunk is None:
        return None
    credits_match = re.search(r"at least\s*(\d+)\s*credits", chunk.text, re.I)
    cgpa_match = re.search(r"CGPA of at least\s*([0-9]+(?:\.[0-9]+)?)", chunk.text, re.I)
    if not credits_match:
        return None
    answer = f"You need at least {credits_match.group(1)} credits"
    if cgpa_match:
        answer += f" with a CGPA of at least {cgpa_match.group(1)}"
    answer += " to be awarded the B.Tech degree."
    return GeneratedAnswer(
        answer=answer,
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_exam_dates(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if not re.search(r"\b(?:when|date|dates)\b", lowered):
        return None
    if "supplementary" in lowered:
        return None
    if not re.search(r"\b(?:exams?|examinations?|end[- ]semester|ese)\b", lowered):
        return None
    chunk = _find(evidence, "end-semester examinations", "held from")
    if chunk is None:
        chunk = _find(evidence, "examinations", "held from")
    if chunk is None:
        return None
    match = re.search(
        r"from\s+(\d{1,2}\s+\w+\s+\d{4})\s+to\s+(\d{1,2}\s+\w+\s+\d{4})",
        chunk.text,
        re.I,
    )
    if not match:
        return None
    return GeneratedAnswer(
        answer=(
            f"The end-semester examinations are held from {_clean(match.group(1))} "
            f"to {_clean(match.group(2))}."
        ),
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_supplementary(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if "supplementary" not in lowered:
        return None
    chunk: ResolvedChunk | None
    if re.search(r"\b(?:fee|fees|cost|charge|amount|how much)\b", lowered):
        chunk = _find(evidence, "supplementary examination fee") or _find_clause(
            evidence, "8.2"
        )
    elif re.search(r"\b(?:highest|maximum|max|grade|graded)\b", lowered):
        chunk = _find(evidence, "highest grade", "supplementary") or _find_clause(
            evidence, "8.3"
        )
    elif re.search(r"\b(?:detained|detention|dt)\b", lowered):
        chunk = _find(evidence, "detained in a course") or _find_clause(
            evidence, "8.4"
        )
    elif re.search(r"\b(?:when|held|date|dates|month|time|schedule)\b", lowered):
        chunk = _find(evidence, "held every june") or _find_clause(evidence, "8.1")
    elif re.search(r"\b(?:who|eligible|eligibility|f or ab|fail|failed|write)\b", lowered):
        chunk = _find(evidence, "held every june") or _find_clause(evidence, "8.1")
    else:
        chunk = None
    if chunk is None:
        return None
    return GeneratedAnswer(
        answer=_strip_clause(chunk.text),
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_programme_duration(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if not re.search(r"\b(?:b\.?tech|programme|program|degree)\b", lowered):
        return None
    if re.search(r"\b(?:class|distinction|credits?|cgpa|award|break)\b", lowered):
        return None
    if not re.search(
        r"\b(?:duration|maximum\s+time|how\s+long|complete|completion|finish|"
        r"years?|time)\b",
        lowered,
    ):
        return None
    chunk = _find_clause(evidence, "10.2") or _find(
        evidence, "completed within", "years"
    )
    if chunk is None:
        return None
    return GeneratedAnswer(
        answer=_strip_clause(chunk.text),
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_assessment(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if not re.search(
        r"\b(?:marks?|weightage|weight|cia|ese|internal|theory|passing|pass|"
        r"make-?up|missed|lab|laboratory|practical|assignments?|quizzes)\b",
        lowered,
    ):
        return None
    if re.search(
        r"\b(?:supplementary|grade|grades|sgpa|cgpa|attendance|re-?evaluation|"
        r"reevaluation|revaluation|challenge|challenging|recheck|rechecking|"
        r"review|photocopy|refund|fee|fees|cost|charge|late\s+fee)\b",
        lowered,
    ):
        return None
    if re.search(
        r"\b(?:when|date|dates|timing|timings|session|schedule|hall)\b", lowered
    ) and not re.search(
        r"\b(?:marks?|weightage|weight|passing|pass|minimum|cia|internal|"
        r"lab|laboratory|theory)\b",
        lowered,
    ):
        return None

    chunk: ResolvedChunk | None = None
    if re.search(r"\b(?:make-?up|missed)\b", lowered) and re.search(
        r"\b(?:internal|test)\b", lowered
    ):
        chunk = _find_clause(evidence, "4.5") or _find(evidence, "make-up test")
    elif re.search(r"\b(?:lab|laboratory|practical)\b", lowered):
        chunk = _find_clause(evidence, "4.4") or _find(
            evidence, "laboratory courses", "assessed"
        )
    elif re.search(r"\b(?:internal\s+tests?|assignments?|quizzes|split|breakdown)\b", lowered):
        chunk = _find_clause(evidence, "4.2") or _find(
            evidence, "internal tests", "assignments"
        )
    elif re.search(r"\b(?:passing|pass)\b", lowered) or (
        "minimum" in lowered
        and re.search(r"\b(?:marks?|ese|theory|total)\b", lowered)
    ):
        chunk = _find_clause(evidence, "4.3") or _find(
            evidence, "out of 60", "50 out of 100"
        )
    elif re.search(
        r"\b(?:theory|cia|ese|weightage|weight|end[- ]semester|marks?)\b", lowered
    ):
        chunk = _find_clause(evidence, "4.1") or _find(
            evidence, "continuous internal assessment", "end-semester"
        )
    if chunk is None:
        return None
    return GeneratedAnswer(
        answer=_strip_clause(chunk.text),
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_departments(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if not re.search(r"\b(?:departments?|branch(?:es)?)\b", lowered):
        return None
    chunk = _find_clause(evidence, "1.4") or _find(evidence, "departments:")
    if chunk is None:
        return None
    return GeneratedAnswer(
        answer=_strip_clause(chunk.text),
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_semester_structure(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if not re.search(r"\b(?:semester|academic\s+year)\b", lowered):
        return None
    if not re.search(r"\b(?:how\s+long|duration|weeks?|teaching|months?)\b", lowered):
        return None
    if re.search(r"\b(?:fee|fees|refund|exam|attendance|credit)\b", lowered):
        return None
    chunk = _find_clause(evidence, "1.1") or _find(evidence, "15 weeks")
    if chunk is None:
        return None
    return GeneratedAnswer(
        answer=_strip_clause(chunk.text),
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_registration(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if not re.search(r"\b(?:register|registration|enrol|enroll)\b", lowered):
        return None
    if re.search(r"\b(?:credits?|attendance|fees?)\b", lowered):
        return None
    if not re.search(r"\b(?:when|course|courses|semester|first\s+week|portal)\b", lowered):
        return None
    chunk = _find_clause(evidence, "2.1") or _find(
        evidence, "registers for the courses"
    )
    if chunk is None:
        return None
    return GeneratedAnswer(
        answer=_strip_clause(chunk.text),
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_semester_credits(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if "credit" not in lowered:
        return None
    if re.search(r"\b(?:hours?|lecture|laboratory|lab|week|weekly)\b", lowered):
        return None
    if re.search(r"\b(?:b\.?tech|degree|graduat|award|160|total)\b", lowered) and (
        "semester" not in lowered
    ):
        return None
    if not re.search(
        r"\b(?:semester|register(?:ing)?\s+for|registered\s+for|"
        r"minimum|maximum|min|max)\b",
        lowered,
    ):
        return None
    chunk = _find_clause(evidence, "2.3") or _find(
        evidence, "at least 16", "26"
    )
    if chunk is None:
        return None
    return GeneratedAnswer(
        answer=_strip_clause(chunk.text),
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _chunk_coverage(question: str, chunk: ResolvedChunk) -> int:
    terms = content_terms(question)
    text = " ".join(
        [
            chunk.doc,
            chunk.doc_title,
            chunk.heading or "",
            chunk.section_title or "",
            chunk.clause_id or "",
            chunk.section_id or "",
            chunk.text,
        ]
    ).lower()
    return sum(1 for term in terms if _term_in_text(term, text))


def _asks_money_amount(question: str) -> bool:
    lowered = question.lower()
    if re.search(
        r"\b(?:salary|salaries|stipend|package|ctc|fine|fines|penalty|price|"
        r"cost|charge|charges)\b",
        lowered,
    ):
        return True
    if re.search(
        r"\bwhat(?:'s| is)\s+the\s+(?:amount|fee|fees|charge|rent|deposit|tuition)\b",
        lowered,
    ):
        return True
    return bool(
        re.search(r"\bhow much\b", lowered)
        and not re.search(
            r"\b(?:attendance|credits?|days?|weeks?|months?|years?|hours?|"
            r"minutes?|marks?|percent|percentage|time)\b",
            lowered,
        )
    )


def _answer_general(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer:
    if not evidence:
        return _decline(
            "I don't know. The supplied documents do not contain that information."
        )
    # Pick the retrieved chunk that actually covers most of the question's
    # content words, preferring a resolved replacement when tied.
    chunk = max(
        enumerate(evidence),
        key=lambda pair: (
            _chunk_coverage(question, pair[1]),
            1 if pair[1].is_replacement and pair[1].clause_id else 0,
            -pair[0],
        ),
    )[1]
    if _asks_money_amount(question) and not re.search(
        r"(?:Rs\s*[\d,]+|₹|\d\s*%|\bfree\b|\bno charge\b)", chunk.text, re.I
    ):
        return _decline(
            "I don't know. The supplied documents do not state that amount."
        )
    text = _clean_chunk_text(chunk)
    if len(text) > 1200:
        text = text[:1200].rsplit(" ", 1)[0] + "..."
    return GeneratedAnswer(
        answer=text,
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _prediction_decline(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer:
    lowered = question.lower()
    relevant: ResolvedChunk | None = None
    if "condonation" in lowered:
        relevant = _find(evidence, "condonation")
    elif "detain" in lowered:
        relevant = _find(evidence, "detained") or _find(evidence, "detention")
    elif "pass" in lowered:
        relevant = _find(evidence, "pass", "ese")
    else:
        relevant = evidence[0] if evidence else None

    message = (
        "I can't predict an individual decision or result; that is decided by "
        "the institute on your application."
    )
    chunks: list[ResolvedChunk] = []
    if relevant is not None:
        chunks = [relevant]
        message += f" The relevant rule is: {_strip_clause(relevant.text)}"
    return _decline(message, chunks)


class ExtractiveComposer:
    """Compose a grounded answer using deterministic document evidence."""

    @staticmethod
    def policy_refusal(
        question: str, evidence: Sequence[ResolvedChunk]
    ) -> GeneratedAnswer | None:
        """Return a mandatory refusal for policy questions, or ``None``.

        These categories must never be answered by an LLM, even when the
        retrieved evidence is sufficient to describe the underlying rule.
        """

        if _is_record_change(question):
            return _decline(
                "I can't change student records, marks, fees, or decisions. "
                "I can only explain what the documents say.",
                evidence[:1],
            )

        if _is_contact_question(question):
            return _decline(
                "I don't know. The supplied documents do not contain contact details."
            )

        if _is_person_lookup(question):
            return _decline(
                "I don't know. The supplied documents do not name individuals."
            )

        if _is_personal_prediction(question):
            return _prediction_decline(question, evidence)

        return None

    def compose(
        self, question: str, evidence: Sequence[ResolvedChunk]
    ) -> GeneratedAnswer:
        if not evidence:
            return _decline(
                "I don't know. The supplied documents do not contain that information."
            )

        refusal = self.policy_refusal(question, evidence)
        if refusal is not None:
            return refusal

        for handler in (
            lambda: _answer_clause(question, evidence),
            lambda: _answer_caution_rules(question, evidence),
            lambda: _answer_refund(question, evidence),
            lambda: _answer_fee_item(question, evidence),
            lambda: _answer_late_fee(question, evidence),
            lambda: _answer_grade_table(question, evidence),
            lambda: _answer_degree_requirements(question, evidence),
            lambda: _answer_programme_duration(question, evidence),
            lambda: _answer_classification(question, evidence),
            lambda: _answer_gpa_formula(question, evidence),
            lambda: _answer_cgpa(question, evidence),
            lambda: _answer_supplementary(question, evidence),
            lambda: _answer_on_duty(question, evidence),
            lambda: _answer_assessment(question, evidence),
            lambda: _answer_attendance(question, evidence),
            lambda: _answer_photocopy(question, evidence),
            lambda: _answer_re_evaluation(question, evidence),
            lambda: _answer_hall_ticket(question, evidence),
            lambda: _answer_malpractice(question, evidence),
            lambda: _answer_hall(question, evidence),
            lambda: _answer_exam_timings(question, evidence),
            lambda: _answer_departments(question, evidence),
            lambda: _answer_semester_structure(question, evidence),
            lambda: _answer_registration(question, evidence),
            lambda: _answer_semester_credits(question, evidence),
            lambda: _answer_credits(question, evidence),
            lambda: _answer_exam_dates(question, evidence),
        ):
            answer = handler()
            if answer is not None:
                return answer

        return _answer_general(question, evidence)
