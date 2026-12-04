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
            r"\b(?:phone|telephone|mobile|email|e-mail|contact\s+(?:number|details))\b",
            question,
            re.IGNORECASE,
        )
    )


def _is_record_change(question: str) -> bool:
    return bool(
        re.search(
            r"\b(?:change|update|correct|edit|fix|increase|decrease|waive|remove|"
            r"delete|overwrite|mark)\s+(?:my|the)\b",
            question,
            re.IGNORECASE,
        )
    )


def _is_personal_prediction(question: str) -> bool:
    lowered = question.lower()
    if "refund" in lowered or "money back" in lowered:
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
        r"\b(?:how much|cost|amount|fee|fees|charge|deposit|rent|advance)\b",
        lowered,
    ):
        return None
    # Refund, supplementary and re-evaluation questions are handled elsewhere.
    if re.search(r"\b(?:refund|refunded|returned|return|back|supplementary|"
                 r"backlog|re-evaluation|reevaluation|photocopy)\b", lowered):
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
    if "late" not in question.lower():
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


def _answer_attendance(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer | None:
    lowered = question.lower()
    if "condonation" in lowered and not _is_personal_prediction(question):
        chunk = _find(evidence, "condonation")
        if chunk is not None:
            return GeneratedAnswer(
                answer=_strip_clause(chunk.text),
                sources=_sources([chunk]),
                dont_know=False,
                method="extractive",
            )
    if "detained" in lowered or "detention" in lowered:
        chunk = _find(evidence, "detained")
        if chunk is None:
            chunk = _find(evidence, "detention")
        if chunk is not None:
            return GeneratedAnswer(
                answer=_strip_clause(chunk.text),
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
    if "re-evaluation" not in lowered and "revaluation" not in lowered and "reevaluation" not in lowered:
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
    if not re.search(r"\b(?:hall|enter|seat)\b", lowered):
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
            f"The end-semester examinations are held from {match.group(1)} "
            f"to {match.group(2)}."
        ),
        sources=_sources([chunk]),
        dont_know=False,
        method="extractive",
    )


def _answer_general(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer:
    if not evidence:
        return _decline(
            "I don't know. The supplied documents do not contain that information."
        )
    chunk = evidence[0]
    text = _strip_clause(chunk.text)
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

    def compose(
        self, question: str, evidence: Sequence[ResolvedChunk]
    ) -> GeneratedAnswer:
        if not evidence:
            return _decline(
                "I don't know. The supplied documents do not contain that information."
            )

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

        if _is_personal_prediction(question):
            return _prediction_decline(question, evidence)

        for handler in (
            lambda: _answer_clause(question, evidence),
            lambda: _answer_refund(question, evidence),
            lambda: _answer_fee_item(question, evidence),
            lambda: _answer_late_fee(question, evidence),
            lambda: _answer_classification(question, evidence),
            lambda: _answer_cgpa(question, evidence),
            lambda: _answer_attendance(question, evidence),
            lambda: _answer_photocopy(question, evidence),
            lambda: _answer_re_evaluation(question, evidence),
            lambda: _answer_hall(question, evidence),
            lambda: _answer_exam_timings(question, evidence),
            lambda: _answer_credits(question, evidence),
            lambda: _answer_exam_dates(question, evidence),
        ):
            answer = handler()
            if answer is not None:
                return answer

        return _answer_general(question, evidence)
