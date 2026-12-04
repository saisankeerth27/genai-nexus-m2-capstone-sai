"""Campus Student Help Desk — document-grounded academic assistant.

The public entry point is :func:`helpdesk.pipeline.ask`, which accepts a
student question and returns a validated answer with document citations.
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["ask", "__version__"]


def ask(question: str) -> dict:
    """Package-level entry point for the document-grounded help desk."""

    from helpdesk.pipeline import ask as _ask

    return _ask(question)
