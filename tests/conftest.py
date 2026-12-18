"""Shared test configuration.

Unit tests must stay offline and reproducible even when a developer has a
working ``.env`` with a live Gemini key.  Setting the variables to empty
strings before the project modules are imported stops ``load_dotenv`` from
filling them in.  Set ``HELPDESK_TEST_LIVE_GEMINI=1`` to opt in to live
generation while testing.
"""

from __future__ import annotations

import os

if os.getenv("HELPDESK_TEST_LIVE_GEMINI") != "1":
    os.environ["GEMINI_API_KEY"] = ""
    os.environ["GOOGLE_API_KEY"] = ""
