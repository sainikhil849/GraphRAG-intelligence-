import os

from app.ingestion.dynamic_acquisition import FIRECRAWL_API_KEY


def test_firecrawl_placeholder_key_is_not_treated_as_real():
    assert FIRECRAWL_API_KEY is None or FIRECRAWL_API_KEY.strip().lower() not in {
        "your_firecrawl_api_key_here",
        "your_key_here",
        "changeme",
    }
