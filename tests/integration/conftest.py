import os

import pytest
from dotenv import load_dotenv

load_dotenv()

# Skip live LLM integration tests when GROQ_API_KEY is not configured
if not os.getenv("GROQ_API_KEY"):
    pytest.skip(
        "GROQ_API_KEY not set — skipping live integration tests",
        allow_module_level=True,
    )
