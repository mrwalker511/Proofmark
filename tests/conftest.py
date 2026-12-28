import pytest
from fake_server import FakeLLM


@pytest.fixture
def llm():
    with FakeLLM() as fake:
        yield fake
