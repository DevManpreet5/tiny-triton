import pytest

from tiny_triton import runtime


def pytest_collection_modifyitems(items):
    try:
        runtime.driver()
    except RuntimeError as error:
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(pytest.mark.skip(reason=str(error)))
