import pytest
import sys

def main():
    result = pytest.main([
        "tests/",
        "-v",
        "-s",
        "--tb=short",
    ])

    sys.exit(result)


if __name__ == "__main__":
    main()
