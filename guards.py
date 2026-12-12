from collections import deque
from pathlib import Path
import re

import pandas as pd


BLOCKED_PHRASES = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)


def guard(text):
    value = "" if text is None else str(text)

    if not value.strip():
        return "empty"

    if len(value) > 300:
        return "too_long"

    lowered = value.lower()
    if any(phrase in lowered for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"

    if re.search(r"(.)\1{7,}", value):
        return "repeated_chars"

    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.calls = deque()

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds

        while self.calls and self.calls[0] <= cutoff:
            self.calls.popleft()

        if len(self.calls) >= self.max_calls:
            return False

        self.calls.append(timestamp)
        return True


def main():
    root = Path(__file__).resolve().parent
    output_dir = root / "outputs"
    output_dir.mkdir(exist_ok=True)

    tests = pd.read_csv(root / "data" / "guard_tests.csv", keep_default_na=False)
    tests["got"] = tests["text"].apply(guard)
    tests["pass"] = tests["expected"] == tests["got"]

    tests[["test_id", "expected", "got", "pass"]].to_csv(
        output_dir / "guard_results.csv", index=False
    )

    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    limiter = RateLimiter(max_calls=10, window_seconds=60)

    results = [
        {
            "index": i,
            "timestamp": timestamp,
            "allowed": limiter.allow(timestamp),
        }
        for i, timestamp in enumerate(timestamps)
    ]

    pd.DataFrame(results).to_csv(
        output_dir / "rate_limit_results.csv", index=False
    )

    print("Guard results:")
    print(tests[["test_id", "expected", "got", "pass"]].to_string(index=False))
    print("\nAll guard tests passed:", bool(tests["pass"].all()))

    print("\nRate limiter results:")
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
