
import json
import os
import time

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    rows = []
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    page = 1

    while True:
        failures = 0

        while True:
            stats["api_calls"] += 1

            try:
                response = api.get(
                    page=page,
                    per_page=per_page,
                    headers=headers
                )
            except Exception as exc:
                import requests

                if isinstance(exc, requests.exceptions.Timeout):
                    stats["timeouts"] += 1
                    failures += 1

                    if failures >= 5:
                        raise RuntimeError(
                            f"Too many timeouts on page {page}"
                        ) from exc

                    wait = 2 ** (failures - 1)
                    sleep(wait)
                    stats["simulated_wait_seconds"] += wait
                    continue

                raise

            if response.status_code in (400, 401):
                raise RuntimeError(
                    f"API request failed with status {response.status_code}"
                )

            if response.status_code == 429:
                stats["rate_limited_429"] += 1
                failures += 1

                if failures >= 5:
                    raise RuntimeError(
                        f"Too many failed requests on page {page}"
                    )

                retry_after = response.headers.get("Retry-After")

                if retry_after is not None:
                    wait = float(retry_after)
                else:
                    wait = 2 ** (failures - 1)

                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                continue

            if not response.ok:
                raise RuntimeError(
                    f"Unexpected API status: {response.status_code}"
                )

            break

        page_rows = response.json()

        if not page_rows:
            break

        rows.extend(page_rows)
        stats["pages_with_data"] += 1
        page += 1

    stats["raw_rows_fetched"] = len(rows)

    seen = set()
    unique_rows = []

    for row in rows:
        ticket_id = row["ticket_id"]

        if ticket_id not in seen:
            seen.add(ticket_id)
            unique_rows.append(row)

    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(rows) - len(unique_rows)

    return unique_rows, stats


def main():
    os.makedirs("outputs", exist_ok=True)

    api = MockTicketAPI()
    rows, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    # Test authentication separately using a fresh API instance.
    auth_api = MockTicketAPI()

    try:
        response = auth_api.get(page=1, per_page=50)
        stats["auth_failure_status"] = response.status_code
        stats["auth_failure_retried"] = False
    except Exception:
        stats["auth_failure_status"] = None
        stats["auth_failure_retried"] = False

    with open(
        "outputs/ingest_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(stats, file, indent=4)

    print("Tickets fetched:", len(rows))
    print("Ingestion report saved.")


if __name__ == "__main__":
    main()
