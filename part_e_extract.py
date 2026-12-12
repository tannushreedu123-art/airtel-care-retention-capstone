import json
from pathlib import Path

import pandas as pd

from contract import build_prompt, clean_for_prompt, check, parse
from mock_llm import mock_extract


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
TICKETS = ROOT / "data" / "clean" / "tickets.csv"

CATEGORY_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id, text, max_attempts):
    feedback = ""
    prompt_chars = 0
    last_failure = "parse"

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)

        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)
        except ValueError as exc:
            last_failure = "parse"
            feedback = (
                "Your previous response was invalid: "
                + str(exc)
            )
            continue

        problems = check(result)

        if problems:
            last_failure = "validation"
            feedback = (
                "Your previous response was invalid: "
                + "; ".join(problems)
            )
            continue

        return {
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": result["issue_type"],
            "urgency": result["urgency"],
            "prompt_chars": prompt_chars,
        }

    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": prompt_chars,
    }


def run():
    OUTPUTS.mkdir(exist_ok=True)

    tickets = pd.read_csv(TICKETS)
    tickets = (
        tickets.sort_values("ticket_id", kind="stable")
        .head(300)
        .copy()
    )

    tickets["clean_text"] = tickets["text"].fillna("").map(
        clean_for_prompt
    )

    chars_before = int(tickets["text"].fillna("").map(len).sum())
    chars_after = int(tickets["clean_text"].map(len).sum())

    cleaning = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": round(
            (chars_before - chars_after) / chars_before * 100, 2
        ),
    }

    with open(OUTPUTS / "prompt_cleaning.json", "w") as f:
        json.dump(cleaning, f, indent=2)

    tradeoff_rows = []
    for max_attempts in (1, 2, 3):
        results = []

        for row in tickets.itertuples(index=False):
            results.append(
                extract(
                    row.ticket_id,
                    row.clean_text,
                    max_attempts,
                )
            )

        accepted = sum(
            result["status"] == "accepted" for result in results
        )
        rejected = len(results) - accepted
        total_calls = sum(result["attempts"] for result in results)
        prompt_chars = sum(
            result["prompt_chars"] for result in results
        )

        tradeoff_rows.append({
            "max_attempts": max_attempts,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": round(total_calls / len(results), 4),
            "prompt_chars": prompt_chars,
        })

        if max_attempts == 2:
            output_rows = []
            for ticket, result in zip(
                tickets.itertuples(index=False), results
            ):
                output_rows.append({
                    "ticket_id": ticket.ticket_id,
                    "status": result["status"],
                    "attempts": result["attempts"],
                    "failure_reason": result["failure_reason"],
                    "issue_type": result["issue_type"],
                    "urgency": result["urgency"],
                })

            pd.DataFrame(output_rows).to_csv(
                OUTPUTS / "extraction_results.csv",
                index=False,
            )

            accepted_pairs = [
                (ticket.category, result["issue_type"])
                for ticket, result in zip(
                    tickets.itertuples(index=False), results
                )
                if result["status"] == "accepted"
            ]

            agreement = sum(
                CATEGORY_MAP.get(category) == issue_type
                for category, issue_type in accepted_pairs
            ) / len(accepted_pairs)

            quality = {
                "accepted": accepted,
                "issue_type_agreement": round(agreement, 4),
            }

            with open(
                OUTPUTS / "extraction_quality.json", "w"
            ) as f:
                json.dump(quality, f, indent=2)

    pd.DataFrame(tradeoff_rows).to_csv(
        OUTPUTS / "extraction_tradeoff.csv",
        index=False,
    )

    print("Prompt cleaning:", cleaning)
    print("\nExtraction trade-off:")
    print(pd.DataFrame(tradeoff_rows).to_string(index=False))
    print("\nExtraction quality:", quality)


if __name__ == "__main__":
    run()
