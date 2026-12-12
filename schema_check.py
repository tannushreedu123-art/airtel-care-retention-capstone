import pandas as pd


SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"],
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"],
    },
    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 20,
    },
    "autopay": {
        "type": "str",
        "required": True,
        "allowed": ["Yes", "No"],
    },
}


def is_missing(value):
    return str(value).strip() in ("", "NA", "null", "None")


def validate_record(record, schema):
    violations = []

    for field, rules in schema.items():
        value = record.get(field, "")

        if is_missing(value):
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        if rules["type"] == "int":
            try:
                converted = int(value)
            except (ValueError, TypeError):
                violations.append((field, "type"))
                continue

            if "min" in rules and converted < rules["min"]:
                violations.append((field, "min"))

            if "max" in rules and converted > rules["max"]:
                violations.append((field, "max"))

        elif rules["type"] == "str":
            converted = str(value)

        if "allowed" in rules and converted not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def main():
    raw = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False,
    )

    clean = pd.read_csv(
        "data/clean/subscribers.csv",
        dtype=str,
        keep_default_na=False,
    )

    report = []

    for stage, dataframe in [("raw", raw), ("clean", clean)]:
        counts = {}
        rows_with_violations = 0

        for _, row in dataframe.iterrows():
            violations = validate_record(row.to_dict(), SCHEMA)

            if violations:
                rows_with_violations += 1

            for field, rule in violations:
                counts[(field, rule)] = counts.get((field, rule), 0) + 1

        for (field, rule), count in sorted(counts.items()):
            report.append({
                "stage": stage,
                "field": field,
                "rule": rule,
                "violations": count,
            })

        report.append({
            "stage": stage,
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": rows_with_violations,
        })

    pd.DataFrame(
        report,
        columns=["stage", "field", "rule", "violations"],
    ).to_csv("outputs/validation_report.csv", index=False)

    print("Validation report saved.")


if __name__ == "__main__":
    main()