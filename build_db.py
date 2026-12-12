
import csv
import os
import sqlite3

DB_PATH = "data/care.db"
SCHEMA_PATH = "schema.sql"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def read_csv(path):
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def clean_value(value):
    if value is None or value == "":
        return None
    return value


def load_subscribers():
    rows = read_csv("data/clean/subscribers.csv")

    columns = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
    ]

    result = []
    for row in rows:
        values = {col: clean_value(row.get(col)) for col in columns}

        values["support_calls_30d"] = int(values["support_calls_30d"])
        values["autopay"] = 1 if values["autopay"] == "Yes" else 0
        values["retention_offer_declined"] = int(
            values["retention_offer_declined"]
        )
        values["churned"] = int(values["churned"])

        result.append(tuple(values[col] for col in columns))

    return columns, result


def load_table(con, table, path, columns):
    rows = read_csv(path)

    placeholders = ", ".join(["?"] * len(columns))
    column_sql = ", ".join(columns)

    sql = (
        f"INSERT INTO {table} ({column_sql}) "
        f"VALUES ({placeholders})"
    )

    values = [
        tuple(clean_value(row.get(col)) for col in columns)
        for row in rows
    ]

    con.executemany(sql, values)


def run_constraint_tests(con):
    results = []

    existing = con.execute(
        "SELECT subscriber_id, phone, plan_id FROM subscribers LIMIT 1"
    ).fetchone()

    subscriber_id, phone, plan_id = existing

    agent_id = con.execute(
        "SELECT agent_id FROM agents LIMIT 1"
    ).fetchone()[0]

    def test(name, sql, params, expected_fragment):
        try:
            con.execute("SAVEPOINT constraint_test")
            con.execute(sql, params)
            con.execute("ROLLBACK TO constraint_test")
            con.execute("RELEASE constraint_test")

            results.append({
                "test": name,
                "raised": False,
                "message": "No IntegrityError",
            })

        except sqlite3.IntegrityError as exc:
            message = str(exc)
            con.execute("ROLLBACK TO constraint_test")
            con.execute("RELEASE constraint_test")

            results.append({
                "test": name,
                "raised": True,
                "message": message,
            })

    subscriber_insert = """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, autopay,
            retention_offer_declined, churned
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    base_values = (
        "STEST999", "Test User", "9999999999", "Delhi",
        plan_id, "month-to-month", 12, 500, 1, 0, 0
    )

    # 1. Unknown plan foreign key
    values = list(base_values)
    values[4] = "P99"
    test(
        "fk_unknown_plan",
        subscriber_insert,
        tuple(values),
        "FOREIGN KEY constraint failed",
    )

    # 2. Duplicate primary key
    values = list(base_values)
    values[0] = subscriber_id
    values[2] = "9999999998"
    test(
        "pk_duplicate",
        subscriber_insert,
        tuple(values),
        "UNIQUE constraint failed",
    )

    # 3. Duplicate phone
    values = list(base_values)
    values[2] = phone
    test(
        "unique_phone",
        subscriber_insert,
        tuple(values),
        "UNIQUE constraint failed",
    )

    # 4. NULL name
    values = list(base_values)
    values[1] = None
    test(
        "not_null_name",
        subscriber_insert,
        tuple(values),
        "NOT NULL constraint failed",
    )

    # 5. Unknown subscriber in tickets
    test(
        "fk_unknown_subscriber",
        """
        INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category,
            channel, priority, city, agent_id, resolution_hours, text
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "TTEST999", "S9999", "2026-01-01 10:00:00",
            "billing", "call", "Low", "Delhi", agent_id,
            2.0, "Constraint test"
        ),
        "FOREIGN KEY constraint failed",
    )

    # 6. Defaults test
    try:
        con.execute("SAVEPOINT defaults_test")
        con.execute(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id,
                contract, tenure_months, monthly_charges_inr,
                autopay, retention_offer_declined, churned
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "SDEFAULT999", "Default Test", "9999999997",
                "Delhi", plan_id, "month-to-month",
                12, 500, 1, 0, 0
            ),
        )

        country, support_calls = con.execute(
            """
            SELECT country, support_calls_30d
            FROM subscribers
            WHERE subscriber_id = 'SDEFAULT999'
            """
        ).fetchone()

        con.execute("ROLLBACK TO defaults_test")
        con.execute("RELEASE defaults_test")

        results.append({
            "test": "defaults",
            "raised": False,
            "message": (
                f"country={country};"
                f"support_calls_30d={support_calls}"
            ),
        })

    except sqlite3.IntegrityError as exc:
        con.execute("ROLLBACK TO defaults_test")
        con.execute("RELEASE defaults_test")

        results.append({
            "test": "defaults",
            "raised": True,
            "message": str(exc),
        })

    return results


def main():
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")

    with open(SCHEMA_PATH, encoding="utf-8") as f:
        con.executescript(f.read())

    # Load parent tables first.
    load_table(
        con, "plans", "data/plans.csv",
        ["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"]
    )

    columns, subscribers = load_subscribers()
    placeholders = ", ".join(["?"] * len(columns))
    con.executemany(
        f"INSERT INTO subscribers ({', '.join(columns)}) "
        f"VALUES ({placeholders})",
        subscribers,
    )

    load_table(
        con, "agents", "data/agents.csv",
        ["agent_id", "agent_name", "city", "hours_before", "hours_after"]
    )

    load_table(
        con, "tickets", "data/clean/tickets.csv",
        [
            "ticket_id", "subscriber_id", "created_at", "category",
            "channel", "priority", "city", "agent_id",
            "resolution_hours", "text"
        ]
    )

    load_table(
        con, "monthly_usage", "data/clean/monthly_usage.csv",
        ["subscriber_id", "month", "data_gb"]
    )

    con.commit()

    # Database row counts
    tables = [
        "plans",
        "subscribers",
        "agents",
        "tickets",
        "monthly_usage",
    ]

    with open(
        f"{OUTPUT_DIR}/db_counts.csv", "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["table", "rows"])

        for table in tables:
            count = con.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
            writer.writerow([table, count])
            print(f"{table}: {count}")

    # Constraint tests
    results = run_constraint_tests(con)

    with open(
        f"{OUTPUT_DIR}/constraint_tests.csv",
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=["test", "raised", "message"]
        )
        writer.writeheader()
        writer.writerows(results)

    con.commit()
    con.close()

    print("\nDatabase build completed.")
    print("Constraint test results saved.")


if __name__ == "__main__":
    main()
