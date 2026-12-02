from datetime import datetime, timedelta, timezone

PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def generate_plan(
    tasks: list[dict],
    events: list[dict],
    plan_date: str,
    instructions: str | None = None,
) -> dict:
    """PLACEHOLDER. The AI teammate replaces this with the real Groq logic.
    Keep the function name and the return shape the same."""
    ordered = sorted(
        tasks,
        key=lambda t: (
            PRIORITY_ORDER.get(t["priority"], 1),
            t["due_date"] or "9999",
        ),
    )

    start = datetime.fromisoformat(plan_date).replace(
        hour=9, tzinfo=timezone.utc
    )
    blocks = []
    for task in ordered[:5]:
        end = start + timedelta(hours=1)
        blocks.append(
            {
                "task_id": task["id"],
                "start": start.isoformat(),
                "end": end.isoformat(),
                "reason": f"{task['priority'].capitalize()} priority",
            }
        )
        start = end

    return {"summary": "Basic plan (AI planner not connected yet)", "blocks": blocks}