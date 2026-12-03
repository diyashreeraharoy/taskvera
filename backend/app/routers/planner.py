from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.database.connection import get_db
from app.dependencies import get_current_user
from app.models.task import Task
from app.models.user import User
from app.schemas.planner import PlanRequest, PlanOut
from app.services.planner_service import generate_plan

router = APIRouter(prefix="/planner", tags=["AI Planner"])


@router.post("/plan", response_model=PlanOut)
def create_plan(
    data: PlanRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    tasks = (
        db.query(Task)
        .filter(Task.user_id == current_user.id, Task.is_completed == False)
        .all()
    )
    task_dicts = [
        {
            "id": t.id,
            "title": t.title,
            "description": t.description,
            "priority": t.priority,
            "due_date": t.due_date.isoformat() if t.due_date else None,
        }
        for t in tasks
    ]

    result = generate_plan(
        tasks=task_dicts,
        events=[],  # calendar events come later
        plan_date=data.plan_date.isoformat(),
        instructions=data.instructions,
    )

    # never trust AI output: keep only blocks that point to this user's real tasks
    valid_ids = {t.id for t in tasks}
    result["blocks"] = [b for b in result["blocks"] if b["task_id"] in valid_ids]
    return result