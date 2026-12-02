from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.database.connection import get_db
from app.dependencies import get_current_user
from app.models.task import Task
from app.models.user import User
from app.schemas.task import TaskCreate, TaskUpdate, TaskOut, Priority

router = APIRouter(prefix="/tasks", tags=["Tasks"])


def get_user_task(task_id: int, user: User, db: Session) -> Task:
    """Find a task by id, but only if it belongs to this user."""
    task = (
        db.query(Task)
        .filter(Task.id == task_id, Task.user_id == user.id)
        .first()
    )
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return task


@router.post("", response_model=TaskOut, status_code=status.HTTP_201_CREATED)
def create_task(
    data: TaskCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    task = Task(**data.model_dump(), user_id=current_user.id)
    db.add(task)
    db.commit()
    db.refresh(task)
    return task


@router.get("", response_model=list[TaskOut])
def list_tasks(
  
    is_completed: bool | None = None,
    priority: Priority | None = None,
    due_from: datetime | None = None,
    due_to: datetime | None = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(Task).filter(Task.user_id == current_user.id)

    if is_completed is not None:
        query = query.filter(Task.is_completed == is_completed)
    if priority is not None:
        query = query.filter(Task.priority == priority)
    if due_from is not None:
        query = query.filter(Task.due_date >= due_from)
    if due_to is not None:
        query = query.filter(Task.due_date <= due_to)

    if is_completed is True:
        # Completed tab: most recently finished first
        query = query.order_by(Task.completed_at.desc())
    else:
        # other tabs: soonest due first, tasks without a date last
        query = query.order_by(
            Task.due_date.asc().nulls_last(), Task.created_at.desc()
        )
    return query.all()

@router.get("/{task_id}", response_model=TaskOut)
def get_task(
    task_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return get_user_task(task_id, current_user, db)


@router.patch("/{task_id}", response_model=TaskOut)
def update_task(
    task_id: int,
    data: TaskUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    task = get_user_task(task_id, current_user, db)

    # only the fields the website actually sent; null is ignored for
    # fields that must always have a value
    changes = {
        key: value
        for key, value in data.model_dump(exclude_unset=True).items()
        if value is not None or key in ("description", "due_date")
    }

    for key, value in changes.items():
        setattr(task, key, value)

    if "is_completed" in changes:
        task.completed_at = (
            datetime.now(timezone.utc) if changes["is_completed"] else None
        )

    db.commit()
    db.refresh(task)
    return task


@router.delete("/{task_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_task(
    task_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    task = get_user_task(task_id, current_user, db)
    db.delete(task)
    db.commit()