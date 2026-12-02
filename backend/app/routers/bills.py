from datetime import date, datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.database.connection import get_db
from app.dependencies import get_current_user
from app.models.bill import Bill
from app.models.user import User
from app.schemas.bill import BillCreate, BillUpdate, BillOut

router = APIRouter(prefix="/bills", tags=["Bills"])


def get_user_bill(bill_id: int, user: User, db: Session) -> Bill:
    bill = (
        db.query(Bill)
        .filter(Bill.id == bill_id, Bill.user_id == user.id)
        .first()
    )
    if bill is None:
        raise HTTPException(status_code=404, detail="Bill not found")
    return bill


@router.post("", response_model=BillOut, status_code=status.HTTP_201_CREATED)
def create_bill(
    data: BillCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    bill = Bill(**data.model_dump(), user_id=current_user.id)
    db.add(bill)
    db.commit()
    db.refresh(bill)
    return bill


@router.get("", response_model=list[BillOut])
def list_bills(
    is_paid: bool | None = None,
    due_from: date | None = None,
    due_to: date | None = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(Bill).filter(Bill.user_id == current_user.id)
    if is_paid is not None:
        query = query.filter(Bill.is_paid == is_paid)
    if due_from is not None:
        query = query.filter(Bill.due_date >= due_from)
    if due_to is not None:
        query = query.filter(Bill.due_date <= due_to)
    return query.order_by(Bill.due_date).all()


@router.get("/{bill_id}", response_model=BillOut)
def get_bill(
    bill_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return get_user_bill(bill_id, current_user, db)


@router.patch("/{bill_id}", response_model=BillOut)
def update_bill(
    bill_id: int,
    data: BillUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    bill = get_user_bill(bill_id, current_user, db)

    changes = {
        key: value
        for key, value in data.model_dump(exclude_unset=True).items()
        if value is not None or key == "remind_days_before"
    }

    for key, value in changes.items():
        setattr(bill, key, value)

    if "is_paid" in changes:
        bill.paid_at = datetime.now(timezone.utc) if changes["is_paid"] else None

    db.commit()
    db.refresh(bill)
    return bill


@router.delete("/{bill_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_bill(
    bill_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    bill = get_user_bill(bill_id, current_user, db)
    db.delete(bill)
    db.commit()