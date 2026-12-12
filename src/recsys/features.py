"""Time-aware examples and shared training and serving encoders."""
import pandas as pd


def split_by_time(reviews: pd.DataFrame, validation_start: str, test_start: str):
    validation_start = pd.to_datetime(validation_start, utc=True)
    test_start = pd.to_datetime(test_start, utc=True)
    if validation_start >= test_start:
        raise ValueError("validation_start must precede test_start")
    times = reviews["timestamp"]
    return (
        reviews[times < validation_start].copy(),
        reviews[(times >= validation_start) & (times < test_start)].copy(),
        reviews[times >= test_start].copy(),
    )


def build_examples(reviews: pd.DataFrame, max_history: int) -> pd.DataFrame:
    if max_history < 1:
        raise ValueError("max_history must be positive")
    positives = reviews[reviews.rating >= 4].sort_values(["user_id", "timestamp", "parent_asin"])
    examples = []
    for user, group in positives.groupby("user_id", sort=True):
        history = []
        for _, simultaneous in group.groupby("timestamp", sort=True):
            items = list(dict.fromkeys(simultaneous.parent_asin))
            for item in items:
                if item not in history:
                    examples.append({"user_id": user, "history": history[-max_history:], "target": item})
            history.extend(item for item in items if item not in history)
    return pd.DataFrame(examples, columns=["user_id", "history", "target"])
