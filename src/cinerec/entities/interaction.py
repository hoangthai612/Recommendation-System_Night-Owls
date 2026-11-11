from dataclasses import dataclass
from math import isfinite

from cinerec.exceptions import InvalidDataError


@dataclass(frozen=True, slots=True)
class Interaction:
    user_id: int
    item_id: int
    rating: float
    timestamp: int | None = None

    def __post_init__(self) -> None:
        if type(self.user_id) is not int or self.user_id <= 0:
            raise InvalidDataError("user_id must be a positive integer")
        if type(self.item_id) is not int or self.item_id <= 0:
            raise InvalidDataError("item_id must be a positive integer")
        if type(self.rating) not in (int, float) or not isfinite(self.rating) or self.rating <= 0:
            raise InvalidDataError("rating must be a finite positive number")
        if self.timestamp is not None and (type(self.timestamp) is not int or self.timestamp < 0):
            raise InvalidDataError("timestamp must be a nonnegative integer or None")

