from dataclasses import dataclass

from cinerec.exceptions import InvalidDataError


@dataclass(frozen=True, slots=True)
class User:
    user_id: int

    def __post_init__(self) -> None:
        if type(self.user_id) is not int or self.user_id <= 0:
            raise InvalidDataError("user_id must be a positive integer")

