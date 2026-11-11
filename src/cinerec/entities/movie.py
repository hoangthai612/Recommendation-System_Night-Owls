from dataclasses import dataclass

from cinerec.exceptions import InvalidDataError


@dataclass(frozen=True, slots=True)
class Movie:
    item_id: int
    title: str

    def __post_init__(self) -> None:
        if type(self.item_id) is not int or self.item_id <= 0:
            raise InvalidDataError("item_id must be a positive integer")
        if not isinstance(self.title, str) or not self.title.strip():
            raise InvalidDataError("title must be nonempty text")

