from dataclasses import dataclass

from cinerec.exceptions import InvalidDataError

@dataclass(frozen=True, slots=True)
class MovieMetadata:
    item_id: int
    genres: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.item_id) is not int or self.item_id <= 0:
            raise InvalidDataError("item_id must be a positive integer")

        if type(self.genres) is not tuple:
            raise InvalidDataError("genres must be a tuple of strings")
        
        for g in self.genres:
            if type(g) is not str or not g.strip(): 
                raise InvalidDataError("all elements of genres must be non-empty strings")    
            if g != g.strip():
                raise InvalidDataError("genres must not contain leading whitespace")
            if g == "(no genres listed)":
                raise InvalidDataError("'(no genres listed)' must be normalized to an tuple")

        if len(set(self.genres)) != len(self.genres):
            raise InvalidDataError("genres must not contain duplicates")

        if self.genres != tuple(sorted(self.genres)):
            raise InvalidDataError("genres must be sorted in ascending order")

    @classmethod
    def from_raw(cls, item_id: int, raw_genres: str) -> "MovieMetadata":
        if type(raw_genres) is not str:
            raise InvalidDataError("raw_genres must be a string")

        genres = set()
        for g in raw_genres.split("|"):
            if g.strip() and g.strip() != "(no genres listed)":
                genres.add(g.strip())

        return cls(item_id = item_id, genres = tuple(sorted(genres)))




