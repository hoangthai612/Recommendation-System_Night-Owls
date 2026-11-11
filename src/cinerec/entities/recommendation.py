from dataclasses import dataclass
from math import isfinite

from cinerec.entities.movie import Movie
from cinerec.exceptions import InvalidDataError


@dataclass(frozen=True, slots=True)
class Recommendation:

    movie: Movie
    ranking_score: float

    def __post_init__(self) -> None:
        
        if not isinstance(self.movie, Movie):
            raise InvalidDataError("movie must be a Movie")

        if type(self.ranking_score) not in (int, float) or not isfinite(self.ranking_score):
            raise InvalidDataError("ranking_score must be finite")
