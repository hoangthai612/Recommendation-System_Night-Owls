"""Domain errors shared by data, model, evaluation, and service layers."""


class CineRecError(Exception):
    """Base class for expected application errors."""


class InvalidDataError(CineRecError, ValueError):
    """An entity, interaction, or dataset violates its contract."""


class InvalidRequestError(CineRecError, ValueError):
    """A service or evaluation parameter is invalid."""


class UnknownUserError(CineRecError, LookupError):
    """The requested user is absent from the catalog."""


class UnknownItemError(CineRecError, LookupError):
    """The requested movie is absent from the catalog."""


class UnknownModelError(CineRecError, LookupError):
    """No model has been registered under the requested name."""


class ModelNotFittedError(CineRecError, RuntimeError):
    """A model is used before fit completes successfully."""

