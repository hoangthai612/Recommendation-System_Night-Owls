"""Member C implements an optional, external Cornac comparison here.

This module must not be imported by cinerec.models. Keep dataset splits,
candidate filtering, relevance labels, and metric formulas aligned with Evaluator.
"""


def main() -> None:
    raise NotImplementedError("C: implement the Cornac benchmark after evaluator is defined")


if __name__ == "__main__":
    main()

