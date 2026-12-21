"""Native interaction constraints that keep each original feature's views together."""
from itertools import combinations
from numbers import Integral


def grouped_interaction_constraints(width, *, views=3, order=2):
    """Allow at most ``order`` original features along a tree path.

    Columns must be contiguous views of the same ``width`` original features,
    as in raw/rank/minmax query features. All original pairs remain available;
    this limits interactions, rather than dropping input features.
    """
    values = (width, views, order)
    if any(isinstance(x, bool) or not isinstance(x, Integral) for x in values):
        raise ValueError("width, views and order must be integers")
    if views < 1 or order not in (1, 2) or width < order:
        raise ValueError("positive views and width >= order in {1, 2} are required")
    return [sorted(j + v * width for j in group for v in range(views))
            for group in combinations(range(width), order)]
