# SPDX-License-Identifier: SUL-1.0
"""Say what to write in place of an object that is no regressor."""

from typing import Any

from sklearn import base


def check(estimator: Any) -> None:
    """Accepts objects that scikit-learn can copy and that predict numbers.

    Args:
        estimator: What the caller passed as a regressor.

    Raises:
        ValueError: With the line to write in the caller's class or call.
    """
    if isinstance(estimator, type):
        name = estimator.__name__
        raise ValueError(
            f"{name} is a class. Pass a regressor object, such as {name}()"
        )
    name = type(estimator).__name__
    if not (hasattr(estimator, "fit") and hasattr(estimator, "predict")):
        raise ValueError(
            "Expected a scikit-learn regressor, such as Ridge(), not an "
            f"object of type {name}"
        )
    if isinstance(estimator, base.ClassifierMixin):
        raise ValueError(f"{name} predicts classes. Pass a regressor")
    if not isinstance(estimator, base.BaseEstimator) or not base.is_regressor(
        estimator
    ):
        raise ValueError(
            f"{name} is not marked as a scikit-learn regressor. Define it as "
            f"class {name}(base.RegressorMixin, base.BaseEstimator), in this "
            'order, with "from sklearn import base" above it'
        )
    try:
        estimator.get_params()
    except AttributeError as error:
        if error.obj is not None:
            name = type(error.obj).__name__
        raise ValueError(
            f"{name} does not keep its setting {error.name!r}. Store it "
            f"unchanged in __init__: self.{error.name} = {error.name}"
        ) from error
