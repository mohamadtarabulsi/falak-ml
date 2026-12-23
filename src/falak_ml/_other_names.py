# SPDX-License-Identifier: SUL-1.0
"""Leads arguments, methods and presets of AutoGluon to those of Falak."""

from collections import abc
import functools
import inspect

_SHARED = {
    "presets": 'Write preset="fast".',
    "eval_metric": 'Write metric="mae".',
    "hyperparameters": 'Pass models={"my name": model} to fit.',
    "ag_args_fit": "Set the options on the model that you pass in models.",
    "num_cpus": "All processors are used.",
    "num_gpus": "Choose the device on the model that you pass in models.",
    "random_seed": "Set random_state on the models that you pass in models.",
    "path": 'Write the predictor with save("sales.falak").',
    "train_data": "Pass the table as the first value.",
    "log_file_path": "There is no log. Read leaderboard() after fit.",
    "log_to_file": "There is no log. Read leaderboard() after fit.",
    "verbosity": "There is no log. Read leaderboard() after fit.",
}

FORECAST_ARGUMENTS = _SHARED | {
    "prediction_length": "Write horizon=7.",
    "known_covariates_names": 'Write known=["promo"].',
    "known_covariates": "Pass the coming rows to predict as the first value.",
    "static_features": "Repeat them on each row and write static=[...].",
    "quantile_levels": "Pass quantiles=(0.1, 0.5, 0.9) to fit_quantiles.",
    "eval_metric_seasonal_period": "Write metric_period=7.",
    "label": 'Rename the column to "y", see forecast.read_data.',
    "target": 'Rename the column to "y", see forecast.read_data.',
    "id_column": 'Rename the column to "unique_id", see forecast.read_data.',
    "timestamp_column": 'Rename the column to "ds", see forecast.read_data.',
    "num_val_windows": "Write windows=3.",
    "val_step_size": "Write step=1.",
    "refit_every_n_windows": "Write validation_refit=2.",
    "refit_full": "fit always trains on all rows at the end.",
    "excluded_model_types": 'Write exclude=["naive"].',
    "enable_ensemble": "Write ensemble_size=1 for the best model alone.",
    "ensemble_hyperparameters": "Write ensemble_size=100, or weights={...}.",
    "skip_model_selection": "Call fit_single(data, model).",
    "hyperparameter_tune_kwargs": "Call forecast.tune_predictor.",
    "cache_predictions": "Keep the table that predict returns.",
    "use_cache": "Keep the table that predict returns.",
}

FORECAST_METHODS = {
    "backtest_predictions": "Call validation_predictions(), or "
    "forecast.replay_predictor(predictor, data) for new rows.",
    "backtest_targets": "validation_predictions() lists them in actual.",
    "export_model": "Call get_model(name).",
    "info": "Call fit_summary().",
    "make_future_data_frame": "Call make_future_dataframe().",
    "persist": "Models stay in memory already.",
    "unpersist": "Delete the predictor to free its memory.",
    "plot": "Call forecast.plot_forecast(data, predictor.predict()).",
}

TABLE_ARGUMENTS = _SHARED | {
    "label": "Write the name of the answer as the first value.",
    "problem_type": "It follows from the answers. For ranges, call "
    "predict_range.",
    "groups": 'Write group="customer".',
    "weight_evaluation": "Scores count every row once. For your own "
    "weights, pass a function as metric.",
    "positive_class": "predict_chances names each class.",
    "learner_kwargs": 'Leave columns out of the table, or name a "group".',
    "test_data": "Pass the table as the first value.",
    "tuning_data": "Rows are held out by folds. Score new rows with "
    "evaluate(data).",
    "use_bag_holdout": "Rows are held out by folds.",
    "holdout_frac": "Write folds=5.",
    "num_bag_folds": "Write folds=8.",
    "num_bag_sets": "Write folds=10 for more folds.",
    "auto_stack": "Falak mixes models in one layer.",
    "num_stack_levels": "Falak mixes models in one layer.",
    "dynamic_stacking": "Falak mixes models in one layer.",
    "excluded_model_types": 'Pass models={"my name": model} instead.',
    "included_model_types": 'Pass models={"my name": model} instead.',
    "hyperparameter_tune_kwargs": "Pass a scikit-learn search as a model, "
    'such as models={"tuned": RandomizedSearchCV(...)}.',
    "feature_generator": "Pass a scikit-learn pipeline as a model.",
    "feature_metadata": "Change the type of the column in the table.",
    "infer_limit": 'preset="fast" gives the quickest models.',
    "infer_limit_batch_size": 'preset="fast" gives the quickest models.',
    "calibrate": 'metric="log_loss" makes the chances honest.',
    "calibrate_decision_threshold": 'metric="balanced_accuracy" favors rare '
    "classes. Or compare predict_chances with your own limit.",
    "fit_strategy": "Write n_jobs=-1.",
    "fit_weighted_ensemble": "Pass one model in models.",
    "memory_limit": "Write n_jobs=1 to use less memory.",
    "refit_full": "A model for each fold predicts, which costs no accuracy.",
    "keep_only_best": 'keep="blend" does that already.',
    "save_bag_folds": 'keep="blend" keeps what predict needs.',
    "callbacks": "There are none. Set time_limit to stop earlier.",
    "raise_on_no_models_fitted": "fit raises an error then.",
    "as_pandas": "The results are pandas objects.",
    "transform_features": "New rows are read like the training rows.",
    "as_multiclass": "predict_chances always gives a column per class.",
    "decision_threshold": "Compare predict_chances with your own limit.",
}

TABLE_METHODS = {
    "predict_proba": "Call predict_chances(data).",
    "predict_multi": 'Call predict(data, model="linear") for each model.',
    "predict_proba_multi": 'Call predict_chances(data, model="linear") for '
    "each model.",
    "predict_oof": "Call held_out_predictions().",
    "predict_proba_oof": "Call held_out_predictions().",
    "evaluate_predictions": "Call evaluate(data), or sklearn.metrics.",
    "feature_importance": "Call importance(data).",
    "fit_summary": "Call report().",
    "info": "Call report() and leaderboard().",
    "model_info": "Read leaderboard().",
    "model_best": "Read the first name in leaderboard().",
    "model_names": 'Read leaderboard()["model"].',
    "features": "Call columns().",
    "feature_metadata_in": "Call columns().",
    "transform_features": "Call columns() to see how each one is read.",
    "transform_labels": "predict gives the original classes.",
    "class_labels": "The columns of predict_chances(data) name them.",
    "refit_full": "A model for each fold predicts, which costs no accuracy.",
    "fit_extra": "Call fit again with all models.",
    "fit_weighted_ensemble": "fit chooses the mix already.",
    "fit_pseudolabel": "Rows without an answer aren't used.",
    "distill": 'preset="fast" gives a small model.',
    "compile": 'preset="fast" gives the quickest models.',
    "calibrate_decision_threshold": "Compare predict_chances with your own "
    "limit.",
    "delete_models": 'Call fit with keep="blend", the default.',
    "save_space": 'Call fit with keep="blend", the default.',
    "clone_for_deployment": "Call save(path).",
    "clone": "Use copy.deepcopy(predictor).",
    "disk_usage": "Look at the size of the file that save(path) wrote.",
    "persist": "Models stay in memory already.",
    "unpersist": "Delete the predictor to free its memory.",
    "plot_ensemble_model": 'Read leaderboard()["weight"].',
    "learning_curves": "There are none.",
    "is_fit": "Call report(), which raises an error before fit.",
    "label": "It is the first value that you passed.",
    "path": "Call save(path).",
    "eval_metric": "Read the first score in leaderboard().",
    "problem_type": "Call report().",
    "positive_class": "The columns of predict_chances(data) name them.",
    "decision_threshold": "Compare predict_chances with your own limit.",
    "set_decision_threshold": "Compare predict_chances with your own limit.",
    "set_model_best": 'Call predict(data, model="linear").',
    "model_failures": "Call report().",
    "original_features": "Call columns().",
    "feature_metadata": "Call columns().",
}

_FORECAST_PRESETS = {
    "fast_training": 'Use "fast".',
    "good_quality": 'Use "medium_quality".',
    "experimental_quality": 'Use "best".',
    "chronos2_ensemble": "Pass the usual and the trained Chronos in models, "
    "see docs/adapt.md.",
}

_TABLE_PRESETS = {
    "extreme_quality": 'Use "best", which adds pretrained models.',
    "experimental_quality": 'Use "best", which adds pretrained models.',
    "best_quality": 'Use "best".',
    "high_quality": 'Use "balanced".',
    "good_quality": 'Use "balanced".',
    "medium_quality": 'Use "fast".',
    "optimize_for_deployment": "fit keeps only what predict needs already.",
    "interpretable": 'Pass models={"rules": DecisionTreeClassifier()}.',
    "ignore_text": "Leave text columns out of the table.",
}


def preset(name: object, tables: bool = False) -> str:
    """Returns a sentence about a preset name of AutoGluon, or nothing."""
    if not isinstance(name, str):
        return ""
    if not tables and name.startswith(("chronos", "bolt")):
        usual = 'Pass models={"chronos": forecast.chronos_model()}.'
        return " " + _FORECAST_PRESETS.get(name, usual)
    line = (_TABLE_PRESETS if tables else _FORECAST_PRESETS).get(name)
    return f" {line}" if line else ""


def _explained(method: abc.Callable, hints: abc.Mapping[str, str]):
    """Raises the error of an unknown argument with a hint."""
    names = hints.keys() - inspect.signature(method).parameters.keys()

    @functools.wraps(method)
    def call(*args, **kwargs):
        """Looks for names of the other library before the call."""
        for name in kwargs:
            if name in names:
                title = method.__qualname__.removesuffix(".__init__")
                raise TypeError(f"{title} has no {name}. {hints[name]}")
        return method(*args, **kwargs)

    return call


def explained(
    arguments: abc.Mapping[str, str], methods: abc.Mapping[str, str]
) -> abc.Callable[[type], type]:
    """Returns a class decorator that explains names of another library.

    Args:
        arguments: What to write in place of an argument.
        methods: What to call in place of a method.
    """

    def decorate(cls: type) -> type:
        """Adds the hints to the calls that people start with."""

        def __getattr__(self, name):  # pylint: disable=invalid-name
            """Explains a name that isn't in the class."""
            advice = f". {methods[name]}" if name in methods else ""
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute "
                f"{name!r}{advice}",
                name=name,
                obj=self,
            )

        for name in ("__init__", "fit", "predict"):
            setattr(cls, name, _explained(getattr(cls, name), arguments))
        cls.__getattr__ = __getattr__
        return cls

    return decorate
