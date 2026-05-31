"""Entrena RF y XGBoost (con búsqueda bayesiana Optuna) y registra en MLflow."""
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import optuna
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from demanda.config import settings
from demanda.models.baseline import FEATURES
from demanda.models.metrics import mae, rmse, wape


def _setup():
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)


def _eval(model, test):
    yhat = model.predict(test[FEATURES])
    y = test["units"].to_numpy()
    return {"mae": mae(y, yhat), "rmse": rmse(y, yhat), "wape": wape(y, yhat)}


def run_random_forest(train, test) -> dict:
    _setup()
    with mlflow.start_run(run_name="random-forest"):
        model = RandomForestRegressor(n_estimators=300, random_state=settings.random_seed, n_jobs=-1)
        model.fit(train[FEATURES], train["units"])
        metrics = _eval(model, test)
        mlflow.log_param("modelo", "random_forest")
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "model")
    return metrics


def run_xgboost(train, test, n_trials: int = 50) -> dict:
    _setup()

    def objective(trial):
        params = dict(
            max_depth=trial.suggest_int("max_depth", 2, 5),
            n_estimators=trial.suggest_int("n_estimators", 100, 400),
            learning_rate=trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1.0, 10.0),
            reg_alpha=trial.suggest_float("reg_alpha", 0.0, 5.0),
            random_state=settings.random_seed,
        )
        m = XGBRegressor(**params)
        m.fit(train[FEATURES], train["units"])
        return wape(test["units"].to_numpy(), m.predict(test[FEATURES]))

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=settings.random_seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    with mlflow.start_run(run_name="xgboost-optuna"):
        model = XGBRegressor(**best, random_state=settings.random_seed)
        model.fit(train[FEATURES], train["units"])
        metrics = _eval(model, test)
        mlflow.log_param("modelo", "xgboost")
        mlflow.log_params(best)
        mlflow.log_param("n_trials", n_trials)
        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(model, "model")
    return {"metrics": metrics, "model": model, "best_params": best}
