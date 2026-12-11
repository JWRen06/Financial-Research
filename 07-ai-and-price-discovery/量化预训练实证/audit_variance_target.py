"""Compare geometric and arithmetic variance forecasts under fixed exposure rules."""

import numpy as np

import audit_combination_risk as replay


PRIOR_OBSERVATIONS = 42  # one week of four-hour forecasts per asset


def fit_state_correction(validation, test, ridge_val, ridge_test):
    validation_log = validation["rv24"].to_numpy() + ridge_val
    test_log = test["rv24"].to_numpy() + ridge_test
    ratios = np.exp(validation["next_log_rv"].to_numpy() - validation_log)
    adjusted_val, adjusted_test = ridge_val.copy(), ridge_test.copy()
    global_val, global_test = ridge_val.copy(), ridge_test.copy()
    diagnostics = {}
    for asset in validation["asset"].unique():
        train = validation["asset"].eq(asset).to_numpy()
        evaluate = test["asset"].eq(asset).to_numpy()
        threshold = np.median(validation_log[train])
        high_val = validation_log >= threshold
        high_test = test_log >= threshold
        pooled = ratios[train].mean()
        global_val[train] += np.log(pooled)
        global_test[evaluate] += np.log(pooled)
        diagnostics[asset] = {"median_log_forecast": float(threshold), "pooled_factor": float(pooled)}
        for label, val_state, test_state in (("high", high_val, high_test), ("low", ~high_val, ~high_test)):
            training, evaluation = train & val_state, evaluate & test_state
            size = int(training.sum())
            factor = (ratios[training].sum() + PRIOR_OBSERVATIONS * pooled) / (size + PRIOR_OBSERVATIONS)
            adjusted_val[training] += np.log(factor)
            adjusted_test[evaluation] += np.log(factor)
            diagnostics[asset][label] = {"validation_count": size, "adjusted_factor": float(factor)}
    return (adjusted_val, adjusted_test), (global_val, global_test), diagnostics


def compare_decision_targets(validation, test, ridge_val, ridge_test, slices):
    adjusted, global_forecast, diagnostics = fit_state_correction(validation, test, ridge_val, ridge_test)
    forecasts = {"Ridge": [(ridge_val, ridge_test)], "State-calibrated inverse vol": [adjusted],
                 "Inverse variance": [(ridge_val, ridge_test)], "State-calibrated inverse variance": [adjusted]}
    powers = {"Inverse variance": 1.0, "State-calibrated inverse variance": 1.0}
    risk = replay.compare_policies(validation, test, forecasts, slices, powers)
    y = test["next_log_rv"].to_numpy() - test["rv24"].to_numpy()
    losses = {}
    for name, section in slices.items():
        losses[name] = {}
        for policy, (_, prediction) in (("raw", (ridge_val, ridge_test)), ("global", global_forecast),
                                        ("state", adjusted)):
            error = y[section] - prediction[section]
            losses[name][policy] = {"log_mse": float(np.mean(error**2)),
                                    "qlike": float(np.mean(np.expm1(error) - error))}
    return {"prior_observations": PRIOR_OBSERVATIONS, "fitted": diagnostics, "forecast_loss": losses,
            "risk_replay": risk}
