import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


_LOG1P_INPUTS = {
    "log1p_comments": "n_comments",
    "log1p_hrefs": "num_hrefs",
    "log1p_self_hrefs": "num_self_hrefs",
    "log1p_tokens_content": "n_tokens_content",
}
_FIELD_LABELS = {
    "timedelta": "Days since publication",
    "n_tokens_title": "Words in title",
    "n_tokens_content": "Words in article",
    "n_unique_tokens": "Unique-token ratio",
    "n_non_stop_words": "Non-stop-word ratio",
    "n_non_stop_unique_tokens": "Unique non-stop-word ratio",
    "num_imgs": "Images",
    "num_videos": "Videos",
    "n_comments": "Comments",
    "num_hrefs": "Links",
    "num_self_hrefs": "Internal links",
    "average_token_length": "Average token length",
    "num_keywords": "Keywords",
    "data_channel": "Article channel",
    "kw_max_avg": "Maximum keyword average",
    "is_weekday": "Published on a weekday?",
}
_COUNT_INPUTS = {
    "timedelta",
    "n_tokens_title",
    "n_tokens_content",
    "num_imgs",
    "num_videos",
    "n_comments",
    "num_hrefs",
    "num_self_hrefs",
    "num_keywords",
}


def _r2_chart(
    validation_metrics: dict[str, dict[str, float]],
    test_metrics: dict[str, dict[str, float]],
    model_names: list[str],
) -> str:
    chart_width = 1000
    left = 230
    right = 30
    top = 55
    row_height = 48
    bottom = 40
    plot_width = chart_width - left - right
    chart_height = top + row_height * len(model_names) + bottom

    scores = [
        metrics["R²"]
        for name in model_names
        for metrics in (validation_metrics[name], test_metrics[name])
    ]
    low = min(0.0, min(scores))
    high = max(0.0, max(scores))
    if low == high:
        high = low + 1.0
    padding = (high - low) * 0.05
    low -= padding
    high += padding

    def x_position(value: float) -> float:
        return left + (value - low) / (high - low) * plot_width

    zero_x = x_position(0.0)
    elements = [
        f'<svg role="img" aria-label="Validation and test R-squared by model" '
        f'viewBox="0 0 {chart_width} {chart_height}" '
        f'xmlns="http://www.w3.org/2000/svg">'
    ]

    for tick in range(5):
        value = low + (high - low) * tick / 4
        x = x_position(value)
        elements.append(
            f'<line x1="{x:.1f}" y1="{top - 12}" x2="{x:.1f}" '
            f'y2="{chart_height - bottom}" stroke="#d8dee9"/>'
        )
        elements.append(
            f'<text x="{x:.1f}" y="{chart_height - 12}" text-anchor="middle" '
            f'class="axis-label">{value:.2f}</text>'
        )

    for index, name in enumerate(model_names):
        row_top = top + index * row_height
        elements.append(
            f'<text x="{left - 12}" y="{row_top + 25}" text-anchor="end" '
            f'class="model-label">{html.escape(name)}</text>'
        )
        for offset, metrics, color, label in (
            (0, validation_metrics[name], "#3973ac", "Validation"),
            (20, test_metrics[name], "#e07a36", "Test"),
        ):
            score = metrics["R²"]
            score_x = x_position(score)
            bar_x = min(zero_x, score_x)
            bar_width = abs(score_x - zero_x)
            y = row_top + offset
            elements.append(
                f'<rect x="{bar_x:.1f}" y="{y}" width="{bar_width:.1f}" '
                f'height="13" rx="3" fill="{color}">'
                f'<title>{html.escape(name)} {label} R²: {score:.4f}</title>'
                f'</rect>'
            )

    elements.append("</svg>")
    return "\n".join(elements)


def _single_number(value: Any, description: str) -> float:
    values = np.asarray(value)
    if values.size != 1:
        raise ValueError(f"{description} must contain exactly one value.")
    return float(values.reshape(-1)[0])


def _tree_data(estimator: Any) -> dict[str, list[Any]]:
    tree = estimator.tree_
    return {
        "left": tree.children_left.tolist(),
        "right": tree.children_right.tolist(),
        "feature": tree.feature.tolist(),
        "threshold": tree.threshold.tolist(),
        "value": [float(value[0][0]) for value in tree.value],
    }


def _regressor_data(regressor: Any) -> dict[str, Any]:
    if isinstance(regressor, (LinearRegression, Ridge, Lasso)):
        coefficients = np.asarray(regressor.coef_, dtype=float)
        if coefficients.ndim != 1:
            raise ValueError("The report predictor only supports single-output models.")
        return {
            "kind": "linear",
            "coefficients": coefficients.tolist(),
            "intercept": _single_number(regressor.intercept_, "Model intercept"),
        }
    if isinstance(regressor, RandomForestRegressor):
        return {
            "kind": "forest",
            "trees": [_tree_data(estimator) for estimator in regressor.estimators_],
        }
    if isinstance(regressor, GradientBoostingRegressor):
        return {
            "kind": "gradient_boosting",
            "initial_prediction": _single_number(
                regressor.init_.constant_, "Initial prediction"
            ),
            "learning_rate": float(regressor.learning_rate),
            "trees": [
                _tree_data(estimator)
                for estimator in regressor.estimators_[:, 0]
            ],
        }
    raise TypeError(
        f"Cannot create an in-report predictor for {type(regressor).__name__}."
    )


def _prediction_section(
    model: Pipeline, training_features: pd.DataFrame
) -> str:
    preprocessor = model.named_steps.get("preprocessor")
    if not isinstance(preprocessor, ColumnTransformer):
        raise TypeError("The selected model must have a ColumnTransformer preprocessor.")

    transformers = {
        name: (transformer, list(columns))
        for name, transformer, columns in preprocessor.transformers_
    }
    numeric_pipeline, numeric_columns = transformers["num"]
    categorical_pipeline, categorical_columns = transformers["nom"]
    remainder_transformer, remainder_columns = transformers["remainder"]

    if not isinstance(numeric_pipeline, Pipeline) or not isinstance(
        categorical_pipeline, Pipeline
    ):
        raise TypeError("The report predictor requires numeric and categorical pipelines.")
    scaler = numeric_pipeline.named_steps.get("scaler")
    encoder = categorical_pipeline.named_steps.get("onehot")
    if not isinstance(scaler, StandardScaler) or not isinstance(
        encoder, OneHotEncoder
    ):
        raise TypeError("The report predictor requires StandardScaler and OneHotEncoder.")
    if not isinstance(remainder_transformer, FunctionTransformer) or (
        remainder_transformer.func is not None
    ):
        raise TypeError("The report predictor requires passthrough remainder features.")

    model_columns = list(preprocessor.feature_names_in_)
    if set(model_columns) != set(training_features.columns):
        raise ValueError("Training feature columns do not match the selected model.")

    categorical_options = {
        column: [str(value) for value in categories]
        for column, categories in zip(categorical_columns, encoder.categories_)
    }
    fields = []
    for model_column in model_columns:
        input_name = _LOG1P_INPUTS.get(model_column, model_column)
        label = _FIELD_LABELS.get(input_name, input_name.replace("_", " ").title())
        if model_column in categorical_options:
            default = str(training_features[model_column].mode().iloc[0])
            fields.append(
                {
                    "model_name": model_column,
                    "input_name": input_name,
                    "label": label,
                    "kind": "category",
                    "default": default,
                    "options": categorical_options[model_column],
                }
            )
        elif input_name == "is_weekday":
            default = "1" if training_features[model_column].mode().iloc[0] else "0"
            fields.append(
                {
                    "model_name": model_column,
                    "input_name": input_name,
                    "label": label,
                    "kind": "binary",
                    "default": default,
                }
            )
        else:
            default = float(training_features[model_column].median())
            if model_column in _LOG1P_INPUTS:
                default = math.expm1(default)
            if input_name in _COUNT_INPUTS:
                default = round(default)
            fields.append(
                {
                    "model_name": model_column,
                    "input_name": input_name,
                    "label": label,
                    "kind": "number",
                    "transform": "log1p" if model_column in _LOG1P_INPUTS else "identity",
                    "default": default,
                    "step": "1" if input_name in _COUNT_INPUTS else "any",
                }
            )

    payload = {
        "fields": fields,
        "numeric": {
            "names": numeric_columns,
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        },
        "categorical": [
            {"name": column, "options": categorical_options[column]}
            for column in categorical_columns
        ],
        "remainder": remainder_columns,
        "regressor": _regressor_data(model.named_steps["regressor"]),
    }
    serialized_payload = json.dumps(payload, separators=(",", ":"))
    serialized_payload = (
        serialized_payload.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )

    field_markup = []
    for index, field in enumerate(fields):
        field_id = f"prediction-field-{index}"
        label_markup = (
            f'<label for="{field_id}">{html.escape(field["label"])}</label>'
        )
        input_name = html.escape(field["input_name"], quote=True)
        if field["kind"] == "category":
            options = "".join(
                f'<option value="{html.escape(option, quote=True)}"'
                f'{" selected" if option == field["default"] else ""}>'
                f"{html.escape(option)}</option>"
                for option in field["options"]
            )
            control = (
                f'<select id="{field_id}" name="{input_name}" required>{options}</select>'
            )
        elif field["kind"] == "binary":
            yes_selected = " selected" if field["default"] == "1" else ""
            no_selected = " selected" if field["default"] == "0" else ""
            control = (
                f'<select id="{field_id}" name="{input_name}" required>'
                f'<option value="1"{yes_selected}>Yes</option>'
                f'<option value="0"{no_selected}>No</option>'
                "</select>"
            )
        else:
            step = field["step"]
            value = format(field["default"], ".17g")
            control = (
                f'<input id="{field_id}" name="{input_name}" type="number" '
                f'min="0" step="{step}" value="{value}" required>'
            )
        field_markup.append(f"<div class=\"input-field\">{label_markup}{control}</div>")

    return f"""<section class="predictor" aria-labelledby="predictor-heading">
  <h2 id="predictor-heading">Predict article shares</h2>
  <p>Enter article details to get an estimate from the selected model,
  <strong>{html.escape(type(model.named_steps["regressor"]).__name__)}</strong>.
  Values are prefilled with typical training data. The estimate is rounded to the nearest share.</p>
  <form id="prediction-form">
    <div class="input-grid">{''.join(field_markup)}</div>
    <button type="submit">Predict shares</button>
  </form>
  <p id="prediction-result" class="prediction-result" aria-live="polite"></p>
</section>
<script id="prediction-data" type="application/json">{serialized_payload}</script>
<script>
  const prediction = JSON.parse(document.getElementById("prediction-data").textContent);
  const predictionForm = document.getElementById("prediction-form");
  const predictionResult = document.getElementById("prediction-result");

  function predictTree(tree, features) {{
    let node = 0;
    while (tree.left[node] !== -1) {{
      node = features[tree.feature[node]] <= tree.threshold[node]
        ? tree.left[node]
        : tree.right[node];
    }}
    return tree.value[node];
  }}

  function predictRegressor(features) {{
    const regressor = prediction.regressor;
    if (regressor.kind === "linear") {{
      return regressor.intercept + regressor.coefficients.reduce(
        (sum, coefficient, index) => sum + coefficient * features[index],
        0
      );
    }}
    if (regressor.kind === "forest") {{
      return regressor.trees.reduce(
        (sum, tree) => sum + predictTree(tree, features),
        0
      ) / regressor.trees.length;
    }}
    if (regressor.kind === "gradient_boosting") {{
      return regressor.initial_prediction + regressor.learning_rate
        * regressor.trees.reduce(
          (sum, tree) => sum + predictTree(tree, features),
          0
        );
    }}
    throw new Error("Unsupported model type: " + regressor.kind);
  }}

  predictionForm.addEventListener("submit", (event) => {{
    event.preventDefault();
    try {{
      const inputValues = {{}};
      for (const field of prediction.fields) {{
        const control = predictionForm.elements.namedItem(field.input_name);
        let value = control.value;
        if (field.kind === "number" || field.kind === "binary") {{
          value = Number(value);
          if (field.transform === "log1p") value = Math.log1p(value);
        }}
        inputValues[field.model_name] = value;
      }}

      const features = prediction.numeric.names.map(
        (name, index) => (inputValues[name] - prediction.numeric.mean[index])
          / prediction.numeric.scale[index]
      );
      for (const category of prediction.categorical) {{
        features.push(...category.options.map(
          (option) => inputValues[category.name] === option ? 1 : 0
        ));
      }}
      for (const name of prediction.remainder) features.push(inputValues[name]);

      const predictedLogShares = predictRegressor(features);
      if (!Number.isFinite(predictedLogShares)) {{
        throw new Error("The model returned a non-finite prediction.");
      }}
      const predictedShares = Math.max(0, Math.expm1(predictedLogShares));
      predictionResult.textContent =
        "Estimated shares: " + Math.round(predictedShares).toLocaleString();
    }} catch (error) {{
      predictionResult.textContent = "Prediction failed: " + error.message;
    }}
  }});
</script>"""


def write_evaluation_report(
    validation_metrics: dict[str, dict[str, float]],
    test_metrics: dict[str, dict[str, float]],
    selected_model: str,
    output_path: str | Path = "output/evaluation_report.html",
    *,
    prediction_model: Pipeline,
    training_features: pd.DataFrame,
) -> Path:
    if validation_metrics.keys() != test_metrics.keys():
        raise ValueError("Validation and test metrics must include the same models.")
    if selected_model not in validation_metrics:
        raise ValueError(f"Selected model {selected_model!r} has no evaluation metrics.")

    model_names = sorted(
        validation_metrics,
        key=lambda name: validation_metrics[name]["R²"],
        reverse=True,
    )
    rows = []
    for name in model_names:
        validation = validation_metrics[name]
        test = test_metrics[name]
        rows.append(
            "<tr>"
            f"<th scope=\"row\">{html.escape(name)}</th>"
            f"<td>{validation['MAE']:.4f}</td>"
            f"<td>{validation['MSE']:.4f}</td>"
            f"<td>{validation['RMSE']:.4f}</td>"
            f"<td>{validation['R²']:.4f}</td>"
            f"<td>{test['MAE']:.4f}</td>"
            f"<td>{test['MSE']:.4f}</td>"
            f"<td>{test['RMSE']:.4f}</td>"
            f"<td>{test['R²']:.4f}</td>"
            "</tr>"
        )

    chart = _r2_chart(validation_metrics, test_metrics, model_names)
    prediction_section = _prediction_section(prediction_model, training_features)
    selected_score = validation_metrics[selected_model]["R²"]
    report = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Model Evaluation Report</title>
  <style>
    body {{ color: #202938; font: 16px/1.5 system-ui, sans-serif; margin: 2rem auto; max-width: 1200px; padding: 0 1rem; }}
    h1, h2 {{ color: #172b4d; }}
    .summary {{ background: #eef5fb; border-left: 4px solid #3973ac; padding: 1rem; }}
    .chart {{ overflow-x: auto; }}
    svg {{ min-width: 760px; width: 100%; }}
    .model-label {{ fill: #202938; font: 13px system-ui, sans-serif; }}
    .axis-label {{ fill: #52606d; font: 12px system-ui, sans-serif; }}
    table {{ border-collapse: collapse; margin-top: 1rem; width: 100%; }}
    th, td {{ border-bottom: 1px solid #d8dee9; padding: .65rem; text-align: right; }}
    thead th {{ background: #f3f5f8; }}
    th:first-child {{ text-align: left; }}
    .legend {{ color: #52606d; margin: .5rem 0 1rem; }}
    .validation {{ color: #3973ac; }} .test {{ color: #e07a36; }}
    .predictor {{ background: #f7f9fc; border: 1px solid #d8dee9; border-radius: 8px; margin: 2rem 0; padding: 1rem; }}
    .input-grid {{ display: grid; gap: 1rem; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); }}
    .input-field {{ display: grid; gap: .35rem; }}
    input, select, button {{ font: inherit; padding: .5rem; }}
    button {{ background: #3973ac; border: 0; border-radius: 4px; color: white; cursor: pointer; margin-top: 1rem; }}
    .prediction-result {{ font-size: 1.2rem; font-weight: 700; min-height: 1.5em; }}
    @media (max-width: 700px) {{ body {{ margin-top: 1rem; }} table {{ font-size: .82rem; }} th, td {{ padding: .4rem; }} }}
  </style>
</head>
<body>
  <h1>Model Evaluation Report</h1>
  <p class="summary">Selected using validation R²: <strong>{html.escape(selected_model)}</strong>
  (R² = {selected_score:.4f}). Test metrics are reported for comparison after model selection.</p>
  {prediction_section}
  <h2>R² comparison</h2>
  <p class="legend"><span class="validation">■ Validation</span> &nbsp;
  <span class="test">■ Test</span></p>
  <div class="chart">{chart}</div>
  <h2>Evaluation metrics</h2>
  <table>
    <thead>
      <tr><th rowspan="2" scope="col">Model</th><th colspan="4" scope="colgroup">Validation</th><th colspan="4" scope="colgroup">Test</th></tr>
      <tr><th scope="col">MAE</th><th scope="col">MSE</th><th scope="col">RMSE</th><th scope="col">R²</th><th scope="col">MAE</th><th scope="col">MSE</th><th scope="col">RMSE</th><th scope="col">R²</th></tr>
    </thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</body>
</html>
"""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report, encoding="utf-8")
    return destination
