import html
from pathlib import Path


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


def write_evaluation_report(
    validation_metrics: dict[str, dict[str, float]],
    test_metrics: dict[str, dict[str, float]],
    selected_model: str,
    output_path: str | Path = "output/evaluation_report.html",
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
    @media (max-width: 700px) {{ body {{ margin-top: 1rem; }} table {{ font-size: .82rem; }} th, td {{ padding: .4rem; }} }}
  </style>
</head>
<body>
  <h1>Model Evaluation Report</h1>
  <p class="summary">Selected using validation R²: <strong>{html.escape(selected_model)}</strong>
  (R² = {selected_score:.4f}). Test metrics are reported for comparison after model selection.</p>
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
