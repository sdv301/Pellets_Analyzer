"""Единые подписи осей и layout Plotly.

Заголовок графика живёт в карточке страницы, не внутри холста:
длинная строка пересекалась с панелью инструментов Plotly.
"""
from __future__ import annotations

AXIS_LABELS = {
    "ad": "Зольность, %",
    "q": "Теплота, МДж/кг",
    "density": "Плотность, кг/м³",
    "kf": "Ударопрочность, %",
    "kt": "Вибростойкость, %",
    "h": "Гигроскопичность, %",
    "mass_loss": "Потеря массы, %",
    "tign": "Температура зажигания, °C",
    "tb": "Температура выгорания, °C",
    "tau_d1": "Задержка 1, с",
    "tau_d2": "Задержка 2, с",
    "tau_b": "Время выгорания, с",
    "co2": "CO2, %",
    "co": "CO, %",
    "so2": "SO2, ppm",
    "nox": "NOx, ppm",
    "war": "Влажность, %",
    "vd": "Летучие, %",
    "cd": "Углерод, %",
    "hd": "Водород, %",
    "nd": "Азот, %",
    "sd": "Сера, %",
    "od": "Кислород, %",
    "strength_limit": "Предел прочности",
    "composition": "Состав",
}

FONT = dict(family="Inter, sans-serif", size=12, color="#344767")
PLOTLY_CONFIG = {
    "responsive": True,
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


def axis_label(param: str | None) -> str:
    if not param:
        return ""
    return AXIS_LABELS.get(str(param), str(param).replace("_", " "))


def figure_caption(graph_type: str, x: str | None, y: str | None, z: str | None = None) -> str:
    if graph_type == "3d_scatter":
        return " · ".join(part for part in (axis_label(x), axis_label(y), axis_label(z)) if part)
    if y:
        return f"{axis_label(y)} от {axis_label(x)}"
    return axis_label(x)


def finalize_figure(fig, *, x: str | None = None, y: str | None = None, z: str | None = None):
    """Снимает внутренний заголовок и ставит короткие подписи осей."""
    if fig is None:
        return fig
    traces = list(getattr(fig, "data", []) or [])
    show_legend = 0 < len(traces) <= 8
    fig.update_layout(
        title=None,
        autosize=True,
        font=FONT,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=show_legend,
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5, font=dict(size=11)),
    )
    is_3d = any(getattr(trace, "type", "") == "scatter3d" for trace in traces)
    title_font = dict(size=13, color="#344767")
    if is_3d:
        def _scene_axis(label: str) -> dict:
            short = label.split(",")[0]
            return dict(title=dict(text=short, font=dict(size=13, color="#344767")), tickfont=dict(size=11, color="#67748e"))
        fig.update_layout(
            margin=dict(l=0, r=0, t=8, b=4),
            scene=dict(
                domain=dict(x=[0.0, 1.0], y=[0.14, 1.0]),
                xaxis=_scene_axis(axis_label(x)),
                yaxis=_scene_axis(axis_label(y)),
                zaxis=_scene_axis(axis_label(z)),
                aspectmode="cube",
                camera=dict(eye=dict(x=1.45, y=1.45, z=1.05)),
            ),
        )
    else:
        fig.update_layout(margin=dict(l=64, r=16, t=28, b=56))
        if x:
            fig.update_xaxes(title=dict(text=axis_label(x), font=title_font), tickfont=dict(size=11), automargin=True)
        if y:
            fig.update_yaxes(title=dict(text=axis_label(y), font=title_font), tickfont=dict(size=11), automargin=True)
    return fig
