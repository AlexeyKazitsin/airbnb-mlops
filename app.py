from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


EXAMPLES_DIR = Path(__file__).parent / "examples"

COLORS = {
    "Базовая": "#2563EB",
    "Новая": "#F59E0B",
}


st.set_page_config(
    page_title="Airbnb | Prediction Analytics",
    layout="wide",
)


def load_predictions(source, label):

    try:
        if hasattr(source, "getvalue"):
            source = BytesIO(source.getvalue())

        df = pd.read_csv(source)

    except (
        OSError,
        UnicodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ) as error:
        st.error(f"{label}: ошибка чтения CSV — {error}")
        st.stop()

    if df.empty:
        st.error(f"{label}: файл не содержит данных.")
        st.stop()

    columns = df.columns.tolist()

    preferred = [
        "predicted_price",
        "prediction",
        "y_pred",
    ]

    default_index = next(
        (
            columns.index(name)
            for name in preferred
            if name in columns
        ),
        0,
    )

    column = st.selectbox(
        f"Столбец предсказаний — {label}",
        options=columns,
        index=default_index,
        key=f"column_{label}",
    )

    values = pd.to_numeric(
        df[column],
        errors="coerce",
    ).to_numpy(
        dtype=float,
        na_value=np.nan,
    )

    valid = values[np.isfinite(values)]

    if len(valid) == 0:
        st.error(
            f"{label}: нет корректных "
            "числовых предсказаний."
        )
        st.stop()

    invalid_count = len(values) - len(valid)

    if invalid_count > 0:
        st.warning(
            f"{label}: исключено некорректных "
            f"значений — {invalid_count}."
        )

    return valid


def summary_statistics(values, label):

    return {
        "Выборка": label,
        "Объектов": len(values),
        "Среднее": np.mean(values),
        "Медиана": np.median(values),
        "Ст. отклонение": np.std(values),
        "Минимум": np.min(values),
        "25-й перцентиль": np.percentile(values, 25),
        "75-й перцентиль": np.percentile(values, 75),
        "Максимум": np.max(values),
        "Отрицательные прогнозы": int(
            np.sum(values < 0)
        ),
    }


def distribution_chart(samples, bins):

    combined = np.concatenate(
        list(samples.values())
    )

    edges = np.histogram_bin_edges(
        combined,
        bins=bins,
    )

    centers = (edges[:-1] + edges[1:]) / 2

    fig = go.Figure()

    for label, values in samples.items():

        counts, _ = np.histogram(
            values,
            bins=edges,
        )

        percentages = counts / len(values) * 100

        fig.add_trace(
            go.Bar(
                x=centers,
                y=percentages,
                name=label,
                marker_color=COLORS[label],
                customdata=np.column_stack([
                    edges[:-1],
                    edges[1:],
                ]),
                hovertemplate=(
                    "Интервал: "
                    "%{customdata[0]:.2f}–"
                    "%{customdata[1]:.2f}<br>"
                    "Доля: %{y:.2f}%"
                    "<extra>%{fullData.name}</extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="group",
        xaxis_title="Предсказанная цена",
        yaxis_title="Доля объектов, %",
        legend_title_text="Выборка",
        height=420,
    )

    return fig


def boxplot_chart(samples):

    fig = go.Figure()

    for label, values in samples.items():

        fig.add_trace(
            go.Box(
                y=values,
                name=label,
                marker_color=COLORS[label],
                boxpoints="outliers",
            )
        )

    fig.update_layout(
        yaxis_title="Предсказанная цена",
        showlegend=False,
        height=420,
    )

    return fig


# Основной интерфейс

st.title("Airbnb · Prediction Analytics")

st.caption(
    "Анализ результатов инференса "
    "и изменений распределения предсказаний"
)

mode = st.radio(
    "Источник данных",
    [
        "Демонстрационные CSV",
        "Загрузить свои CSV",
    ],
    horizontal=True,
)


if mode == "Демонстрационные CSV":

    st.info(
        "Используются предсказания обученной модели "
        "на двух синтетических выборках "
        "с различным составом объектов."
    )

    baseline_source = (
        EXAMPLES_DIR / "baseline_predictions.csv"
    )

    new_source = (
        EXAMPLES_DIR / "new_predictions.csv"
    )

else:

    left, right = st.columns(2)

    with left:
        baseline_source = st.file_uploader(
            "Базовая выборка",
            type=["csv"],
            key="baseline",
        )

    with right:
        new_source = st.file_uploader(
            "Новая выборка (необязательно)",
            type=["csv"],
            key="new",
        )

    if baseline_source is None:
        st.info("Загрузите CSV базовой выборки.")
        st.stop()


left, right = st.columns(2)

with left:
    baseline = load_predictions(
        baseline_source,
        "Базовая",
    )

with right:
    new = (
        load_predictions(new_source, "Новая")
        if new_source is not None
        else None
    )


samples = {
    "Базовая": baseline,
}

if new is not None:
    samples["Новая"] = new


# Ключевые показатели

st.subheader("Ключевые показатели")

metric_columns = st.columns(
    4 if new is not None else 2
)

metric_columns[0].metric(
    "Объектов — базовая",
    len(baseline),
)

metric_columns[1].metric(
    "Средняя цена — базовая",
    f"{np.mean(baseline):,.2f}",
)

if new is not None:

    metric_columns[2].metric(
        "Объектов — новая",
        len(new),
    )

    mean_difference = (
        np.mean(new) - np.mean(baseline)
    )

    metric_columns[3].metric(
        "Средняя цена — новая",
        f"{np.mean(new):,.2f}",
        delta=f"{mean_difference:+,.2f}",
        delta_color="off",
    )


# Описательные статистики

st.subheader("Описательная статистика")

summary = pd.DataFrame([
    summary_statistics(values, label)
    for label, values in samples.items()
])

st.dataframe(
    summary.round(2),
    hide_index=True,
    width="stretch",
)


# Визуализации

st.subheader("Распределение предсказаний")

bins = st.slider(
    "Количество интервалов гистограммы",
    min_value=5,
    max_value=40,
    value=20,
    step=5,
)

left, right = st.columns([2, 1])

with left:

    st.markdown("**Гистограмма распределения**")

    st.plotly_chart(
        distribution_chart(samples, bins),
        width="stretch",
    )

    st.caption(
        "Доли рассчитываются отдельно для каждой "
        "выборки. Границы интервалов одинаковы."
    )

with right:

    st.markdown("**Boxplot**")

    st.plotly_chart(
        boxplot_chart(samples),
        width="stretch",
    )


if new is not None:

    median_difference = (
        np.median(new) - np.median(baseline)
    )

    st.subheader("Сравнение выборок")

    st.write(
        f"Изменение средней цены: "
        f"**{mean_difference:+.2f}**."
    )

    st.write(
        f"Изменение медианы: "
        f"**{median_difference:+.2f}**."
    )

    st.caption(
        "Изменение распределения предсказаний "
        "само по себе не свидетельствует об ухудшении "
        "качества модели. Истинные значения отсутствуют."
    )

else:

    st.info(
        "Загрузите новую выборку для сравнения "
        "распределений."
    )