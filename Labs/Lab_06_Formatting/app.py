import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEMO_CSV = os.path.join(BASE_DIR, "demo_telemetry.csv")
FORECAST_MODEL_PATH = os.path.join(BASE_DIR, "models", "lstm_forecast_model.h5")
AE_MODEL_PATH = os.path.join(BASE_DIR, "models", "lstm_autoencoder_anomaly.h5")

# Настройка страницы
st.set_page_config(
    page_title="Анализ телеметрии спутника",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_data(file_source):
    """Загрузка данных телеметрии с кэшированием."""
    df_loaded = pd.read_csv(file_source, index_col=0, parse_dates=True)
    return df_loaded


@st.cache_resource
def load_keras_model(model_path):
    """Загрузка модели TensorFlow/Keras с кэшированием."""
    import tensorflow as tf

    return tf.keras.models.load_model(model_path, compile=False)


# Инициализация настроек отображения в session_state
if "theme" not in st.session_state:
    st.session_state.theme = "Светлая"
if "color_scheme" not in st.session_state:
    st.session_state.color_scheme = "#1f77b4"
if "show_grid" not in st.session_state:
    st.session_state.show_grid = True
if "animate" not in st.session_state:
    st.session_state.animate = False

plotly_template = "plotly_dark" if st.session_state.theme == "Тёмная" else "plotly_white"
line_color = st.session_state.color_scheme

# Заголовок
st.title("🛰️ Дашборд анализа телеметрии спутника")
st.markdown("---")

# Боковая панель
st.sidebar.title("Навигация")
page = st.sidebar.radio(
    "Выберите страницу:",
    ["Обзор", "Прогнозы", "Аномалии", "Настройки"],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Загрузка данных")
uploaded_file = st.sidebar.file_uploader("Загрузите CSV с телеметрией", type=["csv"])
use_demo = st.sidebar.checkbox(
    "Использовать демо-данные (SMAP)",
    value=(uploaded_file is None and os.path.exists(DEMO_CSV)),
)

if uploaded_file is not None:
    df = load_data(uploaded_file)
    st.sidebar.success(f"Загружено {len(df):,} строк")
elif use_demo and os.path.exists(DEMO_CSV):
    df = load_data(DEMO_CSV)
    st.sidebar.info(f"Демо-данные SMAP: {len(df):,} строк, {len(df.columns)} каналов")
else:
    st.sidebar.info("Загрузите файл или включите демо-данные")
    df = None


# ---------------------------------------------------------
# Страница 1: Обзор
# ---------------------------------------------------------
if page == "Обзор":
    st.header("📊 Обзор телеметрии")

    if df is not None:
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(label="Всего записей", value=f"{len(df):,}", delta=None)
        with col2:
            st.metric(label="Количество каналов", value=len(df.columns))
        with col3:
            if hasattr(df.index, "strftime"):
                period_str = f"{df.index[0].strftime('%d.%m %H:%M')} — {df.index[-1].strftime('%d.%m %H:%M')}"
            else:
                period_str = f"{df.index[0]} — {df.index[-1]}"
            st.metric(label="Период данных", value=period_str)
        with col4:
            st.metric(label="Пропуски", value=f"{int(df.isnull().sum().sum()):,}")

        st.markdown("---")

        channel = st.selectbox("Выберите канал:", df.columns)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[channel],
                mode="lines",
                name=channel,
                line=dict(color=line_color, width=1.4),
            )
        )
        fig.update_layout(
            title=f"Временной ряд: {channel}",
            xaxis_title="Время",
            yaxis_title="Значение",
            hovermode="x unified",
            height=480,
            template=plotly_template,
            xaxis=dict(showgrid=st.session_state.show_grid),
            yaxis=dict(showgrid=st.session_state.show_grid),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Описательные статистики")
        st.dataframe(df[channel].describe().to_frame().T, use_container_width=True)
    else:
        st.warning("Данные не загружены. Используйте боковую панель для загрузки.")


# ---------------------------------------------------------
# Страница 2: Прогнозы
# ---------------------------------------------------------
elif page == "Прогнозы":
    st.header("🔮 Прогнозы временных рядов")

    if df is not None:
        col1, col2 = st.columns(2)
        with col1:
            channel = st.selectbox("Канал:", df.columns, key="forecast_channel")
        with col2:
            model_type = st.selectbox(
                "Модель:",
                ["LSTM (ЛР №4)", "Линейный тренд (Baseline)", "Скользящее среднее"],
            )

        horizon = st.slider("Горизонт прогноза (шагов):", 1, 100, 24)

        if st.button("Выполнить прогноз", type="primary"):
            with st.spinner("Выполняется прогнозирование..."):
                history_window = 100
                last_values = df[channel].tail(history_window).values.astype(float)

                if model_type == "LSTM (ЛР №4)" and os.path.exists(FORECAST_MODEL_PATH):
                    model = load_keras_model(FORECAST_MODEL_PATH)
                    win_size = 50
                    scaler = MinMaxScaler(feature_range=(0, 1))
                    series_all = df[channel].values.astype(float).reshape(-1, 1)
                    scaler.fit(series_all)
                    seq = scaler.transform(df[channel].tail(win_size).values.reshape(-1, 1)).flatten()
                    preds_scaled = []
                    buf = list(seq)
                    for _ in range(horizon):
                        x_in = np.array(buf[-win_size:], dtype=np.float32).reshape(1, win_size, 1)
                        yhat = float(model.predict(x_in, verbose=0)[0, 0])
                        preds_scaled.append(yhat)
                        buf.append(yhat)
                    forecast = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
                elif model_type == "Линейный тренд (Baseline)":
                    x_hist = np.arange(len(last_values[-30:]))
                    slope, intercept = np.polyfit(x_hist, last_values[-30:], 1)
                    x_fut = np.arange(len(last_values[-30:]), len(last_values[-30:]) + horizon)
                    forecast = slope * x_fut + intercept
                else:
                    ma_val = float(np.mean(last_values[-15:]))
                    forecast = np.full(horizon, ma_val)

                if hasattr(df.index, "freq") or isinstance(df.index, pd.DatetimeIndex):
                    forecast_dates = pd.date_range(
                        start=df.index[-1], periods=horizon + 1, freq="min"
                    )[1:]
                else:
                    forecast_dates = np.arange(len(df), len(df) + horizon)

                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=df.index[-history_window:],
                        y=last_values,
                        mode="lines",
                        name="Факт",
                        line=dict(color=line_color, width=2),
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=forecast_dates,
                        y=forecast,
                        mode="lines+markers",
                        name=f"Прогноз ({model_type})",
                        line=dict(color="orange", width=2, dash="dash"),
                        marker=dict(size=4),
                    )
                )
                fig.update_layout(
                    title=f"Прогноз канала {channel} на {horizon} шагов ({model_type})",
                    xaxis_title="Время",
                    yaxis_title="Значение",
                    hovermode="x unified",
                    height=480,
                    template=plotly_template,
                    xaxis=dict(showgrid=st.session_state.show_grid),
                    yaxis=dict(showgrid=st.session_state.show_grid),
                )
                st.plotly_chart(fig, use_container_width=True)

                m1, m2, m3 = st.columns(3)
                m1.metric("Последнее факт. значение", f"{last_values[-1]:.4f}")
                m2.metric("Прогноз (шаг +1)", f"{forecast[0]:.4f}")
                m3.metric("Среднее по горизонту", f"{np.mean(forecast):.4f}")
        else:
            st.info("Выберите параметры и нажмите **«Выполнить прогноз»**.")
    else:
        st.warning("Данные не загружены.")


# ---------------------------------------------------------
# Страница 3: Аномалии
# ---------------------------------------------------------
elif page == "Аномалии":
    st.header("⚠️ Детекция аномалий")

    if df is not None:
        channel = st.selectbox("Канал для отображения:", df.columns, key="anomaly_channel")

        col1, col2 = st.columns(2)
        with col1:
            method = st.selectbox("Метод:", ["LSTM-AE (ЛР №5)", "Isolation Forest", "z-score"])
        with col2:
            threshold_pct = st.slider("Порог (процентиль):", 90, 99, 95)

        if st.button("Найти аномалии", type="primary"):
            with st.spinner("Поиск аномалий..."):
                values = df[channel].values.astype(float)

                if method == "LSTM-AE (ЛР №5)" and os.path.exists(AE_MODEL_PATH) and df.shape[1] >= 25:
                    ae_model = load_keras_model(AE_MODEL_PATH)
                    win_size = 50
                    feat_cols = [f"channel_{i}" for i in range(25)]
                    mat = df[feat_cols].values.astype(np.float32) if set(feat_cols).issubset(df.columns) else df.iloc[:, :25].values.astype(np.float32)
                    scaler_ae = MinMaxScaler()
                    mat_s = scaler_ae.fit_transform(mat)
                    seqs = np.array([mat_s[i : i + win_size] for i in range(len(mat_s) - win_size + 1)])
                    preds_ae = ae_model.predict(seqs, batch_size=64, verbose=0)
                    mse_win = np.mean(np.power(seqs - preds_ae, 2), axis=(1, 2))
                    # Выравнивание на длину исходного ряда (первые win_size-1 заполняем первым значением)
                    scores = np.concatenate([np.full(win_size - 1, mse_win[0]), mse_win])
                    score_name = "MSE реконструкции"
                elif method == "Isolation Forest":
                    iso = IsolationForest(contamination=max(0.01, (100 - threshold_pct) / 100.0), random_state=42)
                    iso.fit(values.reshape(-1, 1))
                    scores = -iso.decision_function(values.reshape(-1, 1))
                    score_name = "Anomaly Score (IF)"
                else:
                    std_v = float(np.std(values))
                    scores = np.abs((values - np.mean(values)) / (std_v if std_v > 1e-9 else 1.0))
                    score_name = "z-score"

                threshold_value = float(np.percentile(scores, threshold_pct))
                anomalies = scores > threshold_value
                anomaly_indices = np.where(anomalies)[0]

                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=values,
                        mode="lines",
                        name="Данные",
                        line=dict(color=line_color, width=1.2),
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=df.index[anomaly_indices],
                        y=values[anomaly_indices],
                        mode="markers",
                        name="Аномалии",
                        marker=dict(color="red", size=8, symbol="x"),
                    )
                )
                fig.update_layout(
                    title=f"Аномалии в {channel} (метод: {method}, порог {threshold_pct}% = {threshold_value:.4f})",
                    xaxis_title="Время",
                    yaxis_title="Значение",
                    hovermode="x unified",
                    height=460,
                    template=plotly_template,
                    xaxis=dict(showgrid=st.session_state.show_grid),
                    yaxis=dict(showgrid=st.session_state.show_grid),
                )
                st.plotly_chart(fig, use_container_width=True)

                st.subheader(f"Найдено аномалий: {len(anomaly_indices)} ({len(anomaly_indices) / len(df) * 100:.2f}%)")

                anomaly_df = pd.DataFrame(
                    {
                        "Время": df.index[anomaly_indices],
                        "Значение": values[anomaly_indices],
                        score_name: scores[anomaly_indices],
                    }
                )
                st.dataframe(anomaly_df, use_container_width=True)

                csv_bytes = anomaly_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Скачать таблицу аномалий",
                    csv_bytes,
                    "anomalies.csv",
                    "text/csv",
                )
        else:
            st.info("Выберите метод, порог и нажмите **«Найти аномалии»**.")
    else:
        st.warning("Данные не загружены.")


# ---------------------------------------------------------
# Страница 4: Настройки
# ---------------------------------------------------------
else:
    st.header("⚙️ Настройки")
    st.subheader("Параметры отображения")

    col1, col2 = st.columns(2)
    with col1:
        st.session_state.theme = st.selectbox(
            "Тема графиков:",
            ["Светлая", "Тёмная", "Системная"],
            index=["Светлая", "Тёмная", "Системная"].index(st.session_state.theme),
        )
        st.session_state.color_scheme = st.color_picker(
            "Основной цвет:",
            st.session_state.color_scheme,
        )
    with col2:
        st.session_state.show_grid = st.checkbox(
            "Показывать сетку",
            value=st.session_state.show_grid,
        )
        st.session_state.animate = st.checkbox(
            "Анимация графиков",
            value=st.session_state.animate,
        )

    st.subheader("Управление данными")
    if st.button("Очистить кэш"):
        st.cache_data.clear()
        st.success("Кэш очищен")

    st.markdown("---")
    st.subheader("Информация о системе и моделях")
    f_ok = "✅ найдена" if os.path.exists(FORECAST_MODEL_PATH) else "❌ не найдена"
    ae_ok = "✅ найдена" if os.path.exists(AE_MODEL_PATH) else "❌ не найдена"
    st.info(
        f"""
- Версия Streamlit: `{st.__version__}`
- Модель прогноза (ЛР №4): `lstm_forecast_model.h5` ({f_ok})
- Модель автоэнкодера (ЛР №5): `lstm_autoencoder_anomaly.h5` ({ae_ok})
- Время: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`
"""
    )
