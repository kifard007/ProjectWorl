# Лабораторная работа №6: Дашборд для визуализации результатов анализа

Интерактивный дашборд на **Streamlit + Plotly** для телеметрии NASA SMAP.
Объединяет результаты ЛР №4 (прогноз LSTM) и ЛР №5 (детектор аномалий LSTM-автоэнкодер).

## Структура

```text
Lab_06_Dashboard/
├── app.py                 # Streamlit-приложение (4 страницы)
├── requirements.txt
├── Dockerfile
├── demo_telemetry.csv     # демо-данные SMAP: 2 500 строк × 25 каналов
├── models/
│   ├── lstm_forecast_model.h5          # модель прогноза (вход 50×1)
│   └── lstm_autoencoder_anomaly.h5     # автоэнкодер (вход 50×25)
├── screenshots/           # скриншоты 4 страниц
├── Lab_06_Dashboard.ipynb # отчёт: архитектура, проверка моделей, ответы на вопросы
└── README.md
```

## Страницы

| Страница | Что делает |
|---|---|
| Обзор | KPI-метрики, график канала, `describe()` |
| Прогнозы | LSTM / линейный тренд / скользящее среднее, горизонт 1–100 шагов |
| Аномалии | LSTM-AE / Isolation Forest / z-score, порог-процентиль, таблица, экспорт CSV |
| Настройки | тема, цвет, сетка, очистка кэша, статус моделей |

## Запуск

```bash
cd Labs/Lab_06_Dashboard
pip install -r requirements.txt
streamlit run app.py
```

Открыть http://localhost:8501. Можно загрузить свой CSV (первый столбец — время).

Docker:

```bash
docker build -t satellite-dashboard .
docker run -p 8501:8501 satellite-dashboard
```
