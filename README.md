# Airbnb Price Prediction - ML/DL Ops Course Project

Учебный проект по дисциплине ML/DL Ops.

Проект реализует полный цикл машинного обучения: от получения данных из S3 и обучения модели до контейнеризации и развертывания REST API.

Основная цель проекта - воспроизводимость обучения, сериализация модели, контейнеризация и автоматизация запуска ML-сервиса.

## Быстрый запуск

### Требования

- Git
- Docker
- Docker Compose
- Доступ к S3 Object Storage

### Настройка

Клонируйте репозиторий и перейдите в его директорию.

Создайте локальный файл `.env` на основе `.env.example`.

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Linux / macOS:

```bash
cp .env.example .env
```

Заполните `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` действительными ключами доступа к S3 хранилищу.

### Запуск проекта

```bash
docker compose up --build
```

Docker Compose автоматически:

1. Собирает образы сервисов train и api.
2. Загружает исходные данные из S3.
3. Обучает sklearn Pipeline.
4. Рассчитывает метрики на тестовой выборке.
5. Сохраняет модель в общий Docker Volume.
6. Завершает контейнер обучения с кодом 0.
7. Запускает API и загружает сохраненную модель.

Документация API доступна по адресу:

http://localhost:8000/docs

Проверка состояния сервиса:

http://localhost:8000/health

## Архитектура

```mermaid
flowchart TD
    S3["Yandex Object Storage"]
    ENV["Local .env"]
    TRAIN["Docker: train"]
    VOLUME["Docker Volume: model_artifacts"]
    API["Docker: api / FastAPI"]
    CLIENT["HTTP Client"]

    S3 --> TRAIN
    ENV --> TRAIN
    TRAIN -->|"Save model.pkl"| VOLUME
    VOLUME -->|"Load model.pkl, read-only"| API
    TRAIN -.->|"Successful completion"| API
    CLIENT <-->|"HTTP / JSON"| API
```

Сервис train выполняет Batch-обучение и завершается после сохранения модели.

Сервис api запускается только после успешного завершения train благодаря условию `service_completed_successfully`.

API загружает модель при старте и не выполняет повторное обучение.

## Источник данных

Используются данные Airbnb, размещенные в Yandex Object Storage.

- Bucket: `mlops26-course-bucket`
- Object key: `prepared/listings.csv`
- Endpoint: `https://storage.yandexcloud.net`
- Region: `ru-central1`

Данные загружаются напрямую из S3 с помощью boto3.

Размер использованного датасета: 20 151 строк, 13 столбцов.

## Модель

Задача машинного обучения - регрессия: предсказание стоимости аренды жилья.

Алгоритм: `LinearRegression`.

Числовые признаки:

- `accommodates` — количество гостей;
- `bedrooms` — количество спален;
- `beds` — количество кроватей.

Категориальный признак:

- `room_type` — тип жилья.

Целевая переменная: `price`.

## Предобработка

Для числовых признаков используется SimpleImputer со стратегией median.

Для категориального признака используются SimpleImputer со стратегией most_frequent и OneHotEncoder с `handle_unknown="ignore"`.

Преобразования объединены с помощью ColumnTransformer.

Предобработка и модель входят в единый sklearn Pipeline.

Данные разделяются на train и test в пропорции 80/20 с `random_state=42`. Все обучаемые преобразования настраиваются только на тренировочной выборке.

## Метрики

| Метрика | Значение |
|---|---:|
| MAE | 121.01 |
| RMSE | 337.08 |
| R² | 0.1281 |

Модель является базовой. Максимизация качества предсказаний не является основной целью проекта.

## REST API

| Метод | Эндпоинт | Назначение |
|---|---|---|
| GET | `/` | Информация о сервисе |
| GET | `/health` | Проверка работоспособности |
| POST | `/predict` | Предсказание цены |
| GET | `/docs` | Swagger UI |

### Пример запроса

POST `/predict`

```json
{
  "accommodates": 4,
  "bedrooms": 2,
  "beds": 2,
  "room_type": "Entire home/apt"
}
```

Пример запроса через curl:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"accommodates":4,"bedrooms":2,"beds":2,"room_type":"Entire home/apt"}'
```

Пример для Windows PowerShell:

```powershell
$body = @{
    accommodates = 4
    bedrooms = 2
    beds = 2
    room_type = "Entire home/apt"
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://localhost:8000/predict" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

Ожидаемый ответ для использованного датасета:

```json
{
  "predicted_price": 320.04
}
```

API выполняет валидацию входных данных с помощью Pydantic.

Поля bedrooms и beds могут принимать null. Пропуски обрабатываются сохраненным Pipeline.

Некорректные запросы отклоняются с HTTP-статусом 422.

## Структура проекта

```text
airbnb-mlops/
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── train.py
│   └── api.py
├── 01_read_data.ipynb
├── 01_training.ipynb
├── 02_pipeline.ipynb
├── Dockerfile.train
├── Dockerfile.api
├── compose.yaml
├── requirements.txt
├── .env.example
├── .gitignore
├── .dockerignore
└── README.md
```

## Jupyter Notebooks

- `01_read_data.ipynb` — чтение данных из S3 и демонстрация локального fallback.
- `01_training.ipynb` — подготовка данных, обучение базовой модели и оценка качества.
- `02_pipeline.ipynb` — создание sklearn Pipeline, сериализация, загрузка и проверка предсказаний.

Для локального запуска используется Python 3.11.9.

Создание виртуального окружения:

```bash
python -m venv .venv
```

Активация в Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Активация в Linux / macOS:

```bash
source .venv/bin/activate
```

Установка зависимостей:

```bash
python -m pip install -r requirements.txt
```

После настройки `.env` откройте соответствующий ноутбук, выберите Kernel из `.venv` и выполните все ячейки.

## Локальное обучение

```bash
python -m src.train
```

Скрипт загружает данные из S3, выполняет подготовку данных, обучает Pipeline, рассчитывает метрики и сохраняет артефакт в `artifacts/model.pkl`.

Локальный запуск API после обучения:

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

## Хранение модели

Обученный Pipeline сериализуется с помощью pickle.

В Docker модель сохраняется в `/artifacts/model.pkl` внутри именованного Volume `model_artifacts`.

Оба контейнера используют общий Volume. Для API он подключается в режиме read-only.

Артефакт модели не хранится в Git и создается автоматически при обучении.

## Управление Docker Compose

Просмотр состояния сервисов:

```bash
docker compose ps -a
```

Просмотр логов:

```bash
docker compose logs train
docker compose logs api
```

Остановка и удаление контейнеров с сохранением модели:

```bash
docker compose down
```

Полное удаление контейнеров и Volume проекта:

```bash
docker compose down -v
```

Последняя команда удаляет обученную модель из Docker Volume.

Для повторного запуска с нуля:

```bash
docker compose up --build
```

## Безопасность

- Ключи доступа к S3 передаются через переменные окружения.
- Файл `.env` исключен из Git и контекста сборки Docker.
- Сервис API не получает ключи доступа к S3.
- Volume модели подключается к API в режиме read-only.
- Исходные данные и бинарные артефакты не хранятся в Git.

## Этапы реализации

- [x] Настройка GitHub-репозитория и чтение S3.
- [x] Обучение базовой ML-модели.
- [x] Создание воспроизводимого sklearn Pipeline.
- [x] Контейнеризация Batch-обучения.
- [x] Реализация FastAPI и Docker Compose.

Каждый этап реализуется в отдельной Git-ветке с последующим Pull Request и слиянием в main.

## Используемые технологии

Python, pandas, NumPy, scikit-learn, boto3, Jupyter Notebook, pickle, FastAPI, Pydantic, Uvicorn, Docker, Docker Compose, Git и GitHub.




## ДЗ2. Регистрация экспериментов с MLflow

Ноутбук: `03_mlflow.ipynb`.

Для установки дополнительных зависимостей:

```bash
pip install -r requirements-dev.txt
```

Эксперименты выполняются локально с использованием MLflow
и SQLite. Для получения исходных данных используются
настройки доступа к S3 из ДЗ1.

Для воспроизведения экспериментов необходимо запустить
все ячейки ноутбука.

Реализовано:

- логирование гиперпараметров;
- логирование MAE, RMSE и R^2;
- сохранение обученных пайплайнов как артефактов;
- сравнение LinearRegression и двух конфигураций Ridge;
- проверка сохраненных артефактов.

Локальная база MLflow и артефакты исключены из Git.
Результаты сравнения сохранены в выводах ноутбука.


## ДЗ2. Автоматическое тестирование

Для запуска тестов необходимо установить дополнительные
зависимости:

```bash
pip install -r requirements-dev.txt
```

Запуск тестов:

```bash
pytest
```

Реализовано 10 автоматических тестов:

- чтение данных из S3 с использованием Mock;
- предварительная обработка данных;
- преобразование признаков и обработка пропусков;
- количество и корректность предсказаний Pipeline;
- сохранение и загрузка обученного Pipeline;
- тестирование POST /predict и GET /health;
- валидация входных данных API.

Тесты используют синтетические данные, временные файлы
и mock-объекты. Доступ к S3, запуск Docker и обучение
на полном датасете не требуется.

Результат локальной проверки: 10 из 10 тестов пройдены.


## ДЗ2. Continuous Integration

Для автоматической проверки проекта используется
GitHub Actions.

Конфигурация workflow: `.github/workflows/tests.yml`.

Workflow запускается при push и pull_request.

Этапы CI:

1. Получение исходного кода из репозитория.
2. Настройка Python 3.11.9.
3. Установка зависимостей с кешированием.
4. Проверка совместимости зависимостей.
5. Автоматический запуск pytest.

CI работает без Docker, S3-секретов, MLflow-сервера
и обучения модели на полном датасете.



## ДЗ2. Streamlit — анализ предсказаний

Приложение для интерактивного анализа результатов инференса.

### Запуск

```bash
pip install -r requirements-dev.txt
streamlit run app.py
```

### Функциональность

- Загрузка CSV с предсказаниями.
- Выбор столбца с предсказаниями.
- Отображение количества объектов и описательных статистик.
- Интерактивная гистограмма распределения.
- Boxplot.
- Сравнение базовой и новой выборок.

### Демонстрационные данные

В директории `examples/` находятся два CSV:

- `baseline_predictions.csv` — 300 объектов;
- `new_predictions.csv` — 200 объектов.

Предсказания получены с помощью обученного Pipeline
на синтетических входных данных с различным составом
объектов.

Для анализа собственных данных необходимо загрузить CSV
с числовым столбцом предсказаний, например `predicted_price`.

Для повторной генерации демонстрационных данных
при наличии обученной модели:

```bash
python -m src.generate_prediction_csv
```

Приложение не требует доступа к S3, работающего API
или Docker.

Сравнение распределений предсказаний позволяет обнаруживать
изменения в результатах инференса. Для оценки качества
модели необходимы истинные значения целевой переменной.