# MLOps HW1 + HW2: ML Pipeline, Docker, MLflow, Tests & CI

## Описание задачи
Проект предсказывает цену аренды жилья (задача регрессии) на основе данных из S3-хранилища.
Включает ноутбуки для исследования, построения пайплайна и логирования экспериментов, скрипт для обучения модели, FastAPI-сервис для инференса, набор тестов и CI.

## Данные
Источник: S3 (Yandex Object Storage).
Бакет: mlops26-course-bucket
Ключ: prepared/train.csv

Признаки: latitude, longitude, accommodates, bathrooms, bedrooms, beds, minimum_nights, neighbourhood_cleansed, property_type, room_type.
Целевая переменная: price.

## Структура проекта
- notebooks/ — Jupyter ноутбуки:
  - 01_training.ipynb — первичное обучение модели;
  - 02_pipeline.ipynb — построение sklearn.pipeline.Pipeline и сохранение model.pkl;
  - 03_mlflow.ipynb — логирование экспериментов в MLflow и сравнение запусков.
- scr/train.py — скрипт для обучения модели в Docker.
- scr/api.py — приложение FastAPI для инференса.
- tests/ — тесты pytest:
  - test_data.py — чтение и подготовка данных (включая mock S3);
  - test_pipeline.py — преобразования и количество предсказаний Pipeline;
  - test_serialization.py — сохранение/загрузка Pipeline через pickle;
  - test_api.py — POST /predict через FastAPI TestClient.
- .github/workflows/tests.yml — CI workflow GitHub Actions (запуск pytest).
- Dockerfile.train — Dockerfile для контейнера обучения.
- Dockerfile.api — Dockerfile для контейнера API.
- compose.yaml — файл Docker Compose для запуска обоих контейнеров.

## Настройка S3
Для работы необходимо передать следующие переменные окружения (создаются в файле .env в корне проекта или через Secrets в Colab):
- S3_ACCESS_KEY
- S3_SECRET_KEY
- S3_ENDPOINT
- S3_BUCKET
- S3_KEY

Ключи не коммитятся в Git и передаются только через переменные окружения.

## Инструкция по запуску (Docker Compose)
1. Убедитесь, что Docker Desktop запущен.
2. Выполните команду в терминале: docker compose up --build
3. Дождитесь завершения обучения (контейнер train завершится) и запуска API (контейнер api).
4. API будет доступно по адресу: http://localhost:8000 (интерактивная документация: http://localhost:8000/docs).

## Пример запроса к API
Выполните в терминале:
curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"latitude\": 51.5, \"longitude\": -0.1, \"accommodates\": 2, \"bathrooms\": 1.0, \"bedrooms\": 1.0, \"beds\": 1.0, \"minimum_nights\": 1.0, \"neighbourhood_cleansed\": \"Westminster\", \"property_type\": \"Entire rental unit\", \"room_type\": \"Entire home/apt\"}"

## MLflow (ДЗ2)
Ноутбук notebooks/03_mlflow.ipynb логирует эксперименты локально (mlruns/, mlflow.db, обе в .gitignore):
- гиперпараметры (n_estimators, max_depth, min_samples_leaf),
- метрики на тестовой выборке (rmse, r2),
- обученный Pipeline как артефакт запуска (mlflow.sklearn.log_model).

Проведено 3 запуска с разными гиперпараметрами; сравнение выводится в ноутбуке через mlflow.search_runs().

## Тесты (ДЗ2)
Запуск:
pytest -v
Тесты не требуют реального доступа к S3, Docker и полного обучения — используются небольшие данные и mock-объекты.

## CI: GitHub Actions (ДЗ2)
Workflow .github/workflows/tests.yml запускается при push и pull_request, устанавливает Python и зависимости и автоматически запускает pytest. CI не требует Docker, S3-секретов, MLflow-сервера или полного обучения модели.
