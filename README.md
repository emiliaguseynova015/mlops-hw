# MLOps HW1: ML Pipeline and Docker

## Описание задачи
Проект предсказывает цену аренды жилья (задача регрессии) на основе данных из S3-хранилища. 
Включает в себя ноутбуки для исследования и построения пайплайна, скрипт для обучения модели и FastAPI сервис для получения предсказаний.

## Данные
Источник: S3 (Yandex Object Storage).
Бакет: mlops26-course-bucket
Ключ: prepared/train.csv

## Структура проекта
- notebooks/ — Jupyter ноутбуки (обучение и Pipeline).
- scr/train.py — скрипт для обучения модели в Docker.
- scr/api.py — приложение FastAPI для инференса.
- Dockerfile.train — Dockerfile для контейнера обучения.
- Dockerfile.api — Dockerfile для контейнера API.
- compose.yaml — файл Docker Compose для запуска обоих контейнеров.

## Настройка S3
Для работы необходимо передать следующие переменные окружения (создаются в файле .env в корне проекта):
- S3_ACCESS_KEY
- S3_SECRET_KEY
- S3_ENDPOINT
- S3_BUCKET
- S3_KEY

## Инструкция по запуску
1. Убедитесь, что Docker Desktop запущен.
2. Выполните команду в терминале: docker compose up --build
3. Дождитесь завершения обучения (контейнер train завершится) и запуска API (контейнер api).
4. API будет доступно по адресу: http://localhost:8000 (интерактивная документация: http://localhost:8000/docs).

## Пример запроса к API
Выполните в терминале:
curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"latitude\": 51.5, \"longitude\": -0.1, \"accommodates\": 2, \"bathrooms\": 1.0, \"bedrooms\": 1.0, \"beds\": 1.0, \"minimum_nights\": 1.0, \"neighbourhood_cleansed\": \"Westminster\", \"property_type\": \"Entire rental unit\", \"room_type\": \"Entire home/apt\"}"
