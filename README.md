# NER для русскоязычных новостей

Проект выделяет именованные сущности в новостных текстах. Тема и первичные экспериментальные результаты перенесены из ноутбука `Курсовая_NER_новости.ipynb`.

**Выбранная модель сервиса:** Natasha 1.6.0. В выполненном сравнении она получила наибольший micro exact-span F1 = **0.6646** на 93 тестовых документах NEREL. Это выбор по максимальному F1; модель не выделяет DATE, поэтому для сценариев, где даты обязательны, она не является универсальным решением.

## 1. Состав проекта

- `src/ner_news/` — FastAPI-сервис и Natasha inference.
- `configs/config.yaml` — раздельные настройки train/inference.
- `scripts/prepare_dataset.py` — загрузка корпуса и SHA-256 manifest.
- `scripts/log_notebook_results.py` — регистрация четырёх результатов исходного ноутбука в MLflow.
- `scripts/smoke_test.py` — проверка работающего контейнера.
- `tests/` — автоматические тесты API.
- `MODEL_CARD.md`, `DATASET_CARD.md`, `architecture.mmd` — карточки и схема.

## 2. Требования

- Python 3.11.x
- Docker Engine + Docker Compose plugin (для контейнерного запуска)
- Git

## 3. Установка локально

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.lock
pip install -e . --no-deps
```

## 4. Конфигурация

Скопируйте `.env.example` в `.env`. В проекте нет обязательных секретов. Реальный `.env` не коммитить. Параметры обучения и инференса разделены в `configs/config.yaml`; значения окружения можно переопределять переменными окружения.

## 5. Запуск тестов

```bash
pytest -q
```

## 6. Запуск API

```bash
uvicorn ner_news.api:app --app-dir src --host 127.0.0.1 --port 8000
```

Откройте:
- `GET http://127.0.0.1:8000/health`
- `POST http://127.0.0.1:8000/predict`
- `GET http://127.0.0.1:8000/docs`

Пример:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Сергей Лавров встретился с представителями ООН в Москве."}'
```

Ответ содержит `model_version` и массив сущностей с символьными границами `start`, `end`, `label`, `text`.

## 7. Docker

```bash
cp .env.example .env
docker compose build
docker compose up -d
python scripts/smoke_test.py
```

Остановить:

```bash
docker compose down
```

Базовый образ закреплён на `python:3.11.11-slim-bookworm`; контейнер работает от непривилегированного пользователя `appuser`.

## 8. Данные и экспериментальные результаты

Исходный ноутбук использует NEREL-v1.0 в BRAT-формате. В тестовой части было 93 документа. Из train 10% выделялось на validation с `random_state=42`; получено 671 train и 75 validation документов. Test не участвовал в обучении.

Для подготовки локальной копии корпуса:

```bash
python scripts/prepare_dataset.py
```

Скрипт создаёт `data/raw_v1.jsonl` и `data/flat_v1.jsonl`, а также `data/dataset_manifest.json` с SHA-256 архива, исходных файлов и обеих версий представления данных. Обратите внимание: исходный ноутбук загружает ветку `master`, а не commit-pinned архив. Для полностью строгой фиксации upstream-версии перед сдачей нужно записать commit SHA репозитория NEREL и заменить URL на архив этого commit. Данные не включены в Git.

Четыре сравнимых результата исходного notebook-эксперимента (micro exact-span):

| Модель | Precision | Recall | F1 |
|---|---:|---:|---:|
| Natasha | 0.7554 | 0.5933 | **0.6646** |
| spaCy | 0.7339 | 0.5921 | 0.6554 |
| RuBERT-tiny2, fine-tuned | 0.5706 | 0.6934 | 0.6260 |
| RuBERT-tiny-news | 0.4747 | 0.5395 | 0.5050 |

Зарегистрировать эти уже полученные результаты в локальном MLflow:

```bash
python scripts/log_notebook_results.py
mlflow ui --host 127.0.0.1 --port 5000
```

Это импорт результатов ноутбука, а не повторный запуск экспериментов. Чтобы получить новые run IDs, запустите скрипт; MLflow IDs и checksum-значения не следует придумывать заранее.

## 9. Версионирование

Рекомендуемый релизный процесс после проверки на своей машине:

```bash
git init
git branch -M main
git add .
git commit -m "Initial reproducible NER service"
git tag -a v1.0.0 -m "Course project v1.0.0"
git rev-parse HEAD
```

Для выполнения требования о ветках создайте рабочую ветку и слейте её в `main` через Pull/Merge Request. Tag и commit SHA появятся только после публикации вашего репозитория; они не могут быть созданы из архива автоматически.

## 10. Чек-лист перед сдачей

- [ ] Создан удалённый Git-репозиторий и доступен преподавателю.
- [ ] История содержит рабочую ветку и merge request.
- [ ] Установлены зависимости из lock-файла в чистом Python 3.11 окружении.
- [ ] `pytest -q` проходит.
- [ ] `docker compose build` успешно выполняется.
- [ ] `docker compose up -d` поднимает API; `/health`, `/predict`, `/docs` работают.
- [ ] Smoke-тест проходит, включая контролируемую ошибку.
- [ ] Зафиксирован upstream commit NEREL, сгенерирован manifest с SHA-256.
- [ ] Сохранены MLflow run IDs и доступен каталог `mlruns`/экспорт результатов.
- [ ] Записаны remote URL, tag и полный commit SHA.
- [ ] Записано демо 1–3 минуты и приложена ссылка.
- [ ] Финальный `REPORT.md` соответствует опубликованному commit.

## 11. Важное ограничение статуса

Этот архив содержит исходный код сервиса, тесты, Docker-конфигурацию и документацию. Он не содержит скачанный NEREL, веса дообученного RuBERT, созданный удалённый репозиторий, фактический Git tag/commit SHA, MLflow run IDs и демо-видео. Эти элементы требуют запуска и/или действий в вашем аккаунте и не должны изображаться как уже выполненные.
