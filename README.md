# Домашнее задание № 3

## Отчёт: https://github.com/rinaptt/nimbus-support-hw3/blob/main/reports/REPORT.md

## Структура проекта

```text
nimbus-support-hw3
├── conf/                                       # Конфигурации экспериментов и параметров (Hydra)
│   ├── config.yaml                             # Корневая конфигурация, объединяющая группы параметров
│   ├── data/
│   │   └── default.yaml                        # Пути к файлам базы знаний, стартового состояния, сценариев
│   ├── evaluation/
│   │   └── default.yaml                        # Список 12 оценочных сценариев и параметры нагрузочного теста
│   ├── model/
│   │   └── default.yaml                        # Параметры для LLM и модели для получения эмбеддингов
│   ├── preset/
│   │   ├── baseline.yaml                       # Базовая конфигурация: векторный поиск (lexical_weight: 0.0)
│   │   └── candidate.yaml                      # Кандидат: учёт лексического совпадения при переранжировании (lexical_weight: 0.35)
│   ├── retrieval/
│   │   └── default.yaml                        # Параметры для RAG
│   └── runtime/
│       └── default.yaml                        # Лимиты (параллелизм, таймауты, количество вызовов инструментов и др.)
├── data/                                       # Исходные данные и тестовые наборы
│   ├── cases_dev.jsonl                         # 24 сценария для разработки
│   ├── cases_eval.jsonl                        # 24 оценочных сценария
│   ├── knowledge.jsonl                         # Документы базы знаний
│   └── service_state.json                      # Начальное состояние аккаунтов и обращений
├── nimbus/                                     # Исходный код приложения
│   ├── agent/
│   │   ├── embeddings.py                       # Локальный расчёт эмбеддингов (fastembed) и mock-режим
│   │   ├── engine.py                           # Вызов инструментов, SSE-стриминг
│   │   └── retrieval.py                        # RAG, память и черновики тикетов
│   ├── api/                                    # Сервисы (FastAPI)
│   │   ├── agent.py                            # API агента
│   │   └── domain.py                           # Доменное API
│   ├── core/                                   # Базовые модели и безопасность
│   │   ├── config.py                           # Загрузка конфигурации Hydra и переменных окружения
│   │   ├── enums.py                            # Перечисления сервисов, приоритетов и статусов
│   │   ├── schemas.py                          # Pydantic-схемы входных/выходных данных
│   │   ├── security.py                         # Проверка токенов авторизации
│   │   └── tools.json                          # JSON-схемы инструментов, передаваемые в LLM
│   └── storage/                                # Слой работы с PostgreSQL + pgvector
│   │   ├── db.py                               # Подключение к БД и инициализация таблиц/расширений
│   │   └── models.py                           # Модели SQLAlchemy
│   ├── client.py                               # CLI-клиент для взаимодействия с агентом из терминала
│   ├── evaluate.py                             # Скрипт запуска оценочных сценариев (eval) и нагрузочных тестов (load)
│   └── seed.py                                 # Загрузка и индексация базы знаний и стартового состояния в базе данных
├── prompts/
│   └── system.md                               # Системный промпт для LLM
├── reports/
│   └── REPORT.md                               # Итоговый отчёт
├── results/                                    # Результаты экспериментов
│   ├── dev_eval_results.tar.gz                 # Архив с выполненными сценариями dev_baseline.json, eval_baseline.json и eval_candidate.json
│   ├── load_baseline_c1.json                   # Замеры нагрузки при параллелизме 1
│   ├── load_baseline_c4.json                   # Замеры нагрузки при параллелизме 4
│   ├── load_baseline_c8.json                   # Замеры нагрузки при параллелизме 8
│   ├── trace_baseline_lost_write_recovery.json # Трасса восстановления после потери ответа (eval-17)
│   └── trace_baseline_rag_answer.json          # Трасса ответа с цитированием источника (eval-01)
├── tests/
│   └── test_contracts.py                       # Контрактные тесты
├── tools/
│   └── validate_data.py                        # Скрипт для проверки исходных данных из директории data/
├── docker-compose.yaml                         # Сервисы postgres, domain и agent
├── .dockerignore
├── Dockerfile                                  # Инструкция сборки образа приложения (Python 3.12 + uv)
├── .gitignore
├── .env.example                                # Шаблон с переменными окружения
├── Makefile                                    # Основные команды проекта (up, seed, test, eval, load, clean и др.)
├── README.md                                   # Структура репозитория и ссылка на отчёт
├── .python-version
├── pyproject.toml                              # Зависимости проекта
└── uv.lock                                     # Зафиксированные версии всех пакетов Python
```
