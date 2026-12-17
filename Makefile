.PHONY: help env up health seed rebuild-memory test release-check eval load down clean
.DEFAULT_GOAL := help

CONFIG ?= baseline
CONCURRENCY ?= 4

help: ## Показать список доступных команд
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-16s\033[0m %s\n", $$1, $$2}'

env: ## Создать .env из .env.example при отсутствии
	@test -f .env || cp .env.example .env

up: env ## Собрать и поднять основной стенд (пример: make up CONFIG=candidate)
	CONFIG=$(CONFIG) docker compose up -d --build --wait

health: ## Проверить PostgreSQL, pgvector, HTTP API и доступность LLM
	@docker compose ps
	@PORT=$$(grep -E '^AGENT_PORT=' .env 2>/dev/null | cut -d '=' -f2); \
	curl -s http://localhost:$${PORT:-8000}/health/deps | python3 -m json.tool

seed: ## Загрузить исходные данные и индекс (новые обращения сохраняются)
	docker compose exec -T agent python -m nimbus.seed seed

rebuild-memory: ## Пересоздать недостающие векторы из текущих фактов и удалить устаревшие записи индекса
	docker compose exec -T agent python -m nimbus.seed rebuild-memory

test: ## Запустить контрактные тесты с имитатором и отдельной базой данных (проект nimbusdesk-contract)
	POSTGRES_PORT=0 DOMAIN_PORT=18001 AGENT_PORT=18000 docker compose -p nimbusdesk-contract run --rm -e EMBEDDING_MODE=mock agent python -m pytest tests/ -v \
	-o asyncio_mode=auto -o asyncio_default_fixture_loop_scope=module -o asyncio_default_test_loop_scope=module

release-check: test ## Автоматическая проверка перед выпуском

eval: ## Выполнить 12 зафиксированных оценочных сценариев (CONFIG=baseline или candidate)
	CONFIG=$(CONFIG) docker compose up -d --wait agent
	docker compose exec -T -e CONFIG=$(CONFIG) agent python -m nimbus.evaluate eval

load: ## Запустить нагрузочное тестирование для выбранной конфигурации (CONCURRENCY=1/4/8)
	CONFIG=$(CONFIG) docker compose up -d --wait agent
	docker compose exec -T -e CONFIG=$(CONFIG) agent python -m nimbus.evaluate load --concurrency=$(CONCURRENCY)

down: ## Остановить основной стенд без удаления данных
	docker compose down

clean: ## Удалить контейнеры, образы agent и domain, тома основного и тестового Compose-проектов, очистить results/
	docker compose down -v --remove-orphans --rmi local
	docker compose -p nimbusdesk-contract down -v --remove-orphans --rmi local
	rm -rf results/*
