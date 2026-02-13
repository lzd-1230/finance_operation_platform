.PHONY: help agent agent-next agent-complete agent-list agent-loop agent-loop-n test lint init clean

# Detect OS
ifeq ($(OS),Windows_NT)
    PYTHON := python
    IS_WINDOWS := 1
else
    PYTHON := python3
    IS_WINDOWS := 0
endif

help:
	@echo "Long-running Agent Automation Commands"
	@echo ""
	@echo "Usage: make [target] [arguments]"
	@echo ""
	@echo "Available targets:"
	@echo "  agent              Show next task"
	@echo "  agent-next        Complete current task and continue"
	@echo "  agent-complete     Mark task as completed"
	@echo "  agent-list        List all tasks"
	@echo "  agent-loop        Interactive loop for all pending tasks"
	@echo "  agent-loop-n      Auto loop for N tasks"
	@echo "  test              Run backend tests"
	@echo "  lint              Run frontend linting"
	@echo "  init              Run initialization scripts"
	@echo "  clean             Clean temporary files"

agent:
	@echo "========================================="
	@echo "  Long-running Agent - Next Task"
	@echo "========================================="
	@echo ""
	@$(PYTHON) .claude/long-running/feature_manager.py status

agent-next:
	@if [ -n "$(ID)" ]; then \
		$(PYTHON) .claude/long-running/feature_manager.py update-status $(ID) completed && \
		echo "" && echo "Continue to next task..." && echo "" && \
		$(MAKE) agent; \
	else \
		read -p "Enter task ID to complete: " task_id; \
		$(PYTHON) .claude/long-running/feature_manager.py update-status $$task_id completed && \
		echo "" && echo "Continue to next task..." && echo "" && \
		$(MAKE) agent; \
	fi

agent-complete:
	@read -p "Enter task ID to complete: " task_id; \
	$(PYTHON) .claude/long-running/feature_manager.py update-status $$task_id completed
	@echo ""
	@echo "Task $$task_id marked as completed"
	@echo ""
	@$(MAKE) agent

agent-list:
	@echo "========================================="
	@echo "  Long-running Agent - All Tasks"
	@echo "========================================="
	@echo ""
	@$(PYTHON) .claude/long-running/feature_manager.py status

agent-loop:
	@echo "========================================="
	@echo "  Long-running Agent - Loop Mode"
	@echo "========================================="
	@echo ""
	@echo "Press Ctrl+C to exit loop anytime"
	@echo ""
	@while true; do \
		next_task=$$($(PYTHON) .claude/long-running/feature_manager.py next); \
		if [ -z "$$next_task" ]; then \
			echo "" && echo "All tasks completed!" && break; \
		fi; \
		echo "" && echo "Current task: $$next_task"; \
		read -p "Press Enter to handle this task, or Ctrl+C to exit..." dummy; \
		echo "" && echo "Processing task: $$next_task..." && echo ""; \
		read -p "Press Enter when complete..." dummy; \
		$(PYTHON) .claude/long-running/feature_manager.py update-status $$next_task completed; \
		echo "Task $$next_task completed"; \
	done

agent-loop-n:
	@if [ -z "$(N)" ]; then \
		echo "Error: Please specify task count"; \
		echo "Usage: make agent-loop-n N=3"; \
		exit 1; \
	fi
	@echo "========================================="
	@echo "  Long-running Agent - Auto Loop Mode"
	@echo "========================================="
	@echo ""
	@echo "Will auto process $(N) tasks"
	@echo ""
	@./scripts/start-agent.sh --task-count=$(N)

test:
	@echo "Running backend tests..."
	@echo ""
	@cd backend && pytest tests/ -v

test-unit:
	@echo "Running unit tests..."
	@echo ""
	@cd backend && pytest tests/training/ -v

test-integration:
	@echo "Running integration tests..."
	@echo ""
	@cd backend && pytest tests/integration/ -v

lint:
	@echo "Running frontend linting..."
	@echo ""
	@cd frontend && npm run lint

lint-fix:
	@echo "Auto fixing lint issues..."
	@echo ""
	@cd frontend && npm run lint:fix

type-check:
	@echo "Running TypeScript type check..."
	@echo ""
	@cd frontend && npm run type-check

build-frontend:
	@echo "Building frontend..."
	@echo ""
	@cd frontend && npm run build

init:
	@echo "Running initialization scripts..."
	@echo ""
	@bash .claude/long-running/init.sh

clean:
	@echo "Cleaning temporary files..."
	@find . -type f -name "*.pyc" -delete
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	@rm -rf frontend/dist
	@rm -rf frontend/.vite
	@echo "Clean completed"

status:
	@echo "Git Status:"
	@echo ""
	@git status --short
	@echo ""
	@echo "Recent commits:"
	@git log --oneline -5

commit:
	@read -p "Enter commit message: " msg; \
	git add -A; \
	git commit -m "$$msg"; \
	echo ""; \
	echo "Commit completed"

push:
	@echo "Pushing to remote repository..."
	@echo ""
	@git push

stats:
	@echo "Project Statistics:"
	@echo ""
	@echo "Lines of code:"
	@find . -name "*.py" -not -path "*/venv/*" -not -path "*/node_modules/*" | xargs wc -l | tail -1
	@echo ""
	@echo "Feature statistics:"
	@$(PYTHON) .claude/long-running/feature_manager.py status
