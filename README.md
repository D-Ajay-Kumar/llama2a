# Infinity - Multi-Agent AI Development System

A modular, hierarchical multi-agent AI development system that runs locally using Ollama LLMs.

## Overview

Infinity is an autonomous development system that:
- Reads project requirements from a file
- Creates detailed implementation plans
- Executes coding tasks automatically
- Can continuously improve itself (infinity mode)

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      CONTRACTOR                              │
│                   (Orchestrator Agent)                       │
│                                                              │
│   ┌──────────────────┐     ┌──────────────────┐            │
│   │   PLANNER        │     │   CODER          │            │
│   │   Agent          │────▶│   Agent          │            │
│   │                  │     │                  │            │
│   │ - Requirements   │     │ - Implements     │            │
│   │ - Architecture   │     │ - Creates files  │            │
│   │ - Task planning  │     │ - Modifies code  │            │
│   └──────────────────┘     └──────────────────┘            │
│                                                              │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    ┌───────────────────┐
                    │    OLLAMA LLM     │
                    │ deepseek-coder-v2 │
                    └───────────────────┘
```

## Project Structure

```
infinity/
├── agents/
│   ├── __init__.py
│   ├── contractor.py    # Main orchestrator
│   ├── planner.py       # Planning agent
│   └── coder.py         # Coding agent
├── core/
│   ├── __init__.py
│   ├── llm_client.py    # Ollama API client
│   ├── agent_base.py    # Base agent class
│   └── task_manager.py  # Task/checklist management
├── data/
│   ├── requirements.txt # Your project requirements
│   ├── checklist.json   # Current task checklist
│   └── logs/            # Execution logs
├── config.py            # Configuration
├── main.py              # Entry point
└── README.md
```

## Prerequisites

1. **Ollama** - Install from https://ollama.ai
2. **Python 3.9+**
3. **Required model**: `deepseek-coder-v2:16b`

### Install Ollama and Model

```bash
# Install Ollama (Linux)
curl -fsSL https://ollama.com/install.sh | sh

# Pull the required model
ollama pull deepseek-coder-v2:16b

# Start Ollama server
ollama serve
```

## Installation

```bash
# Clone or navigate to the project
cd infinity

# Install Python dependencies
pip install requests

# Verify Ollama is running
curl http://localhost:11434/api/tags
```

## Usage

### 1. Create Requirements File

Edit `data/requirements.txt` with your project requirements:

```
# My Project Requirements

Build a web scraper that:
- Fetches data from URLs
- Parses HTML content
- Saves results to JSON
```

### 2. Run the System

```bash
# Basic run
python main.py

# With infinity mode (continuous improvement)
python main.py --infinity

# With custom requirements file
python main.py --requirements path/to/requirements.txt

# Verbose output
python main.py --verbose
```

### 3. Monitor Progress

The system will:
1. Load your requirements
2. Generate an implementation plan
3. Execute tasks one by one
4. Report progress

Check `data/checklist.json` for current progress.

## Configuration

### Environment Variables

```bash
export INFINITY_MODE=true
export OLLAMA_MODEL=deepseek-coder-v2:16b
export OLLAMA_URL=http://localhost:11434
export LOG_LEVEL=DEBUG
```

### Config File

Create `config.json`:

```json
{
    "infinity": false,
    "project_root": ".",
    "requirements_file": "data/requirements.txt",
    "llm": {
        "model": "deepseek-coder-v2:16b",
        "base_url": "http://localhost:11434",
        "temperature": 0.7
    }
}
```

Run with config:
```bash
python main.py --config config.json
```

## Infinity Mode

When `infinity=true`, the system:
1. Completes all tasks in the checklist
2. Analyzes the current implementation
3. Generates improvement suggestions
4. Creates new tasks for improvements
5. Repeats indefinitely until stopped

Press `Ctrl+C` to stop gracefully.

## Extending the System

### Adding New Agents

1. Create new agent file in `agents/`:

```python
from core.agent_base import AgentBase, AgentContext, AgentResult

class TesterAgent(AgentBase):
    def __init__(self, llm_client, ...):
        super().__init__(
            name="Tester",
            role="Test Generator",
            llm_client=llm_client
        )
    
    def execute(self, context: AgentContext) -> AgentResult:
        # Implementation
        pass
```

2. Register in `agents/__init__.py`
3. Add to Contractor's agent registry

### Modifying LLM Prompts

Each agent has a `SYSTEM_PROMPT` that can be customized for better results.

## Troubleshooting

### Ollama Connection Error
```
Make sure Ollama is running:
ollama serve
```

### Model Not Found
```
Pull the required model:
ollama pull deepseek-coder-v2:16b
```

### Task Failures
Check `data/logs/` for detailed error logs.

## State Persistence

The system persists:
- Current checklist (`data/checklist.json`)
- Task logs (`data/logs/`)
- Generated plans (`data/project_plan.md`)

If the system restarts, it resumes from the saved state.

## License

MIT License
