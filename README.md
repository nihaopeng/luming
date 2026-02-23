# Digital Companion & Assistant System

A digital companion and assistant system based on Agent Skills standard, featuring memory, persona, event, and skills subsystems with command-line interaction.

## Features

- **Memory System**: Short-term and long-term memory with ChromaDB integration
- **Persona System**: Multi-dimensional emotional state quantification
- **Event System**: Event bus for triggering agent responses
- **Skills System**: File-system based skill discovery following Agent Skills standard
- **Command-line Interface**: Interactive CLI for user interaction
- **Multi-model Support**: DeepSeek, Minimax, Ollama, and other LLM integrations
- **System Notifications**: Linux wall and Windows notification support

## Architecture

The system follows a modular layered architecture:

```
digital-companion/
├── core/           # Core subsystems
│   ├── memory/     # Memory subsystem (short-term + long-term)
│   ├── persona/    # Persona subsystem (emotional state)
│   ├── event/      # Event subsystem (event bus)
│   └── skills/     # Skills subsystem (Agent Skills standard)
├── interaction/    # User interaction layer
│   ├── cli/        # Command-line interface
│   └── notification/ # System notifications
├── application/    # Application layer
│   ├── scheduler/  # System scheduler
│   ├── prompt/     # Prompt management
│   └── orchestrator/ # Skills orchestration
├── config/         # Configuration management
├── tests/          # Test suite
└── skills/         # Example skills directory
```

## Installation

### Prerequisites

- Python 3.8 or higher
- Git

### Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd digital-companion
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   pip install -r requirements-dev.txt  # For development
   ```

4. Install as a package (optional):
   ```bash
   pip install -e .
   ```

## Configuration

1. Copy the example configuration files:
   ```bash
   cp .env.example .env
   cp config/config.yaml.example config/config.yaml
   ```

2. Edit `.env` file with your API keys:
   ```env
   # DeepSeek API (provided for testing)
   DEEPSEEK_API_KEY=sk-1f85de5d4cca4d66a0f6d659864bac81
   DEEPSEEK_API_BASE=https://api.deepseek.com
   
   # Minimax API (optional)
   # MINIMAX_API_KEY=your_minimax_api_key
   
   # Ollama (optional, for local models)
   # OLLAMA_BASE_URL=http://localhost:11434
   ```

3. Configure `config/config.yaml` for your preferences.

## Usage

### Starting the CLI

```bash
# If installed as a package
digital-companion

# Or directly from source
python -m interaction.cli.main
```

### Basic Commands

```
> help
Available commands:
  chat [message]    - Start a conversation
  memory            - View memory status
  persona           - View persona state
  skills            - List available skills
  events            - View recent events
  config            - Manage configuration
  exit              - Exit the application
```

### Example Skills

Skills are stored in `~/.digital-companion/skills/` directory. Each skill is a folder containing a `SKILL.md` file and related resources.

Example skill structure:
```
~/.digital-companion/skills/weather/
├── SKILL.md
├── api_reference.md
└── examples/
    └── weather_query.py
```

## Development

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=core --cov=interaction --cov=application --cov-report=html

# Run specific test file
pytest tests/test_memory.py -v
```

### Code Quality

```bash
# Format code
black .

# Lint code
flake8

# Type checking
mypy .

# Run pre-commit hooks
pre-commit run --all-files
```

### Adding New Skills

1. Create a skill folder in `~/.digital-companion/skills/` or `skills/` directory
2. Add a `SKILL.md` file following the Agent Skills standard
3. The system will automatically discover and load the skill

Example `SKILL.md`:
```markdown
---
name: weather
description: Get current weather information for a location
---

# Weather Skill

Get current weather conditions and forecasts for any location.

## Usage
- Ask about current weather: "What's the weather in Tokyo?"
- Get forecast: "What's the forecast for New York tomorrow?"

## Implementation
Uses OpenWeatherMap API to fetch weather data.
```

## Project Structure Details

### Core Subsystems

- **Memory**: Manages short-term (text-based) and long-term (ChromaDB) memory
- **Persona**: Tracks emotional state across multiple dimensions (talkativeness, warmth, humor, etc.)
- **Event**: Handles event creation, triggering, and processing
- **Skills**: Discovers, loads, and executes skills following Agent Skills standard

### Interaction Layer

- **CLI**: Command-line interface for user interaction
- **Notification**: System notifications (Linux wall / Windows notifications)

### Application Layer

- **Scheduler**: Coordinates system components and workflow
- **Prompt Manager**: Assembles prompts from memory, persona, context, and events
- **Orchestrator**: Manages skill execution and result processing

## License

MIT License

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## Acknowledgments

- Based on Anthropic's Agent Skills standard
- Inspired by modern AI assistant architectures
- Built with Python and love ❤️