"""
Configuration module for the Infinity multi-agent system.
"""

import os
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path


@dataclass
class LLMConfig:
    """Configuration for the LLM client."""
    model: str = "deepseek-coder-v2:16b"
    base_url: str = "http://localhost:11434"
    timeout: int = 300
    temperature: float = 0.7
    top_p: float = 0.9


@dataclass
class AgentConfig:
    """Configuration for individual agents."""
    max_retries: int = 3
    retry_delay: float = 1.0
    timeout: int = 300


@dataclass
class SystemConfig:
    """Main system configuration."""
    # Infinity mode - when True, system continues improving after completion
    infinity: bool = False
    
    # Paths
    project_root: str = "."
    data_dir: str = "data"
    requirements_file: str = "data/requirements.txt"
    
    # Execution settings
    max_task_retries: int = 3
    check_interval: float = 1.0
    auto_restart_failed: bool = True
    
    # Logging
    log_level: str = "INFO"
    log_to_file: bool = True
    log_file: str = "data/logs/infinity.log"
    
    # LLM configuration
    llm: LLMConfig = field(default_factory=LLMConfig)
    
    # Agent configuration
    agents: AgentConfig = field(default_factory=AgentConfig)
    
    @classmethod
    def from_env(cls) -> "SystemConfig":
        """Create configuration from environment variables."""
        config = cls()
        
        # Override with environment variables if set
        config.infinity = os.getenv("INFINITY_MODE", "false").lower() == "true"
        config.llm.model = os.getenv("OLLAMA_MODEL", config.llm.model)
        config.llm.base_url = os.getenv("OLLAMA_URL", config.llm.base_url)
        config.requirements_file = os.getenv("REQUIREMENTS_FILE", config.requirements_file)
        config.log_level = os.getenv("LOG_LEVEL", config.log_level)
        
        return config
    
    @classmethod
    def from_file(cls, filepath: str) -> "SystemConfig":
        """Load configuration from a JSON file."""
        import json
        
        with open(filepath) as f:
            data = json.load(f)
        
        config = cls()
        
        # Update with file values
        for key, value in data.items():
            if hasattr(config, key):
                if key == "llm":
                    config.llm = LLMConfig(**value)
                elif key == "agents":
                    config.agents = AgentConfig(**value)
                else:
                    setattr(config, key, value)
        
        return config
    
    def save(self, filepath: str):
        """Save configuration to a JSON file."""
        import json
        from dataclasses import asdict
        
        with open(filepath, 'w') as f:
            json.dump(asdict(self), f, indent=2)
    
    def validate(self) -> bool:
        """Validate configuration settings."""
        valid = True
        
        # Check required paths
        if not Path(self.project_root).exists():
            print(f"Warning: Project root does not exist: {self.project_root}")
        
        # Ensure data directory exists
        data_path = Path(self.project_root) / self.data_dir
        data_path.mkdir(parents=True, exist_ok=True)
        
        # Ensure logs directory exists
        log_dir = Path(self.project_root) / "data" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        
        return valid


# Default configuration instance
DEFAULT_CONFIG = SystemConfig()


def get_config(config_file: Optional[str] = None) -> SystemConfig:
    """
    Get system configuration.
    
    Priority:
    1. Config file if provided
    2. Environment variables
    3. Default values
    """
    if config_file and Path(config_file).exists():
        config = SystemConfig.from_file(config_file)
    else:
        config = SystemConfig.from_env()
    
    config.validate()
    return config
