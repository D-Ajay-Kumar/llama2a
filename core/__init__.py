# Core module for the multi-agent system
from .llm_client import OllamaClient
from .agent_base import AgentBase
from .task_manager import TaskManager

__all__ = ['OllamaClient', 'AgentBase', 'TaskManager']
