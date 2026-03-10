"""
Agent Base - Abstract base class for all agents in the system.
Provides common functionality for agent lifecycle, communication, and state management.
"""

import logging
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional, Dict, Any, List
from pathlib import Path

from .llm_client import OllamaClient, LLMResponse


logger = logging.getLogger(__name__)


class AgentStatus(Enum):
    """Possible states of an agent."""
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    WAITING = "waiting"
    STOPPED = "stopped"


@dataclass
class AgentResult:
    """Result returned by an agent after execution."""
    success: bool
    output: Any
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    execution_time: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass 
class AgentContext:
    """Context information passed to an agent for execution."""
    task: str
    inputs: Dict[str, Any] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)
    project_root: Optional[str] = None
    additional_context: Dict[str, Any] = field(default_factory=dict)


class AgentBase(ABC):
    """
    Abstract base class for all agents in the multi-agent system.
    
    Each agent has:
    - A unique name and role
    - Access to the LLM client
    - State management capabilities
    - Logging
    - Error handling
    
    Subclasses must implement the `execute` method.
    """
    
    def __init__(
        self,
        name: str,
        role: str,
        llm_client: OllamaClient,
        system_prompt: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        """
        Initialize the agent.
        
        Args:
            name: Unique name of the agent
            role: Role description of the agent
            llm_client: Shared Ollama client instance
            system_prompt: System prompt for the agent
            max_retries: Maximum retries on failure
            retry_delay: Delay between retries in seconds
        """
        self.name = name
        self.role = role
        self.llm_client = llm_client
        self.system_prompt = system_prompt or self._default_system_prompt()
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        
        self.status = AgentStatus.IDLE
        self.last_result: Optional[AgentResult] = None
        self.execution_count = 0
        self.total_execution_time = 0.0
        
        self._logger = logging.getLogger(f"agent.{name}")
        self._logger.info(f"Agent '{name}' initialized with role: {role}")
    
    def _default_system_prompt(self) -> str:
        """Generate default system prompt for the agent."""
        return f"""You are {self.name}, an AI agent with the following role: {self.role}

Your responsibilities:
- Execute tasks assigned to you efficiently
- Provide clear, structured outputs
- Report any errors or blockers
- Follow instructions precisely

Always respond with well-structured, actionable output."""
    
    @abstractmethod
    def execute(self, context: AgentContext) -> AgentResult:
        """
        Execute the agent's main task.
        
        Args:
            context: AgentContext with task details and inputs
            
        Returns:
            AgentResult with execution outcome
        """
        pass
    
    def run(self, context: AgentContext) -> AgentResult:
        """
        Run the agent with retry logic and state management.
        
        Args:
            context: AgentContext with task details
            
        Returns:
            AgentResult with final outcome
        """
        self.status = AgentStatus.RUNNING
        self._logger.info(f"Starting execution for task: {context.task[:100]}...")
        
        start_time = time.time()
        last_error = None
        
        for attempt in range(self.max_retries):
            try:
                result = self.execute(context)
                
                execution_time = time.time() - start_time
                result.execution_time = execution_time
                
                self.last_result = result
                self.execution_count += 1
                self.total_execution_time += execution_time
                
                if result.success:
                    self.status = AgentStatus.COMPLETED
                    self._logger.info(f"Execution completed successfully in {execution_time:.2f}s")
                else:
                    self.status = AgentStatus.FAILED
                    self._logger.warning(f"Execution failed: {result.error}")
                
                return result
                
            except Exception as e:
                last_error = str(e)
                self._logger.error(f"Attempt {attempt + 1} failed: {e}")
                
                if attempt < self.max_retries - 1:
                    self._logger.info(f"Retrying in {self.retry_delay}s...")
                    time.sleep(self.retry_delay)
        
        # All retries exhausted
        self.status = AgentStatus.FAILED
        execution_time = time.time() - start_time
        
        result = AgentResult(
            success=False,
            output=None,
            error=f"Max retries ({self.max_retries}) exhausted. Last error: {last_error}",
            execution_time=execution_time
        )
        
        self.last_result = result
        self._logger.error(f"All retries exhausted after {execution_time:.2f}s")
        
        return result
    
    def query_llm(
        self,
        prompt: str,
        use_chat: bool = True,
        additional_context: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Query the LLM with the agent's system prompt.
        
        Args:
            prompt: User prompt to send
            use_chat: Whether to use chat API (vs generate)
            additional_context: Extra context to append to system prompt
            **kwargs: Additional parameters for the LLM
            
        Returns:
            LLMResponse from the LLM
        """
        system = self.system_prompt
        if additional_context:
            system = f"{system}\n\nAdditional Context:\n{additional_context}"
        
        if use_chat:
            messages = [{"role": "user", "content": prompt}]
            return self.llm_client.chat(
                messages=messages,
                system_prompt=system,
                **kwargs
            )
        else:
            full_prompt = f"{system}\n\nUser: {prompt}\n\nAssistant:"
            return self.llm_client.generate(prompt=full_prompt, **kwargs)
    
    def reset(self):
        """Reset agent to idle state."""
        self.status = AgentStatus.IDLE
        self.last_result = None
        self._logger.info("Agent reset to idle state")
    
    def stop(self):
        """Stop the agent."""
        self.status = AgentStatus.STOPPED
        self._logger.info("Agent stopped")
    
    def get_state(self) -> Dict[str, Any]:
        """Get current agent state for persistence."""
        return {
            "name": self.name,
            "role": self.role,
            "status": self.status.value,
            "execution_count": self.execution_count,
            "total_execution_time": self.total_execution_time,
            "last_result": {
                "success": self.last_result.success,
                "error": self.last_result.error,
                "timestamp": self.last_result.timestamp
            } if self.last_result else None
        }
    
    def __repr__(self) -> str:
        return f"Agent(name={self.name}, role={self.role}, status={self.status.value})"


class AgentRegistry:
    """
    Registry for managing multiple agents.
    Allows registration, lookup, and lifecycle management of agents.
    """
    
    def __init__(self):
        self._agents: Dict[str, AgentBase] = {}
        self._logger = logging.getLogger("agent.registry")
    
    def register(self, agent: AgentBase) -> None:
        """Register an agent in the registry."""
        if agent.name in self._agents:
            raise ValueError(f"Agent '{agent.name}' already registered")
        
        self._agents[agent.name] = agent
        self._logger.info(f"Registered agent: {agent.name}")
    
    def unregister(self, name: str) -> None:
        """Unregister an agent from the registry."""
        if name in self._agents:
            del self._agents[name]
            self._logger.info(f"Unregistered agent: {name}")
    
    def get(self, name: str) -> Optional[AgentBase]:
        """Get an agent by name."""
        return self._agents.get(name)
    
    def get_all(self) -> List[AgentBase]:
        """Get all registered agents."""
        return list(self._agents.values())
    
    def get_by_status(self, status: AgentStatus) -> List[AgentBase]:
        """Get agents with a specific status."""
        return [a for a in self._agents.values() if a.status == status]
    
    def reset_all(self) -> None:
        """Reset all agents to idle state."""
        for agent in self._agents.values():
            agent.reset()
        self._logger.info("All agents reset")
    
    def stop_all(self) -> None:
        """Stop all agents."""
        for agent in self._agents.values():
            agent.stop()
        self._logger.info("All agents stopped")
    
    def get_state(self) -> Dict[str, Any]:
        """Get state of all agents."""
        return {
            name: agent.get_state()
            for name, agent in self._agents.items()
        }
    
    def __len__(self) -> int:
        return len(self._agents)
    
    def __contains__(self, name: str) -> bool:
        return name in self._agents
