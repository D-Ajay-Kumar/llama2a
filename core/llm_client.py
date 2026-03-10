"""
Ollama LLM Client - Handles all communication with the local Ollama server.
All agents use this client to interact with the deepseek-coder-v2:16b model.
"""

import requests
import json
import logging
from typing import Optional, Dict, Any, Generator
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Structured response from the LLM."""
    content: str
    model: str
    done: bool
    total_duration: Optional[int] = None
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None


class OllamaClient:
    """
    Client for interacting with Ollama API.
    Provides methods for generating completions using local LLM models.
    """
    
    DEFAULT_MODEL = "deepseek-coder-v2:16b"
    DEFAULT_BASE_URL = "http://localhost:11434"
    
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: int = 300,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ):
        """
        Initialize the Ollama client.
        
        Args:
            model: The model to use for generation
            base_url: Ollama server URL
            timeout: Request timeout in seconds
            temperature: Sampling temperature (0.0-1.0)
            top_p: Top-p sampling parameter
        """
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.temperature = temperature
        self.top_p = top_p
        self._session = requests.Session()
        
        logger.info(f"Initialized OllamaClient with model: {model}")
    
    def _build_url(self, endpoint: str) -> str:
        """Build full URL for an API endpoint."""
        return f"{self.base_url}/api/{endpoint}"
    
    def is_available(self) -> bool:
        """Check if Ollama server is available and model is loaded."""
        try:
            response = self._session.get(
                self._build_url("tags"),
                timeout=10
            )
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m.get("name", "").split(":")[0] for m in models]
                available = any(self.model.split(":")[0] in name for name in model_names)
                if not available:
                    # Check with full name
                    model_names_full = [m.get("name", "") for m in models]
                    available = self.model in model_names_full
                return available
            return False
        except Exception as e:
            logger.error(f"Failed to check Ollama availability: {e}")
            return False
    
    def list_models(self) -> list:
        """List available models on the Ollama server."""
        try:
            response = self._session.get(
                self._build_url("tags"),
                timeout=10
            )
            if response.status_code == 200:
                return response.json().get("models", [])
            return []
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            return []
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        context: Optional[list] = None,
        stream: bool = False,
        **kwargs
    ) -> LLMResponse:
        """
        Generate a completion from the LLM.
        
        Args:
            prompt: The user prompt
            system_prompt: Optional system prompt to set context
            context: Optional conversation context
            stream: Whether to stream the response
            **kwargs: Additional parameters to pass to the API
            
        Returns:
            LLMResponse object with the generation result
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": stream,
            "options": {
                "temperature": kwargs.get("temperature", self.temperature),
                "top_p": kwargs.get("top_p", self.top_p),
            }
        }
        
        if system_prompt:
            payload["system"] = system_prompt
        
        if context:
            payload["context"] = context
            
        logger.debug(f"Sending generation request to Ollama")
        
        try:
            response = self._session.post(
                self._build_url("generate"),
                json=payload,
                timeout=self.timeout,
                stream=stream
            )
            response.raise_for_status()
            
            if stream:
                return self._handle_stream_response(response)
            else:
                data = response.json()
                return LLMResponse(
                    content=data.get("response", ""),
                    model=data.get("model", self.model),
                    done=data.get("done", True),
                    total_duration=data.get("total_duration"),
                    prompt_eval_count=data.get("prompt_eval_count"),
                    eval_count=data.get("eval_count")
                )
                
        except requests.exceptions.Timeout:
            logger.error("Request to Ollama timed out")
            raise TimeoutError("LLM request timed out")
        except requests.exceptions.RequestException as e:
            logger.error(f"Request to Ollama failed: {e}")
            raise ConnectionError(f"Failed to connect to Ollama: {e}")
    
    def _handle_stream_response(self, response) -> Generator[str, None, None]:
        """Handle streaming response from Ollama."""
        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                if data.get("response"):
                    yield data["response"]
                if data.get("done"):
                    break
    
    def chat(
        self,
        messages: list[Dict[str, str]],
        system_prompt: Optional[str] = None,
        stream: bool = False,
        **kwargs
    ) -> LLMResponse:
        """
        Send a chat completion request.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            system_prompt: Optional system prompt
            stream: Whether to stream the response
            **kwargs: Additional parameters
            
        Returns:
            LLMResponse object
        """
        full_messages = []
        
        if system_prompt:
            full_messages.append({
                "role": "system",
                "content": system_prompt
            })
        
        full_messages.extend(messages)
        
        payload = {
            "model": self.model,
            "messages": full_messages,
            "stream": stream,
            "options": {
                "temperature": kwargs.get("temperature", self.temperature),
                "top_p": kwargs.get("top_p", self.top_p),
            }
        }
        
        try:
            response = self._session.post(
                self._build_url("chat"),
                json=payload,
                timeout=self.timeout,
                stream=stream
            )
            response.raise_for_status()
            
            if stream:
                return self._handle_chat_stream(response)
            else:
                data = response.json()
                message = data.get("message", {})
                return LLMResponse(
                    content=message.get("content", ""),
                    model=data.get("model", self.model),
                    done=data.get("done", True),
                    total_duration=data.get("total_duration"),
                    prompt_eval_count=data.get("prompt_eval_count"),
                    eval_count=data.get("eval_count")
                )
                
        except requests.exceptions.Timeout:
            logger.error("Chat request to Ollama timed out")
            raise TimeoutError("LLM chat request timed out")
        except requests.exceptions.RequestException as e:
            logger.error(f"Chat request to Ollama failed: {e}")
            raise ConnectionError(f"Failed to connect to Ollama: {e}")
    
    def _handle_chat_stream(self, response) -> Generator[str, None, None]:
        """Handle streaming chat response from Ollama."""
        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                message = data.get("message", {})
                if message.get("content"):
                    yield message["content"]
                if data.get("done"):
                    break
    
    def pull_model(self, model: Optional[str] = None) -> bool:
        """
        Pull/download a model from Ollama registry.
        
        Args:
            model: Model to pull (defaults to self.model)
            
        Returns:
            True if successful
        """
        model = model or self.model
        logger.info(f"Pulling model: {model}")
        
        try:
            response = self._session.post(
                self._build_url("pull"),
                json={"name": model},
                timeout=3600,  # Long timeout for model download
                stream=True
            )
            
            for line in response.iter_lines():
                if line:
                    data = json.loads(line)
                    status = data.get("status", "")
                    logger.debug(f"Pull status: {status}")
                    
            return True
        except Exception as e:
            logger.error(f"Failed to pull model: {e}")
            return False
    
    def close(self):
        """Close the HTTP session."""
        self._session.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# Convenience function for quick generations
def quick_generate(prompt: str, model: str = OllamaClient.DEFAULT_MODEL) -> str:
    """Quick one-off generation without creating a client instance."""
    with OllamaClient(model=model) as client:
        response = client.generate(prompt)
        return response.content
