"""OpenAI compatible API client for Ollama"""

import json
import time
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
import httpx
from config.settings import settings


@dataclass
class ChatMessage:
    """Chat message data structure"""

    role: str
    content: str
    tool_calls: Optional[List[Dict]] = None
    tool_call_id: Optional[str] = None


@dataclass
class ChatCompletion:
    """Chat completion response"""

    id: str
    object: str
    created: int
    model: str
    choices: List[Dict]
    usage: Dict[str, int]


@dataclass
class EmbeddingResponse:
    """Embedding response"""

    data: List[Dict[str, Any]]
    model: str
    usage: Dict[str, int]


class OllamaClient:
    """OpenAI compatible client for Ollama"""

    def __init__(self, base_url: str = None, api_key: str = None):
        self.base_url = base_url or settings.OLLAMA_BASE_URL
        self.api_key = api_key or settings.OLLAMA_API_KEY
        self.model = settings.DEFAULT_MODEL
        self.timeout = httpx.Timeout(60.0)

        # Initialize HTTP client
        self.client = httpx.Client(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=self.timeout,
        )

    def chat(
        self, messages: List[Dict[str, str]], model: str = None, **kwargs
    ) -> Dict[str, Any]:
        """Send chat completion request"""
        model = model or self.model

        # Prepare request payload
        payload = {"model": model, "messages": messages, **kwargs}

        try:
            response = self.client.post("/chat/completions", json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as e:
            raise Exception(f"Ollama API error: {e}")
        except json.JSONDecodeError as e:
            raise Exception(f"Invalid JSON response: {e}")

    def chat_completion(
        self,
        messages: List[Union[Dict[str, str], ChatMessage]],
        model: str = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stream: bool = False,
        **kwargs,
    ) -> ChatCompletion:
        """Create chat completion"""
        model = model or self.model

        # Convert messages to dict format
        formatted_messages = []
        for msg in messages:
            if isinstance(msg, ChatMessage):
                formatted_messages.append({"role": msg.role, "content": msg.content})
            else:
                formatted_messages.append(msg)

        # Prepare request payload
        payload = {
            "model": model,
            "messages": formatted_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
            **kwargs,
        }

        try:
            response = self.client.post("/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()

            return ChatCompletion(
                id=data.get("id", ""),
                object=data.get("object", "chat.completion"),
                created=data.get("created", int(time.time())),
                model=data.get("model", model),
                choices=data.get("choices", []),
                usage=data.get("usage", {}),
            )
        except httpx.HTTPError as e:
            raise Exception(f"Ollama API error: {e}")
        except json.JSONDecodeError as e:
            raise Exception(f"Invalid JSON response: {e}")

    def embeddings(
        self, input: Union[str, List[str]], model: str = None
    ) -> EmbeddingResponse:
        """Create embeddings"""
        model = model or settings.EMBEDDING_MODEL

        # Ensure input is a list
        if isinstance(input, str):
            input = [input]

        payload = {"model": model, "input": input}

        try:
            response = self.client.post("/embeddings", json=payload)
            response.raise_for_status()
            data = response.json()

            return EmbeddingResponse(
                data=data.get("data", []),
                model=data.get("model", model),
                usage=data.get("usage", {}),
            )
        except httpx.HTTPError as e:
            raise Exception(f"Ollama API error: {e}")
        except json.JSONDecodeError as e:
            raise Exception(f"Invalid JSON response: {e}")

    def models(self) -> Dict[str, Any]:
        """List available models"""
        try:
            response = self.client.get("/models")
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as e:
            raise Exception(f"Ollama API error: {e}")

    def generate(self, prompt: str, model: str = None, **kwargs) -> str:
        """Generate text completion"""
        model = model or self.model

        payload = {"model": model, "prompt": prompt, **kwargs}

        try:
            response = self.client.post("/generate", json=payload)
            response.raise_for_status()
            data = response.json()
            return data.get("response", "")
        except httpx.HTTPError as e:
            raise Exception(f"Ollama API error: {e}")
        except json.JSONDecodeError as e:
            raise Exception(f"Invalid JSON response: {e}")

    def close(self):
        """Close HTTP client"""
        self.client.close()


# Global client instance
_client = None


def get_client() -> OllamaClient:
    """Get global Ollama client instance"""
    global _client
    if _client is None:
        _client = OllamaClient()
    return _client


def create_chat_completion(
    messages: List[Dict[str, str]], model: str = None, **kwargs
) -> Dict[str, Any]:
    """Convenience function for chat completion"""
    client = get_client()
    return client.chat_completion(messages, model=model, **kwargs)


def create_embeddings(
    input: Union[str, List[str]], model: str = None
) -> EmbeddingResponse:
    """Convenience function for embeddings"""
    client = get_client()
    return client.embeddings(input, model=model)
