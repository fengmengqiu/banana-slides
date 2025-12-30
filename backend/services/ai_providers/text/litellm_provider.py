"""
LiteLLM SDK implementation for text generation (OpenAI-compatible)
"""
import logging
from openai import OpenAI
from .base import TextProvider
from config import get_config

logger = logging.getLogger(__name__)


class LiteLLMTextProvider(TextProvider):
    """Text generation using LiteLLM SDK (compatible with OpenAI API)"""

    def __init__(self, api_key: str, api_base: str = None, model: str = "gemini-3-flash-preview"):
        """
        Initialize LiteLLM text provider

        Args:
            api_key: API key
            api_base: API base URL (e.g., https://litellm-internal.123u.com/v1)
            model: Model name to use
        """
        self.client = OpenAI(
            api_key=api_key,
            base_url=api_base,
            timeout=get_config().LITELLM_TIMEOUT,
            max_retries=get_config().LITELLM_MAX_RETRIES
        )
        self.model = model

    def generate_text(self, prompt: str, thinking_budget: int = 1000) -> str:
        """
        Generate text using LiteLLM SDK (OpenAI-compatible)

        Args:
            prompt: The input prompt
            thinking_budget: Not used in OpenAI/LiteLLM format, kept for interface compatibility

        Returns:
            Generated text
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        return response.choices[0].message.content
