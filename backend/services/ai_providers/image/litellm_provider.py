"""
LiteLLM image generation implementation using OpenAI Chat Completions format
LiteLLM supports image generation through the standard /v1/chat/completions endpoint
"""
import logging
import base64
import io
from typing import Optional, List
from PIL import Image
from openai import OpenAI
from .base import ImageProvider
from config import get_config

logger = logging.getLogger(__name__)


class LiteLLMImageProvider(ImageProvider):
    """Image generation using LiteLLM with OpenAI Chat Completions format"""

    def __init__(self, api_key: str, api_base: str = None, model: str = "gemini-3-pro-image"):
        """
        Initialize LiteLLM image provider (using OpenAI format)

        Args:
            api_key: LiteLLM API key
            api_base: LiteLLM base URL (e.g., https://litellm-internal.123u.com/)
            model: Model name to use
        """
        # LiteLLM图像生成使用标准的OpenAI格式端点
        self.client = OpenAI(
            api_key=api_key,
            base_url=api_base,
            timeout=get_config().LITELLM_TIMEOUT,
            max_retries=get_config().LITELLM_MAX_RETRIES
        )
        self.model = model
        logger.info(f"Initialized LiteLLMImageProvider with endpoint: {api_base}, model: {model}")

    def generate_image(
        self,
        prompt: str,
        ref_images: Optional[List[Image.Image]] = None,
        aspect_ratio: str = "16:9",
        resolution: str = "2K"
    ) -> Optional[Image.Image]:
        """
        Generate image using LiteLLM with OpenAI Chat Completions format

        Args:
            prompt: The image generation prompt
            ref_images: Optional list of reference images
            aspect_ratio: Image aspect ratio
            resolution: Image resolution (1K, 2K, 4K)

        Returns:
            Generated PIL Image object
        """
        try:
            # Build messages array with text and images (OpenAI format)
            content_parts = []

            # Add reference images first (if any)
            if ref_images:
                for ref_img in ref_images:
                    # Convert PIL Image to base64
                    buffered = io.BytesIO()
                    ref_img.save(buffered, format="PNG")
                    img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

                    content_parts.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_base64}"
                        }
                    })
                logger.debug(f"Added {len(ref_images)} reference images")

            # Add text prompt with image generation instructions
            full_prompt = f"{prompt}\n\n[Generate an image with aspect_ratio={aspect_ratio}, resolution={resolution}]"
            content_parts.append({
                "type": "text",
                "text": full_prompt
            })

            logger.debug(f"Calling LiteLLM (OpenAI format) for image generation")
            logger.debug(f"Config - aspect_ratio: {aspect_ratio}, resolution: {resolution}")

            # Call OpenAI Chat Completions API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": content_parts
                    }
                ],
                # 某些模型可能支持额外的图像生成参数
                # max_tokens=4096
            )

            logger.debug("LiteLLM API call completed")

            # 从response中提取图像
            message = response.choices[0].message

            # LiteLLM返回图像在 message.image 字段中
            if hasattr(message, 'image') and message.image:
                image_data = message.image
                logger.debug(f"Found message.image: {type(image_data)}")

                # image_data 是一个dict，包含url字段
                if isinstance(image_data, dict) and 'url' in image_data:
                    url = image_data['url']
                    logger.debug(f"Image URL: {url[:100]}...")

                    # URL格式: data:image/png;base64,iVBORw0KGgo...
                    if url.startswith('data:image'):
                        # 提取base64数据
                        header, base64_data = url.split(',', 1)
                        logger.debug(f"Decoding base64 image data (length: {len(base64_data)})")

                        # 解码base64 (base64和io已在文件顶部导入)
                        image_bytes = base64.b64decode(base64_data)

                        # 转换为PIL Image
                        image = Image.open(io.BytesIO(image_bytes))
                        logger.info(f"Successfully extracted image: {image.size}, {image.mode}")
                        return image
                    else:
                        raise ValueError(f"Unexpected image URL format: {url[:100]}")
                else:
                    raise ValueError(f"message.image has unexpected format: {type(image_data)}")

            raise ValueError("No image found in response from LiteLLM")

        except Exception as e:
            error_detail = f"Error generating image with LiteLLM (model={self.model}): {type(e).__name__}: {str(e)}"
            logger.error(error_detail, exc_info=True)
            raise Exception(error_detail) from e
