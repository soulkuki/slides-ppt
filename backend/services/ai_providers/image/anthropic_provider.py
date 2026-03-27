"""
Anthropic-compatible image generation provider

Note: Anthropic Claude models don't natively support image generation yet.
This provider is designed for Anthropic-compatible endpoints that support
image generation (e.g., third-party proxy services).
"""
import logging
import base64
import re
import requests
from io import BytesIO
from typing import Optional, List
from PIL import Image
from .base import ImageProvider, ImageGenerationDebugInfo, ImageGenerationResult
from config import get_config

logger = logging.getLogger(__name__)

try:
    from anthropic import Anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    logger.warning("Anthropic SDK not available, image generation may not work")


class AnthropicImageProvider(ImageProvider):
    """
    Image generation using Anthropic-compatible API

    This provider uses an OpenAI-compatible client approach for
    Anthropic-compatible endpoints that support image generation.
    """

    def __init__(self, api_key: str, api_base: str = None, model: str = "claude-3-5-sonnet-20241022"):
        """
        Initialize Anthropic image provider

        Args:
            api_key: API key
            api_base: API base URL
            model: Model name to use
        """
        self.api_key = api_key
        self.api_base = api_base or "https://api.anthropic.com"
        self.model = model
        self.timeout = get_config().OPENAI_TIMEOUT
        self.max_retries = get_config().OPENAI_MAX_RETRIES

    def _encode_image_to_base64(self, image: Image.Image) -> str:
        """Encode PIL Image to base64 string"""
        buffered = BytesIO()
        if image.mode in ('RGBA', 'LA', 'P'):
            image = image.convert('RGB')
        image.save(buffered, format="JPEG", quality=95)
        return base64.b64encode(buffered.getvalue()).decode('utf-8')

    def _build_result(self, image: Image.Image, text_fragments: List[str]) -> ImageGenerationResult:
        response_text = "\n\n".join(t for t in text_fragments if t) or None
        return ImageGenerationResult(
            image=image,
            debug=ImageGenerationDebugInfo(
                model=self.model,
                response_text=response_text,
                response_summary=(
                    "The model returned an image and accompanying text explanation."
                    if response_text else
                    "The model returned an image result without additional text explanation."
                ),
            ),
        )

    @staticmethod
    def _append_text_fragment(text_fragments: List[str], value) -> None:
        text = str(value).strip() if value is not None else ''
        if text:
            text_fragments.append(text)

    def generate_image_with_debug(
        self,
        prompt: str,
        ref_images: Optional[List[Image.Image]] = None,
        aspect_ratio: str = "16:9",
        resolution: str = "2K",
        enable_thinking: bool = False,
        thinking_budget: int = 0
    ) -> ImageGenerationResult:
        """
        Generate image using Anthropic-compatible API

        Note: This is for third-party Anthropic-compatible endpoints that
        support image generation. Official Anthropic API doesn't support
        image generation yet.

        Args:
            prompt: The image generation prompt
            ref_images: Optional list of reference images
            aspect_ratio: Image aspect ratio
            resolution: Image resolution
            enable_thinking: Ignored
            thinking_budget: Ignored

        Returns:
            Generated PIL Image object, or None if failed
        """
        try:
            logger.warning(
                "AnthropicImageProvider: Official Anthropic API doesn't support image generation. "
                "This provider is intended for use with third-party compatible endpoints only."
            )

            # Build message content
            content = []

            # Add reference images first (if any)
            if ref_images:
                for ref_img in ref_images:
                    base64_image = self._encode_image_to_base64(ref_img)
                    content.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": base64_image
                        }
                    })

            # Add text prompt
            content.append({"type": "text", "text": prompt})

            logger.debug(f"Calling Anthropic-compatible API for image generation...")
            logger.debug(f"Config - aspect_ratio: {aspect_ratio}, resolution: {resolution}")

            # First try: Use requests to call a compatible endpoint that supports image generation
            # This is a fallback approach for endpoints that use OpenAI-like format
            try:
                return self._try_openai_compatible_format(
                    content, prompt, aspect_ratio, resolution, ref_images
                )
            except Exception as e:
                logger.debug(f"OpenAI-compatible format failed: {e}, trying direct approach")

            raise NotImplementedError(
                "Official Anthropic API doesn't support image generation yet. "
                "Please use a different provider (gemini/openai) for image generation, "
                "or use a third-party Anthropic-compatible endpoint that supports image generation."
            )

        except Exception as e:
            error_detail = f"Error generating image with Anthropic (model={self.model}): {type(e).__name__}: {str(e)}"
            logger.error(error_detail, exc_info=True)
            raise Exception(error_detail) from e

    def _try_openai_compatible_format(
        self,
        content: list,
        prompt: str,
        aspect_ratio: str,
        resolution: str,
        ref_images: Optional[List[Image.Image]]
    ) -> ImageGenerationResult:
        """Try using OpenAI-compatible client approach for image generation"""
        try:
            from openai import OpenAI
        except ImportError:
            raise Exception("OpenAI SDK is required for Anthropic-compatible image generation")

        client = OpenAI(
            api_key=self.api_key,
            base_url=self.api_base,
            timeout=self.timeout,
            max_retries=self.max_retries
        )

        # Build content in OpenAI format
        openai_content = []
        if ref_images:
            for ref_img in ref_images:
                base64_image = self._encode_image_to_base64(ref_img)
                openai_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                })
        openai_content.append({"type": "text", "text": prompt})

        extra_body = {
            "aspect_ratio": aspect_ratio,
            "resolution": resolution.upper(),
            "generationConfig": {
                "imageConfig": {
                    "aspectRatio": aspect_ratio,
                    "imageSize": resolution.upper(),
                }
            }
        }

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": f"aspect_ratio={aspect_ratio}, resolution={resolution}"},
                {"role": "user", "content": openai_content},
            ],
            modalities=["text", "image"],
            extra_body=extra_body
        )

        # Extract image from response using same logic as OpenAIImageProvider
        message = response.choices[0].message
        text_fragments: list[str] = []
        image: Optional[Image.Image] = None

        if hasattr(message, 'multi_mod_content') and message.multi_mod_content:
            parts = message.multi_mod_content
            for part in parts:
                if "text" in part:
                    self._append_text_fragment(text_fragments, part["text"])
                if image is None and "inline_data" in part:
                    image_data = base64.b64decode(part["inline_data"]["data"])
                    image = Image.open(BytesIO(image_data))

        if hasattr(message, 'content') and message.content:
            if isinstance(message.content, list):
                for part in message.content:
                    if isinstance(part, dict):
                        if image is None and part.get('type') == 'image_url':
                            image_url = part.get('image_url', {}).get('url', '')
                            if image_url.startswith('data:image'):
                                base64_data = image_url.split(',', 1)[1]
                                image = Image.open(BytesIO(base64.b64decode(base64_data)))
                        elif part.get('type') == 'text':
                            text = part.get('text', '')
                            if text:
                                self._append_text_fragment(text_fragments, text)
                    elif hasattr(part, 'type'):
                        if part.type == 'text':
                            self._append_text_fragment(text_fragments, getattr(part, 'text', ''))
                        elif image is None and part.type == 'image_url':
                            image_url = getattr(part, 'image_url', {})
                            url = image_url.get('url', '') if isinstance(image_url, dict) else getattr(image_url, 'url', '')
                            if url.startswith('data:image'):
                                image = Image.open(BytesIO(base64.b64decode(url.split(',', 1)[1])))

            elif isinstance(message.content, str):
                content_str = message.content
                if content_str.strip():
                    self._append_text_fragment(text_fragments, content_str)
                base64_pattern = r'data:image/[^;]+;base64,([A-Za-z0-9+/=]+)'
                base64_matches = re.findall(base64_pattern, content_str)
                if image is None and base64_matches:
                    image = Image.open(BytesIO(base64.b64decode(base64_matches[0])))

                url_pattern = r'(https?://[^\s\)\]]+\.(?:png|jpg|jpeg|gif|webp|bmp)(?:\?[^\s\)\]]*)?)'
                url_matches = re.findall(url_pattern, content_str, re.IGNORECASE)
                if image is None and url_matches:
                    resp = requests.get(url_matches[0], timeout=30, stream=True)
                    resp.raise_for_status()
                    image = Image.open(BytesIO(resp.content))

        if image is not None:
            return self._build_result(image, text_fragments)

        raise ValueError("No image found in response")

    def generate_image(
        self,
        prompt: str,
        ref_images: Optional[List[Image.Image]] = None,
        aspect_ratio: str = "16:9",
        resolution: str = "2K",
        enable_thinking: bool = False,
        thinking_budget: int = 0
    ) -> Optional[Image.Image]:
        return self.generate_image_with_debug(
            prompt=prompt,
            ref_images=ref_images,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            enable_thinking=enable_thinking,
            thinking_budget=thinking_budget,
        ).image
