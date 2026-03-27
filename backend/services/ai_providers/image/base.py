"""
Abstract base class for image generation providers
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List
from PIL import Image


@dataclass
class ImageGenerationDebugInfo:
    """Human-readable metadata for one image generation result."""

    model: Optional[str] = None
    response_text: Optional[str] = None
    response_summary: Optional[str] = None


@dataclass
class ImageGenerationResult:
    """Structured image generation result."""

    image: Optional[Image.Image]
    debug: ImageGenerationDebugInfo = field(default_factory=ImageGenerationDebugInfo)


class ImageProvider(ABC):
    """Abstract base class for image generation"""
    
    @abstractmethod
    def generate_image(
        self,
        prompt: str,
        ref_images: Optional[List[Image.Image]] = None,
        aspect_ratio: str = "16:9",
        resolution: str = "2K",
        enable_thinking: bool = False,
        thinking_budget: int = 0
    ) -> Optional[Image.Image]:
        """
        Generate image from prompt
        
        Args:
            prompt: The image generation prompt
            ref_images: Optional list of reference images (PIL Image objects)
            aspect_ratio: Image aspect ratio (e.g., "16:9", "1:1", "4:3")
            resolution: Image resolution ("1K", "2K", "4K") - note: OpenAI format only supports 1K
            enable_thinking: If True, enable thinking/reasoning mode (GenAI only)
            thinking_budget: Thinking budget for the model (GenAI only)
            
        Returns:
            Generated PIL Image object, or None if failed
        """
        pass

    def generate_image_with_debug(
        self,
        prompt: str,
        ref_images: Optional[List[Image.Image]] = None,
        aspect_ratio: str = "16:9",
        resolution: str = "2K",
        enable_thinking: bool = False,
        thinking_budget: int = 0
    ) -> ImageGenerationResult:
        """Default structured wrapper for providers without custom debug extraction."""
        image = self.generate_image(
            prompt=prompt,
            ref_images=ref_images,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            enable_thinking=enable_thinking,
            thinking_budget=thinking_budget,
        )
        return ImageGenerationResult(
            image=image,
            debug=ImageGenerationDebugInfo(
                response_summary="The model returned an image result without additional text explanation.",
            ),
        )
