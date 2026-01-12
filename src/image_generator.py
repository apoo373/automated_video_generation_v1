"""
AI Image Generation module using Google's Nano Banana (Gemini Image).

Generates high-quality images for video scenes using Gemini's native
image generation capabilities via generate_content() with responseModalities=["IMAGE"].

Available Models (January 2026):
- gemini-2.5-flash-image (Nano Banana) - Fast, efficient
- gemini-3-pro-image-preview (Nano Banana Pro) - Higher quality, uses reasoning

Note: This is DIFFERENT from Imagen 4 which uses a separate generate_images() API.
"""

import time
import logging
import base64
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

from google import genai
from google.genai import types


@dataclass
class GeneratedImage:
    """Represents a generated image."""
    prompt: str
    file_path: Path
    scene_number: int


class ImageGenerator:
    """
    Generates images using Google's Nano Banana (Gemini Image) models.
    
    Uses Gemini's native image generation via generate_content() with
    responseModalities set to include IMAGE.
    """
    
    # Available Gemini Image models (January 2026)
    MODELS = {
        'nano_banana': 'gemini-2.5-flash-image',           # Fast, efficient
        'nano_banana_pro': 'gemini-3-pro-image-preview',   # Higher quality, reasoning
    }
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        """
        Initialize the image generator.
        
        Args:
            config: Configuration dictionary
            logger: Optional logger instance
        """
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        
        # Get API key
        api_key = config.get('api', {}).get('gemini_api_key')
        if not api_key:
            raise ValueError("Gemini API key not found in config or environment")
        
        # Initialize client
        self.client = genai.Client(api_key=api_key)
        
        # Image settings
        self.image_config = config.get('image', {})
        
        # Model selection - default to Nano Banana (fast)
        model_choice = self.image_config.get('model', 'nano_banana')
        if model_choice in self.MODELS:
            self.model = self.MODELS[model_choice]
        else:
            # Allow direct model string specification
            self.model = model_choice
        
        self.style_prefix = self.image_config.get('style_prefix', '')
        self.style_suffix = self.image_config.get('style_suffix', '')
        self.delay_between_calls = self.image_config.get('delay_between_calls', 1.5)
        
        # Output directory
        output_config = config.get('output', {})
        self.temp_dir = Path(output_config.get('temp_directory', 'temp'))
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"ImageGenerator initialized with model: {self.model}")
    
    def _enhance_prompt(self, prompt: str, visual_type: str = 'illustration') -> str:
        """
        Enhance image prompt based on visual type.
        
        Args:
            prompt: Original prompt
            visual_type: Type of visual (chart, real_photo, illustration, text_overlay)
            
        Returns:
            Enhanced prompt
        """
        parts = []
        
        # Style prefixes based on visual type
        type_styles = {
            'chart': 'digital infographic, data visualization, clean white background, vector art, business chart',
            'real_photo': 'photorealistic, 4k, cinematic lighting, high detail, photography',
            'illustration': 'digital art, vibrant colors, modern illustration style',
            'text_overlay': 'minimalist background, clean design, negative space for text'
        }
        
        # Add type-specific style
        if visual_type in type_styles:
            parts.append(type_styles[visual_type])
            
        if self.style_prefix:
            parts.append(self.style_prefix)
        
        parts.append(prompt.strip())
        
        if self.style_suffix:
            parts.append(self.style_suffix)
        
        return ', '.join(filter(None, parts))
    
    def generate_image(self, prompt: str, output_path: Path, 
                       visual_type: str = 'illustration',
                       retry_count: int = 3) -> Optional[GeneratedImage]:
        """
        Generate a single image from a prompt using Gemini Image (Nano Banana).
        
        Args:
            prompt: Image generation prompt
            output_path: Path to save the image
            visual_type: Type of visual to generate
            retry_count: Number of retries on failure
            
        Returns:
            GeneratedImage object or None on failure
        """
        enhanced_prompt = self._enhance_prompt(prompt, visual_type)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        for attempt in range(retry_count):
            try:
                self.logger.debug(f"Generating image (attempt {attempt + 1}): {prompt[:50]}...")
                
                # Generate image using Gemini's native image generation
                # Key: responseModalities=["IMAGE"] tells Gemini to generate an image
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=[enhanced_prompt],
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                    )
                )
                
                # Extract image from response
                image_saved = False
                
                # Method 1: Check response.candidates[0].content.parts
                if hasattr(response, 'candidates') and response.candidates:
                    candidate = response.candidates[0]
                    if hasattr(candidate, 'content') and candidate.content:
                        for part in candidate.content.parts:
                            if hasattr(part, 'inline_data') and part.inline_data:
                                image_data = part.inline_data.data
                                
                                # Decode if base64 string
                                if isinstance(image_data, str):
                                    image_bytes = base64.b64decode(image_data)
                                else:
                                    image_bytes = image_data
                                
                                # Determine format from mime_type if available
                                mime_type = getattr(part.inline_data, 'mime_type', 'image/png')
                                if 'jpeg' in mime_type or 'jpg' in mime_type:
                                    output_path = output_path.with_suffix('.jpg')
                                else:
                                    output_path = output_path.with_suffix('.png')
                                
                                with open(output_path, 'wb') as f:
                                    f.write(image_bytes)
                                
                                image_saved = True
                                break
                
                # Method 2: Check response.parts directly (newer SDK versions)
                if not image_saved and hasattr(response, 'parts'):
                    for part in response.parts:
                        # Check for inline_data
                        if hasattr(part, 'inline_data') and part.inline_data:
                            image_data = part.inline_data.data
                            
                            if isinstance(image_data, str):
                                image_bytes = base64.b64decode(image_data)
                            else:
                                image_bytes = image_data
                            
                            output_path = output_path.with_suffix('.png')
                            with open(output_path, 'wb') as f:
                                f.write(image_bytes)
                            
                            image_saved = True
                            break
                        
                        # Check for as_image() method (returns PIL Image)
                        if hasattr(part, 'as_image'):
                            try:
                                pil_image = part.as_image()
                                output_path = output_path.with_suffix('.png')
                                pil_image.save(str(output_path))
                                image_saved = True
                                break
                            except Exception as img_err:
                                self.logger.debug(f"as_image() failed: {img_err}")
                
                if image_saved:
                    self.logger.debug(f"Image saved: {output_path.name}")
                    return GeneratedImage(
                        prompt=prompt,
                        file_path=output_path,
                        scene_number=0
                    )
                else:
                    self.logger.warning(f"No image data in response for: {prompt[:50]}")
                    if attempt < retry_count - 1:
                        time.sleep(2)
                    
            except Exception as e:
                error_msg = str(e)
                self.logger.warning(f"Image generation attempt {attempt + 1} failed: {error_msg}")
                
                # Check for safety-related errors
                if any(term in error_msg.upper() for term in ['SAFETY', 'BLOCKED', 'PROHIBITED', 'POLICY']):
                    self.logger.info("Safety filter triggered, retrying with safer prompt...")
                    enhanced_prompt = self._make_safer_prompt(prompt)
                
                if attempt < retry_count - 1:
                    time.sleep(2)
        
        # All attempts failed
        self.logger.error(f"Image generation failed after {retry_count} attempts")
        return None
    
    def _make_safer_prompt(self, prompt: str) -> str:
        """Create a safer version of the prompt to avoid content filters."""
        safe_prefix = "Safe for all audiences, professional stock photo style, "
        safe_suffix = ", no violence, family friendly, appropriate for educational content"
        
        # Remove potentially problematic words
        problematic = ['violent', 'scary', 'horror', 'blood', 'weapon', 'gun', 
                      'death', 'kill', 'attack', 'war', 'battle', 'fight']
        safer_prompt = prompt.lower()
        for word in problematic:
            safer_prompt = safer_prompt.replace(word, 'dramatic')
        
        return f"{safe_prefix}{safer_prompt}{safe_suffix}"
    
    def generate_scene_images(self, scenes: List[Dict[str, Any]], 
                             output_prefix: str = "scene") -> List[GeneratedImage]:
        """
        Generate images for all scenes.
        
        Args:
            scenes: List of scene dictionaries/objects with 'image_prompt' key
            output_prefix: Prefix for output files
            
        Returns:
            List of GeneratedImage objects
        """
        generated_images = []
        failed_count = 0
        
        self.logger.info(f"Generating {len(scenes)} images using {self.model}...")
        
        for i, scene in enumerate(scenes, 1):
            # Handle both dict and object scenes
            if hasattr(scene, 'image_prompt'):
                prompt = scene.image_prompt
                visual_type = getattr(scene, 'visual_type', 'illustration')
            else:
                prompt = scene.get('image_prompt', '')
                visual_type = scene.get('visual_type', 'illustration')
            
            if not prompt:
                self.logger.warning(f"Scene {i} has no image prompt")
                # Generate prompt from voiceover
                if hasattr(scene, 'voiceover'):
                    voiceover = scene.voiceover
                else:
                    voiceover = scene.get('voiceover', scene.get('voiceover_text', ''))
                prompt = f"Visual representation of: {voiceover[:100]}"
            
            output_path = self.temp_dir / f"{output_prefix}_{i:03d}.png"
            
            try:
                image = self.generate_image(prompt, output_path, visual_type=visual_type)
                
                if image:
                    image.scene_number = i
                    generated_images.append(image)
                    self.logger.info(f"  Scene {i}/{len(scenes)}: ✓ Generated")
                else:
                    failed_count += 1
                    self.logger.warning(f"  Scene {i}/{len(scenes)}: ✗ Failed, using placeholder")
                    placeholder = self._create_placeholder(i, output_path, prompt)
                    generated_images.append(placeholder)
                
            except Exception as e:
                failed_count += 1
                self.logger.error(f"  Scene {i}/{len(scenes)}: ✗ Error: {str(e)}")
                placeholder = self._create_placeholder(i, output_path, prompt)
                generated_images.append(placeholder)
            
            # Delay between API calls to avoid rate limits
            if i < len(scenes) and self.delay_between_calls > 0:
                time.sleep(self.delay_between_calls)
        
        success_count = len(scenes) - failed_count
        self.logger.info(f"Image generation complete: {success_count}/{len(scenes)} successful")
        
        return generated_images
    
    def _create_placeholder(self, scene_number: int, output_path: Path, 
                           prompt: str) -> GeneratedImage:
        """Create a placeholder image when generation fails."""
        try:
            from PIL import Image, ImageDraw, ImageFont
            
            width, height = 1920, 1080
            img = Image.new('RGB', (width, height))
            draw = ImageDraw.Draw(img)
            
            # Create gradient background
            for y in range(height):
                r = int(30 + (y / height) * 50)
                g = int(30 + (y / height) * 30)
                b = int(80 + (y / height) * 100)
                draw.line([(0, y), (width, y)], fill=(r, g, b))
            
            # Add scene number text
            try:
                # Try to find a font
                font_paths = [
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                    "/System/Library/Fonts/Helvetica.ttc",
                    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
                ]
                font = None
                for font_path in font_paths:
                    if Path(font_path).exists():
                        font = ImageFont.truetype(font_path, 72)
                        break
                if font is None:
                    font = ImageFont.load_default()
            except:
                font = ImageFont.load_default()
            
            # Draw text
            text = f"Scene {scene_number}"
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            
            x = (width - text_width) // 2
            y = (height - text_height) // 2
            
            # Draw shadow
            draw.text((x + 3, y + 3), text, font=font, fill=(0, 0, 0))
            # Draw text
            draw.text((x, y), text, font=font, fill=(255, 255, 255))
            
            # Add prompt text (smaller, at bottom)
            small_text = prompt[:80] + "..." if len(prompt) > 80 else prompt
            draw.text((20, height - 40), small_text, fill=(180, 180, 180))
            
            output_path = Path(output_path).with_suffix('.png')
            img.save(str(output_path))
            
        except ImportError:
            self.logger.warning("PIL not available, creating minimal placeholder")
            output_path = Path(output_path).with_suffix('.png')
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Minimal valid 1x1 PNG
            png_data = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00\x00\x02\x00\x01\xe2!\xbc3\x00\x00\x00\x00IEND\xaeB`\x82'
            output_path.write_bytes(png_data)
        
        return GeneratedImage(
            prompt=prompt,
            file_path=output_path,
            scene_number=scene_number
        )


if __name__ == "__main__":
    import os
    
    print("=" * 60)
    print("Image Generator Test (Nano Banana)")
    print("=" * 60)
    
    print("\nAvailable models:")
    for name, model in ImageGenerator.MODELS.items():
        print(f"  {name}: {model}")
    
    api_key = os.environ.get('GEMINI_API_KEY')
    
    if api_key:
        config = {
            'api': {'gemini_api_key': api_key},
            'image': {
                'model': 'nano_banana',  # or 'nano_banana_pro'
                'style_prefix': 'high quality, cinematic, 4K, detailed',
                'style_suffix': '16:9 aspect ratio, photorealistic',
                'delay_between_calls': 1.0,
            },
            'output': {'temp_directory': 'temp'}
        }
        
        logging.basicConfig(level=logging.INFO)
        generator = ImageGenerator(config)
        
        print("\nGenerating test image...")
        result = generator.generate_image(
            "A futuristic city skyline at sunset with flying vehicles",
            Path("temp/test_image.png")
        )
        
        if result:
            print(f"\n✓ Generated: {result.file_path}")
            print(f"  File size: {result.file_path.stat().st_size / 1024:.1f} KB")
        else:
            print("\n✗ Image generation failed")
    else:
        print("\nSet GEMINI_API_KEY environment variable to test")
        print("\nExample:")
        print("  export GEMINI_API_KEY='your-api-key-here'")
        print("  python src/image_generator.py")
