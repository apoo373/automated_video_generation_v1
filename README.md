# YouTube Video Automation Pipeline

Automated YouTube video generation using Google's Gemini AI ecosystem (January 2026).

## Overview

This pipeline automates the entire video creation process:

1. **Research** - Gemini 2.5 Flash with Google Search grounding
2. **Script** - AI-generated scripts with scene breakdowns
3. **Audio** - Text-to-speech using Gemini TTS or Edge TTS (free)
4. **Images** - Nano Banana (Gemini 2.5 Flash Image) generation
5. **Video** - MoviePy 2.0 assembly with Ken Burns effects

## Quick Start

```bash
# 1. Clone/download the project
cd youtube_automation

# 2. Run setup (creates venv, installs deps)
chmod +x setup.sh
./setup.sh

# 3. Set your API key
export GEMINI_API_KEY='your-api-key-here'

# 4. Activate virtual environment
source venv/bin/activate

# 5. Test with dry run
python main.py --topic "Test Topic" --dry-run

# 6. Generate a real video
python main.py --topic "The Rise of AI in Healthcare"
```

## Requirements

- **Python 3.9+**
- **FFmpeg** (for video processing)
- **Gemini API Key** ([Get one here](https://aistudio.google.com/apikey))

### Install FFmpeg

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg

# Windows
# Download from https://ffmpeg.org/download.html
```

## Available Models (January 2026)

| Feature | Model | API |
|---------|-------|-----|
| Research/Script | `gemini-2.5-flash` | `generate_content()` |
| Text-to-Speech | `gemini-2.5-flash-preview-tts` | `generate_content()` with audio |
| Image Generation | `gemini-2.5-flash-image` (Nano Banana) | `generate_content()` with image |
| Image Generation Pro | `gemini-3-pro-image-preview` (Nano Banana Pro) | `generate_content()` with image |

### TTS Voices

Gemini TTS voices: `Aoede`, `Charon`, `Fenrir`, `Kore`, `Puck`, `Zephyr`, `Orbit`, `Nova`, `Vega`, `Lyra`

Edge TTS (free): `en-US-GuyNeural`, `en-US-JennyNeural`, `en-US-ChristopherNeural`, `en-US-AriaNeural`

## Usage

### Basic Usage

```bash
python main.py --topic "Your Video Topic"
```

### Options

```bash
python main.py --topic "Topic" --duration 5      # 5-minute video
python main.py --topic "Topic" --verbose         # Detailed logging
python main.py --topic "Topic" --dry-run         # Test without API calls
python main.py --topic "Topic" --config my.yaml  # Custom config
```

## Configuration

Edit `config/config.yaml` to customize:

```yaml
# API Settings
api:
  gemini_api_key: ""  # Or use GEMINI_API_KEY env var

# Research Settings
research:
  model: "gemini-2.5-flash"
  enable_grounding: true  # Google Search grounding
  temperature: 0.3

# Script Settings
script:
  target_duration_minutes: 10
  style: "educational"
  tone: "friendly"

# TTS Settings
tts:
  use_gemini_tts: false  # Set true for Gemini, false for Edge TTS (free)
  edge_tts:
    voice: "en-US-GuyNeural"
  gemini_tts:
    voice: "Kore"

# Image Generation (Nano Banana)
image:
  model: "nano_banana"  # or "nano_banana_pro"
  style_prefix: "high quality, cinematic, 4K"

# Video Settings
video:
  resolution:
    width: 1920
    height: 1080
  fps: 30
  ken_burns:
    enabled: true
    zoom_ratio: 1.1
  transitions:
    type: "crossfade"
    duration: 0.5
```

## Project Structure

```
youtube_automation/
├── config/
│   └── config.yaml          # Configuration
├── src/
│   ├── __init__.py
│   ├── researcher.py        # Gemini + Google Search grounding
│   ├── scriptwriter.py      # Script generation
│   ├── tts_generator.py     # Gemini TTS / Edge TTS
│   ├── image_generator.py   # Nano Banana image generation
│   ├── video_assembler.py   # MoviePy 2.0 video assembly
│   └── utils.py             # Utilities
├── prompts/
│   ├── research_prompt.txt  # Customizable research template
│   └── script_prompt.txt    # Customizable script template
├── main.py                  # CLI entry point
├── requirements.txt         # Dependencies
├── setup.sh                 # Setup script
└── README.md
```

## Output

Videos are saved to the `output/` directory:

```
output/
├── Your_Topic_20260111.mp4           # Final video
└── Your_Topic_20260111_metadata.json # Project metadata
```

## Cost Estimation

Per 10-minute video (approximate):

| Component | Model | Cost |
|-----------|-------|------|
| Research | gemini-2.5-flash | ~₹5 ($0.05) |
| Script | gemini-2.5-flash | ~₹9 ($0.10) |
| TTS | Edge TTS | **FREE** |
| TTS | Gemini TTS | ~₹18 ($0.20) |
| Images (15) | Nano Banana | ~₹45 ($0.50) |
| **Total** | | **~₹60-80 ($0.65-0.85)** |

## Troubleshooting

### "GEMINI_API_KEY not found"
```bash
export GEMINI_API_KEY='your-key-here'
```

### "FFmpeg not found"
Install FFmpeg (see Requirements section)

### Image generation fails
- Check API quota at [Google AI Studio](https://aistudio.google.com/)
- Try `nano_banana` instead of `nano_banana_pro`
- Reduce `delay_between_calls` in config

### MoviePy errors
Ensure you have MoviePy 2.0+:
```bash
pip install --upgrade moviepy>=2.0.0
```

## API Documentation

- [Gemini API](https://ai.google.dev/gemini-api/docs)
- [Nano Banana Image Generation](https://ai.google.dev/gemini-api/docs/image-generation)
- [Gemini TTS](https://ai.google.dev/gemini-api/docs/speech-generation)
- [MoviePy 2.0](https://zulko.github.io/moviepy/)

## License

MIT License - Feel free to use and modify.

## Disclaimer

- Generated content should be reviewed before publishing
- Respect YouTube's policies on AI-generated content
- Consider adding human oversight for quality assurance
