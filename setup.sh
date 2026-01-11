#!/bin/bash
# YouTube Video Automation - Setup Script
# Run this script to set up the project environment

set -e  # Exit on error

echo "========================================"
echo "YouTube Video Automation - Setup"
echo "========================================"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check Python version
echo -e "\n${YELLOW}Checking Python version...${NC}"
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2)
    echo -e "${GREEN}✓ Python $PYTHON_VERSION found${NC}"
else
    echo -e "${RED}✗ Python 3 not found. Please install Python 3.9+${NC}"
    exit 1
fi

# Check for FFmpeg
echo -e "\n${YELLOW}Checking FFmpeg...${NC}"
if command -v ffmpeg &> /dev/null; then
    FFMPEG_VERSION=$(ffmpeg -version 2>&1 | head -n1)
    echo -e "${GREEN}✓ FFmpeg found${NC}"
else
    echo -e "${RED}✗ FFmpeg not found${NC}"
    echo "  Install with:"
    echo "    macOS:  brew install ffmpeg"
    echo "    Ubuntu: sudo apt install ffmpeg"
    echo "    Windows: Download from https://ffmpeg.org/download.html"
    exit 1
fi

# Create virtual environment
echo -e "\n${YELLOW}Creating virtual environment...${NC}"
if [ -d "venv" ]; then
    echo "  Virtual environment already exists"
else
    python3 -m venv venv
    echo -e "${GREEN}✓ Virtual environment created${NC}"
fi

# Activate virtual environment
echo -e "\n${YELLOW}Activating virtual environment...${NC}"
source venv/bin/activate
echo -e "${GREEN}✓ Virtual environment activated${NC}"

# Upgrade pip
echo -e "\n${YELLOW}Upgrading pip...${NC}"
pip install --upgrade pip

# Install dependencies
echo -e "\n${YELLOW}Installing dependencies...${NC}"
pip install -r requirements.txt

# Create necessary directories
echo -e "\n${YELLOW}Creating directories...${NC}"
mkdir -p output temp logs .cache
echo -e "${GREEN}✓ Directories created${NC}"

# Check for API key
echo -e "\n${YELLOW}Checking Gemini API key...${NC}"
if [ -z "$GEMINI_API_KEY" ]; then
    echo -e "${YELLOW}! GEMINI_API_KEY not set${NC}"
    echo ""
    echo "  Set your API key with:"
    echo "    export GEMINI_API_KEY='your-api-key-here'"
    echo ""
    echo "  Or add it to config/config.yaml"
    echo ""
    echo "  Get your API key from: https://aistudio.google.com/apikey"
else
    echo -e "${GREEN}✓ GEMINI_API_KEY is set${NC}"
fi

# Final message
echo ""
echo "========================================"
echo -e "${GREEN}Setup Complete!${NC}"
echo "========================================"
echo ""
echo "Next steps:"
echo "  1. Set your API key (if not done):"
echo "     export GEMINI_API_KEY='your-key'"
echo ""
echo "  2. Activate the virtual environment:"
echo "     source venv/bin/activate"
echo ""
echo "  3. Run a test:"
echo "     python main.py --topic 'Test Topic' --dry-run"
echo ""
echo "  4. Generate a real video:"
echo "     python main.py --topic 'Your Video Topic'"
echo ""
echo "Available Gemini models (January 2026):"
echo "  - Research/Script: gemini-2.5-flash"
echo "  - TTS: gemini-2.5-flash-preview-tts"
echo "  - Images: gemini-2.5-flash-image (Nano Banana)"
echo ""
