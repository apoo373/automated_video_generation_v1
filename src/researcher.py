"""
Research module using Gemini with Google Search grounding.

Conducts comprehensive research on topics using Gemini 2.5 Flash
with real-time Google Search grounding for accurate, up-to-date information.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

from google import genai
from google.genai import types


@dataclass
class ResearchResult:
    """Contains research output and metadata."""
    topic: str
    content: str
    sources: List[Dict[str, str]]
    word_count: int


class Researcher:
    """
    Conducts research using Gemini with Google Search grounding.
    
    Uses the google-genai SDK to leverage real-time search capabilities
    for accurate, current information.
    """
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        """
        Initialize the researcher.
        
        Args:
            config: Configuration dictionary
            logger: Optional logger instance
        """
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        
        # Get API key
        api_key = config.get('api', {}).get('gemini_api_key')
        if not api_key:
            raise ValueError("Gemini API key not found in config")
        
        # Initialize client
        self.client = genai.Client(api_key=api_key)
        
        # Research settings
        research_config = config.get('research', {})
        self.model = research_config.get('model', 'gemini-2.5-flash')
        self.enable_grounding = research_config.get('enable_grounding', True)
        self.temperature = research_config.get('temperature', 0.3)
        self.max_output_tokens = research_config.get('max_output_tokens', 8000)
        
        # Load research prompt template
        self.prompt_template = self._load_prompt_template()
        
        self.logger.info(f"Researcher initialized with model: {self.model}")
        if self.enable_grounding:
            self.logger.info("Google Search grounding enabled")
    
    def _load_prompt_template(self) -> str:
        """Load the research prompt template."""
        prompt_path = Path(__file__).parent.parent / "prompts" / "research_prompt.txt"
        
        if prompt_path.exists():
            return prompt_path.read_text()
        
        # Default template
        return """You are a research assistant preparing comprehensive research for a YouTube video.

TOPIC: {topic}

Please provide detailed, accurate, and well-organized research on this topic. Include:

80: 
81: 1. **Overview**: A clear introduction to the topic
82: 2. **Key Facts**: Important statistics, dates, and verified information
83: 3. **Main Points**: 5-7 key points that should be covered
84: 4. **Interesting Details**: Engaging facts that would interest viewers
85: 5. **Recent Developments**: Any recent news or updates (if applicable)
86: 6. **Expert Opinions**: Notable quotes or perspectives from experts
87: 7. **Common Misconceptions**: Any myths that should be addressed
88: 8. **Visual Data Points**: List 3-4 specific statistics or trends that would look good as a chart or graph (e.g., "EV Sales 2020-2025", "Market Share by Company").
89: 
90: Format your research in a clear, organized manner that will help create an engaging video script.
91: Focus on accuracy and cite your sources where possible.

TARGET AUDIENCE: General YouTube audience interested in learning
TONE: Educational but engaging
LENGTH: Comprehensive enough for a {duration}-minute video"""
    
    def research(self, topic: str, duration_minutes: int = 10) -> ResearchResult:
        """
        Conduct research on a topic.
        
        Args:
            topic: The topic to research
            duration_minutes: Target video duration for depth calibration
            
        Returns:
            ResearchResult with content and metadata
        """
        self.logger.info(f"Researching topic: {topic}")
        
        # Prepare the prompt
        prompt = self.prompt_template.format(
            topic=topic,
            duration=duration_minutes
        )
        
        # Configure tools (Google Search grounding)
        tools = []
        if self.enable_grounding:
            tools.append(types.Tool(google_search=types.GoogleSearch()))
        
        try:
            # Make the API call
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=self.temperature,
                    max_output_tokens=self.max_output_tokens,
                    tools=tools if tools else None,
                )
            )
            
            # Extract content
            content = self._extract_content(response)
            
            # Extract sources from grounding metadata
            sources = self._extract_sources(response)
            
            word_count = len(content.split())
            
            self.logger.info(f"Research complete: {word_count} words, {len(sources)} sources")
            
            return ResearchResult(
                topic=topic,
                content=content,
                sources=sources,
                word_count=word_count
            )
            
        except Exception as e:
            self.logger.error(f"Research failed: {str(e)}")
            raise
    
    def _extract_content(self, response) -> str:
        """Extract text content from Gemini response."""
        content_parts = []
        
        # Handle different response structures
        if hasattr(response, 'text'):
            return response.text
        
        if hasattr(response, 'candidates') and response.candidates:
            candidate = response.candidates[0]
            if hasattr(candidate, 'content') and candidate.content:
                for part in candidate.content.parts:
                    if hasattr(part, 'text') and part.text:
                        content_parts.append(part.text)
        
        return '\n'.join(content_parts) if content_parts else ""
    
    def _extract_sources(self, response) -> List[Dict[str, str]]:
        """Extract source citations from grounding metadata."""
        sources = []
        
        try:
            # Check for grounding metadata
            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                
                # Look for grounding metadata in various locations
                grounding_metadata = None
                
                if hasattr(candidate, 'grounding_metadata'):
                    grounding_metadata = candidate.grounding_metadata
                elif hasattr(candidate, 'groundingMetadata'):
                    grounding_metadata = candidate.groundingMetadata
                
                if grounding_metadata:
                    # Extract search entry point if available
                    if hasattr(grounding_metadata, 'search_entry_point'):
                        sep = grounding_metadata.search_entry_point
                        if hasattr(sep, 'rendered_content'):
                            sources.append({
                                'type': 'search_query',
                                'content': str(sep.rendered_content)[:200]
                            })
                    
                    # Extract grounding chunks/sources
                    chunks = None
                    if hasattr(grounding_metadata, 'grounding_chunks'):
                        chunks = grounding_metadata.grounding_chunks
                    elif hasattr(grounding_metadata, 'groundingChunks'):
                        chunks = grounding_metadata.groundingChunks
                    
                    if chunks:
                        for chunk in chunks[:10]:  # Limit to 10 sources
                            source = {}
                            
                            if hasattr(chunk, 'web'):
                                web = chunk.web
                                if hasattr(web, 'uri'):
                                    source['url'] = web.uri
                                if hasattr(web, 'title'):
                                    source['title'] = web.title
                            
                            if source:
                                sources.append(source)
                    
                    # Extract support chunks
                    supports = None
                    if hasattr(grounding_metadata, 'grounding_supports'):
                        supports = grounding_metadata.grounding_supports
                    elif hasattr(grounding_metadata, 'groundingSupports'):
                        supports = grounding_metadata.groundingSupports
                    
                    if supports:
                        for support in supports[:5]:
                            if hasattr(support, 'segment') and hasattr(support.segment, 'text'):
                                sources.append({
                                    'type': 'supporting_text',
                                    'content': support.segment.text[:200]
                                })
        
        except Exception as e:
            self.logger.debug(f"Could not extract grounding sources: {e}")
        
        return sources
    
    def research_with_focus(self, topic: str, focus_areas: List[str], 
                           duration_minutes: int = 10) -> ResearchResult:
        """
        Conduct focused research with specific areas of interest.
        
        Args:
            topic: Main topic
            focus_areas: Specific aspects to focus on
            duration_minutes: Target duration
            
        Returns:
            ResearchResult
        """
        focus_list = '\n'.join(f"- {area}" for area in focus_areas)
        
        enhanced_prompt = f"""Research the following topic with special focus on the specified areas:

TOPIC: {topic}

FOCUS AREAS:
{focus_list}

Provide comprehensive, accurate research suitable for a {duration_minutes}-minute YouTube video.
Pay special attention to the focus areas listed above, but also cover general aspects of the topic.
Include relevant statistics, expert opinions, and recent developments.
Organize the information in a logical flow suitable for video content."""

        # Store original template and replace temporarily
        original_template = self.prompt_template
        self.prompt_template = enhanced_prompt
        
        try:
            result = self.research(topic, duration_minutes)
        finally:
            self.prompt_template = original_template
        
        return result


if __name__ == "__main__":
    import os
    
    # Test the researcher
    api_key = os.environ.get('GEMINI_API_KEY')
    
    if api_key:
        config = {
            'api': {'gemini_api_key': api_key},
            'research': {
                'model': 'gemini-2.5-flash',
                'enable_grounding': True,
                'temperature': 0.3,
            }
        }
        
        logging.basicConfig(level=logging.INFO)
        researcher = Researcher(config)
        
        result = researcher.research("The Rise of Electric Vehicles in 2025", duration_minutes=5)
        
        print(f"\n{'='*60}")
        print(f"Topic: {result.topic}")
        print(f"Word Count: {result.word_count}")
        print(f"Sources: {len(result.sources)}")
        print(f"{'='*60}")
        print(result.content[:1000] + "...")
        
        if result.sources:
            print(f"\nSources:")
            for source in result.sources[:5]:
                print(f"  - {source}")
    else:
        print("Set GEMINI_API_KEY environment variable to test")
