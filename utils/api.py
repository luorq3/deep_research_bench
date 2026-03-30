import os
from typing import Optional, Dict, Any
from openai import OpenAI
import requests
import logging


logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


logging.getLogger('openai').setLevel(logging.WARNING)
logging.getLogger('httpx').setLevel(logging.WARNING)

# Read API keys from environment variables
# Support both BAILIAN_API_KEY (preferred) and GEMINI_API_KEY (fallback)
API_KEY = os.environ.get("BAILIAN_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
READ_API_KEY = os.environ.get("JINA_API_KEY", "")

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
FACT_Model = "qwen3.5-plus"
Model = "qwen3.5-plus"

class AIClient:

    def __init__(self, api_key=API_KEY, model=Model):
        self.api_key = api_key or os.environ.get("BAILIAN_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("API key not provided! Please set BAILIAN_API_KEY or GEMINI_API_KEY environment variable.")

        base_url = os.environ.get("BAILIAN_BASE_URL", DEFAULT_BASE_URL)
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=base_url,
            timeout=600,
        )
        self.model = model

    def generate(self, user_prompt: str, system_prompt: str = "", model: Optional[str] = None) -> str:
        """
        Generate text response
        """
        model_to_use = model or self.model

        # Build messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        try:
            response = self.client.chat.completions.create(
                model=model_to_use,
                messages=messages,
                temperature=0.0,
                extra_body={"enable_thinking": True},
            )

            return response.choices[0].message.content or ""

        except Exception as e:
            raise Exception(f"Failed to generate content: {str(e)}")

class WebScrapingJinaTool:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("JINA_API_KEY")
        if not self.api_key:
            raise ValueError("Jina API key not provided! Please set JINA_API_KEY environment variable.")

    def __call__(self, url: str) -> Dict[str, Any]:
        try:
            jina_url = f'https://r.jina.ai/{url}'
            headers = {
                "Accept": "application/json",
                'Authorization': self.api_key,
                'X-Timeout': "60000",
                "X-With-Generated-Alt": "true",
            }
            response = requests.get(jina_url, headers=headers)

            if response.status_code != 200:
                raise Exception(f"Jina AI Reader Failed for {url}: {response.status_code}")

            response_dict = response.json()

            return {
                'url': response_dict['data']['url'],
                'title': response_dict['data']['title'],
                'description': response_dict['data']['description'],
                'content': response_dict['data']['content'],
                'publish_time': response_dict['data'].get('publishedTime', 'unknown')
            }

        except Exception as e:
            logger.error(str(e))
            return {
                'url': url,
                'content': '',
                'error': str(e)
            }

jina_tool = WebScrapingJinaTool()

def scrape_url(url: str) -> Dict[str, Any]:
    return jina_tool(url)

def call_model(user_prompt: str) -> str:
    client = AIClient(model=FACT_Model)
    return client.generate(user_prompt)

if __name__ == "__main__":
    url = ""
    result = scrape_url(url)
    print(result)
