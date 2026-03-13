from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic_settings import BaseSettings, SettingsConfigDict
import anthropic
import httpx
import os
from dotenv import load_dotenv
from typing import Optional
import logging
import markdown2

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()


# Configuration management with Pydantic
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    anthropic_api_key: str
    request_timeout: int = 30
    max_tokens: int = 2000


try:
    settings = Settings()
except Exception as e:
    logger.error(f"Configuration error: {e}")
    raise

app = FastAPI()

# Validate templates directory exists
if not os.path.exists("templates"):
    raise RuntimeError("Templates directory not found")

templates = Jinja2Templates(directory="templates")

# Initialize Anthropic client with validated API key
client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

# Allowed domains for GitHub (prevent SSRF)
ALLOWED_GITHUB_DOMAINS = [
    "raw.githubusercontent.com",
    "github.com"
]


def validate_github_url(url: str) -> bool:
    """Validate that URL is from allowed GitHub domains"""
    try:
        # Basic URL validation
        if not url.startswith(("http://", "https://")):
            return False

        # Check if domain is in allowed list
        for domain in ALLOWED_GITHUB_DOMAINS:
            if domain in url:
                return True
        return False
    except Exception:
        return False


async def get_github_code(github_url: str) -> str:
    """Fetch code from GitHub raw URL using async HTTP client"""

    # Validate URL first
    if not validate_github_url(github_url):
        raise ValueError("Invalid GitHub URL. Only github.com URLs are allowed.")

    # Convert GitHub URL to raw URL if needed
    if "github.com" in github_url and "/blob/" in github_url:
        github_url = github_url.replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/")

    async with httpx.AsyncClient(timeout=settings.request_timeout) as client:
        try:
            response = await client.get(github_url)
            response.raise_for_status()

            # Check if content is text (not binary)
            content_type = response.headers.get("content-type", "")
            if not any(
                    text_type in content_type for text_type in ["text", "application/json", "application/javascript"]):
                raise ValueError("URL does not point to a text file")

            return response.text
        except httpx.TimeoutException:
            raise ValueError("Request timed out while fetching GitHub code")
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise ValueError("GitHub file not found (404)")
            elif e.response.status_code == 403:
                raise ValueError("Access forbidden - file may be private or rate limited")
            else:
                raise ValueError(f"HTTP error: {e.response.status_code}")
        except Exception as e:
            raise ValueError(f"Error fetching GitHub code: {str(e)}")


async def analyze_code(code: str, language: str = "auto-detect") -> dict:
    """Send code to Claude for analysis"""

    # Validate input
    if not code or not code.strip():
        raise ValueError("Code cannot be empty")

    # Check token limits (rough estimate: 1 token ≈ 4 characters)
    estimated_tokens = len(code) / 4
    if estimated_tokens > 50000:  # Leave room for response
        raise ValueError("Code is too large (exceeds token limits). Please submit smaller files.")

    # This prompt is based on Scale AI evaluation experience
    # Context: This is a demo application, not a large-scale production system
    evaluation_prompt = f"""You are an expert code reviewer with experience evaluating AI-generated code across multiple languages and domains.

    Analyze the following code and provide a comprehensive quality assessment. This is a demonstration/prototype application, so evaluate it in that context rather than as a large-scale production system.
    ```
    {code}
    ```
    
    Focus on:
    - Code quality, structure, and best practices
    - Error handling and input validation
    - Security concerns relevant to the application's scope
    - Performance within the context of a demo/prototype
    
    Provide your analysis in the following structured format:
    
    **LANGUAGE DETECTED:** [Programming language]
    
    **OVERALL QUALITY SCORE:** [1-10]
    
    **STRENGTHS:**
    - [List 2-3 key strengths]
    
    **ISSUES FOUND:**
    **Critical Issues:**
    - [Any bugs, security vulnerabilities, or logic errors that would prevent the application from functioning]
    
    **Code Quality Issues:**
    - [Style, readability, maintainability concerns]
    
    **Performance Concerns:**
    - [Efficiency issues, potential bottlenecks for the current use case]
    
    **RECOMMENDATIONS:**
    1. [Specific actionable improvements for this context]
    2. [Additional suggestions]
    
    **EDGE CASES TO CONSIDER:**
    - [Potential edge cases or scenarios not handled]
    
    **VERDICT:** [One paragraph summary: Is this code well-written for its intended purpose as a demonstration tool? Why or why not?]
    """

    try:
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=settings.max_tokens,
            messages=[
                {"role": "user", "content": evaluation_prompt}
            ]
        )

        analysis_text = message.content[0].text

        # Convert markdown to HTML
        analysis_html = markdown2.markdown(
            analysis_text,
            extras=["fenced-code-blocks", "tables", "break-on-newline"]
        )

        logger.info(f"Code analysis completed. Tokens used: {message.usage.input_tokens + message.usage.output_tokens}")

        return {
            "success": True,
            "analysis": analysis_text,
            "analysis_html": analysis_html,
            "model": "claude-sonnet-4-20250514",
            "tokens_used": message.usage.input_tokens + message.usage.output_tokens
        }

    except anthropic.APIError as e:
        logger.error(f"Anthropic API error: {e}")
        return {
            "success": False,
            "error": f"AI service error: {str(e)}"
        }
    except Exception as e:
        logger.error(f"Unexpected error during code analysis: {e}")
        return {
            "success": False,
            "error": f"Analysis failed: {str(e)}"
        }


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Render the home page"""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/analyze", response_class=HTMLResponse)
async def analyze(
        request: Request,
        code: Optional[str] = Form(None),
        github_url: Optional[str] = Form(None)
):
    """Analyze code from direct input or GitHub URL"""

    try:
        # Determine source of code
        if github_url and github_url.strip():
            code_to_analyze = await get_github_code(github_url.strip())
            source = f"GitHub: {github_url}"
        elif code and code.strip():
            code_to_analyze = code.strip()
            source = "Direct Input"
        else:
            return templates.TemplateResponse("index.html", {
                "request": request,
                "error": "Please provide either code or a GitHub URL"
            })

        # Analyze the code
        result = await analyze_code(code_to_analyze)

        return templates.TemplateResponse("result.html", {
            "request": request,
            "source": source,
            "code": code_to_analyze,
            "result": result
        })

    except ValueError as e:
        # User-facing validation errors
        return templates.TemplateResponse("index.html", {
            "request": request,
            "error": str(e)
        })
    except Exception as e:
        logger.error(f"Unexpected error in analyze endpoint: {e}")
        return templates.TemplateResponse("index.html", {
            "request": request,
            "error": "An unexpected error occurred. Please try again."
        })


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "AI Code Reviewer"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)