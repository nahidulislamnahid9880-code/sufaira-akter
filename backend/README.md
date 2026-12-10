# Sufaira Akter — Hybrid AI Backend (FastAPI)

Secure Python FastAPI backend that powers the **Sufaira Akter (সুফাইরা আক্তার)** Android Voice AI Assistant.

## Features
- **Primary AI:** OpenAI API (`gpt-4o-mini` by default)
- **Automatic Fallback AI:** Google Gemini API (`gemini-3.5-flash-lite` by default)
- **Agent Planner:** Structured Bengali replies, multi-step tool breakdown, and mandatory confirmation flags for sensitive Android actions (`dial_number`, `prepare_sms`, `adjust_device_setting`)
- **Security:** Bearer token authentication (`SUFAIRA_CLIENT_TOKENS`), sliding-window rate limiting, Pydantic input validation, strict URL validation, and zero secret exposure to the APK
- **API Docs:** Interactive Swagger UI at `/docs` and ReDoc at `/redoc`

## Quick Start

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Generate a strong client Bearer token:
openssl rand -hex 32
```

Edit `.env` and fill in:
- `OPENAI_API_KEY`
- `GEMINI_API_KEY`
- `SUFAIRA_CLIENT_TOKENS` (paste the generated token; enter the same token in the Android app Settings screen)

Run locally:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
```

Run backend tests:
```bash
pytest -v
```
