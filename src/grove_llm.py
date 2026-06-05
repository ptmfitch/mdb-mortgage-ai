from langchain_openai import ChatOpenAI

from src.config import Settings, get_settings


def get_llm(settings: Settings | None = None, temperature: float = 0) -> ChatOpenAI:
    cfg = settings or get_settings()
    return ChatOpenAI(
        base_url=cfg.grove_base_url,
        api_key=cfg.grove_api_key,
        model=cfg.grove_model,
        temperature=temperature,
        default_headers={"api-key": cfg.grove_api_key},
    )
