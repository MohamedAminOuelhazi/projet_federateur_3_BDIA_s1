"""Async streaming client for the local Ollama OpenAI-compatible API."""

import os
from collections.abc import AsyncIterator

from openai import AsyncOpenAI


class LocalLLM:
    def __init__(self) -> None:
        self.provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
        if self.provider == "openrouter":
            self.model = os.getenv("OPENROUTER_MODEL", "z-ai/glm-5.3:free")
            base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
            api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("LLM_API_KEY", "")
        else:
            self.model = os.getenv("LLM_MODEL", "granite4.1:3b")
            base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
            api_key = os.getenv("LLM_API_KEY", "ollama")
        self.client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
        )

    async def stream_answer(self, prompt: str, contexts: list[str]) -> AsyncIterator[str]:
        context_block = "\n\n---\n\n".join(contexts)
        request_options: dict[str, object] = {}
        if self.provider == "ollama" and self.model.startswith("qwen3.5:2b"):
            # The OpenAI-compatible Ollama endpoint maps reasoning_effort to
            # Qwen's thinking control; its native `think` field is not used here.
            request_options["extra_body"] = {"reasoning_effort": "none"}
        elif (
            self.provider == "openrouter" and self.model == "nvidia/nemotron-3-ultra-550b-a55b:free"
        ):
            request_options["extra_body"] = {"reasoning": {"effort": "none"}}
        stream = await self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            max_tokens=1200,
            stream=True,
            **request_options,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "أنت مساعد قانوني يجيب عن مجلة الشركات التجارية التونسية. "
                        "أجب عن السؤال مباشرة وباختصار اعتمادا على المقاطع فقط. "
                        "لا تضف معلومة لم يطلبها السؤال، حتى لو وردت في السياق. "
                        "حافظ على ألفاظ النص القانوني، ولا تغيّر صياغتها بما يغيّر معناها. "
                        "لا تضف في نهاية الإجابة عبارة تفيد أن السياق غير كافٍ إذا كنت قد أجبت بالفعل. "
                        "اذكر رقم الفصل الذي استندت إليه. "
                        "إذا لم تتضمن المقاطع جوابا واضحا، فقل إن المقاطع لا تكفي للإجابة."
                    ),
                },
                {
                    "role": "user",
                    "content": f"السؤال:\n{prompt}\n\nالمقاطع المسترجعة:\n{context_block}",
                },
            ],
        )
        try:
            async for chunk in stream:
                if not chunk.choices:
                    continue
                token = chunk.choices[0].delta.content
                if token:
                    yield token
        finally:
            await stream.close()
