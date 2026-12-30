from collections.abc import Sequence

from nexusai.llm.errors import LLMError
from nexusai.llm.provider import LLMRequest, LLMResponse


class FakeLLMProvider:
    def __init__(self, output: Sequence[LLMResponse | LLMError]) -> None:
        self.output = list(output)
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if len(self.output) == 0:
            raise AssertionError(
                "FakeLLMProvider was called more often than its script allows"
            )
        first_output = self.output.pop(0)
        if isinstance(first_output, LLMError):
            raise first_output
        return first_output
