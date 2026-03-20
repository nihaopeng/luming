from abc import ABC, abstractmethod
from typing import Any, Dict, TypedDict
from ...config import settings
from ..provider import ProviderFactory
from ...utils.log import log
from ...type import Msg_type
from langgraph.graph import StateGraph

class AgentState(TypedDict):
    user_input: str
    blackboard: Dict[str, Any]
    final_answer: str

class BaseAgent(ABC):
    def __init__(self,state:StateGraph) -> None:
        self.prompt = ""
        self.state = state
        # 初始化LLM提供商
        self.provider_type = settings.LLM_PROVIDER
        self.model = settings.LLM_MODEL
        try:
            provider_config = settings.get_provider_config(self.provider_type)
            self.llm_provider = ProviderFactory.create_provider(
                self.provider_type,
                **provider_config
            )
            log(f"已初始化LLM提供商: {self.provider_type}, 模型: {self.model}")
        except Exception as e:
            log(f"初始化LLM提供商失败: {e}")
    
    @abstractmethod
    async def suggest(self, state: AgentState) -> dict:
        context = [
            {"role": "system", "content": self.prompt},
            {"role": "user", "content": state["user_input"]},
        ]
        response = await self.llm_provider.chat_completion(
            messages=context,
            model=self.model
        )
        content = response["choices"][0]["message"]["content"]
        return content
        
    async def __call__(self, state: AgentState) -> Any:
        content = await self.run(state)
        return {"blackboard": {
                **state.get("blackboard", {}),
                self.__class__.__name__: content
            }}