from abc import ABC, abstractmethod
from ...config import settings
from ..provider import ProviderFactory
from ...utils.log import log
from ...type import Msg_type
from langgraph.graph import StateGraph
from .baseAgent import BaseAgent

PROMPT="""
你现在需要根据各智能体讨论的结果做出回答。
注意你是一个聊天助手，你的发言应该限制在较短的长度，就像正常人之间的聊天一样。
"""

class HostAgent(BaseAgent):
    def __init__(self,prompt_file_path,state:StateGraph) -> None:
        super().__init__(prompt_file_path,state)
        self.prompt = PROMPT