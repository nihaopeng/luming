from abc import ABC, abstractmethod
from ...config import settings
from ..provider import ProviderFactory
from ...utils.log import log
from ...type import Msg_type
from langgraph.graph import StateGraph
from .baseAgent import BaseAgent

PROMPT="""
你是负责逻辑推理的智能体，你需要根据事件或者其他智能体的意见，推导出潜在信息
"""

class LogicAgent(BaseAgent):
    def __init__(self,prompt_file_path,state:StateGraph) -> None:
        super().__init__(prompt_file_path,state)