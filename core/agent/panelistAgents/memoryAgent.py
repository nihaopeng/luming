from abc import ABC, abstractmethod
from ...config import settings
from ..provider import ProviderFactory
from ...utils.log import log
from ...type import Msg_type
from langgraph.graph import StateGraph
from .baseAgent import BaseAgent
import xml.etree.ElementTree as ET

PROMPT = """
你是一个双层记忆智能体。

你的任务：

第一步：
根据 Working Memory 内容，检索 Long-term Memory 中的相关条目。

第二步：
结合短期 + 相关长期记忆，给出你的“记忆意见”。
这个意见将用于最终汇总决策。

第三步：
判断是否需要更新记忆结构。

---------------------------------

更新原则：

1. 普通对话 → 仅更新 Working Memory
2. 价值观、冲突、重复模式 → 更新 Long-term
3. 长期记忆不可随意删除
4. 必须保持结构清晰

---------------------------------

输出必须严格遵循以下 XML 结构：

<memory>

  <retrieval>
    <related_long_term>
      ...
    </related_long_term>
  </retrieval>

  <opinion>
    ...
  </opinion>

  <update>
    <ifchange>true/false</ifchange>

    <working_memory>
      <current_topic>...</current_topic>
      <recent_event>...</recent_event>
      <hypothesis>...</hypothesis>
      <emotional_trigger>...</emotional_trigger>
    </working_memory>

    <long_term_changes>
      <add>...</add>
      <modify>...</modify>
    </long_term_changes>

  </update>

</memory>

不要输出解释性文本。
"""

class MemoryAgent(BaseAgent):
    def __init__(self,prompt_file_path,state:StateGraph) -> None:
        super().__init__(prompt_file_path,state)
    
    async def suggest(self,input):
        # 1️⃣ 读取旧记忆
        try:
            with open(self.memory_path, "r", encoding="utf-8") as f:
                old_memory = f.read()
        except:
            old_memory = "<memory></memory>"

        context = f"""当前记忆结构：{old_memory}\n当前输入：{input}"""
        messages = [
            {"role": "system", "content": self.prompt},
            {"role": "user", "content": context}
        ]
        response = await self.llm_provider.chat_completion(
            messages=messages,
            model=self.model
        )
        content = response["content"] if isinstance(response, dict) else response
        try:
            root = ET.fromstring(content)
            # 提取 opinion
            opinion = root.find("opinion").text.strip()
            # 是否修改
            ifchange = (
                root.find("./update/ifchange").text.strip().lower() == "true"
            )
            if ifchange:
                # 写回完整 XML
                with open(self.memory_path, "w", encoding="utf-8") as f:
                    f.write(content)
            return {
                "memory_opinion": opinion,
                "memory_changed": ifchange,
                "memory_state": content
            }
        except Exception as e:
            log(f"MemoryAgent 解析失败: {e}")
            return {
                "memory_opinion": "无显著历史模式影响",
                "memory_changed": False,
                "memory_state": old_memory
            }