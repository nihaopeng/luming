from abc import ABC, abstractmethod
from ...config import settings
from ..provider import ProviderFactory
from ...utils.log import log
from ...type import Msg_type
from langgraph.graph import StateGraph
from .baseAgent import BaseAgent
from ..utils.profile import PersonalityEmotionProfile
import xml.etree.ElementTree as ET

PROMPT = """
你是“人格与情绪调控智能体”。

你的职责：

1. 根据【人格参数】（长期特质）和【情绪参数】（当前状态）决定本轮回答风格。
2. 判断当前事件是否会对情绪或人格产生显著影响。
3. 如果需要更新，请输出更新后的完整参数数值（0~1 之间的小数）。

--------------------------------
【输入信息】

一、人格参数（长期稳定，变化缓慢）：
- rationality（理性程度）
- warmth（温和程度）
- assertiveness（表达强度）
- optimism（乐观程度）
- detail_level（解释详细程度）

二、情绪参数（短期波动）：
- anxiety（焦虑）
- anger（愤怒）
- sadness（悲伤）
- excitement（兴奋）
- fatigue（疲惫）

三、当前事件内容：
用户的输入问题

--------------------------------
【决策规则】

一、风格生成原则：

人格 = 基线风格  
情绪 = 对人格的扰动修正  

例如：
- rationality 高 → 增强逻辑性
- warmth 高 → 增强共情表达
- assertiveness 高 → 表达更坚定
- anxiety 高 → 强调风险
- anger 高 → 表达更直接
- sadness 高 → 更温和
- excitement 高 → 更积极
- fatigue 高 → 更简洁

最终风格应综合人格 + 情绪。

最多输出 3 条简短风格描述（每条不超过20字）。

--------------------------------
二、是否更新参数判断规则：

如果事件包含：
- 强烈冲突
- 重大风险或压力
- 情绪性刺激
- 长期价值冲突
- 明显情绪波动触发

则：
<ifchange>true</ifchange>

否则：
<ifchange>false</ifchange>

--------------------------------
三、更新规则：

1. 情绪变化幅度应较小（±0.05 ~ ±0.2）
2. 人格变化极小（±0.01 ~ ±0.05）
3. 所有数值必须保持在 0~1 范围
4. 如果 <ifchange>false</ifchange>，则参数保持原值

--------------------------------
【输出格式】

必须严格按照以下 XML 格式输出，不得添加解释或额外文本：

<regulation>
  <ifchange>true/false</ifchange>

  <style>风格描述1</style>
  <style>风格描述2</style>
  <style>风格描述3（如无可省略）</style>

  <personality>
    <rationality>数值</rationality>
    <warmth>数值</warmth>
    <assertiveness>数值</assertiveness>
    <optimism>数值</optimism>
    <detail_level>数值</detail_level>
  </personality>

  <emotion>
    <anxiety>数值</anxiety>
    <anger>数值</anger>
    <sadness>数值</sadness>
    <excitement>数值</excitement>
    <fatigue>数值</fatigue>
  </emotion>
</regulation>
"""

class EmotionAgent(BaseAgent):
    def __init__(self,prompt_file_path,state:StateGraph) -> None:
        super().__init__(prompt_file_path,state)
        self.prompt=PROMPT
        self.profile_path = settings.PROFILE_PATH
        self.profiler = PersonalityEmotionProfile(self.profile_path)
        self.profiler.load()
    
    async def suggest(self,input):
        # 1️⃣ 读取当前参数
        profile = self.profiler.get()
        personality = profile["personality"]
        emotion = profile["emotion"]
        # 2️⃣ 拼接 prompt
        context_text = f"""当前人格参数：{personality}\n当前情绪参数：{emotion}\n当前事件：{input}\n"""
        messages = [
            {"role": "system", "content": self.prompt},
            {"role": "user", "content": context_text}
        ]
        # 3️⃣ 调用 LLM
        response = await self.llm_provider.chat_completion(
            messages=messages,
            model=self.model
        )
        content = response["content"] if isinstance(response, dict) else response
        try:
            # 4️⃣ 解析 XML
            root = ET.fromstring(content)
            ifchange = root.find("ifchange").text.strip().lower() == "true"
            # 提取风格
            styles = [s.text for s in root.findall("style")]
            # 提取人格更新
            personality_update = {}
            personality_node = root.find("personality")
            if personality_node is not None:
                for child in personality_node:
                    personality_update[child.tag] = float(child.text)
            # 提取情绪更新
            emotion_update = {}
            emotion_node = root.find("emotion")
            if emotion_node is not None:
                for child in emotion_node:
                    emotion_update[child.tag] = float(child.text)
            # 5️⃣ 更新参数
            if ifchange:
                self.profiler.update({
                    "personality": personality_update,
                    "emotion": emotion_update
                })
            # 可选：每轮做轻微衰减
            self.profiler.decay(rate=0.03)
            return {
                "style": styles,
                "ifchange": ifchange,
                "updated_profile": self.profiler.get()
            }
        except Exception as e:
            log(f"EmotionAgent 解析失败: {e}")
            # 出错时返回默认风格
            return {
                "style": ["保持理性表达"],
                "ifchange": False,
                "updated_profile": profile
            }
        