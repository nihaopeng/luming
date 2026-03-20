import json
import os
import subprocess
import sys
from time import sleep
from typing import AsyncGenerator
import httpx
from ..config import settings
import asyncio
from ..type import Msg_type
from .skills import load_skills, get_available_skills
from ..utils.log import log
from .provider import ProviderFactory

class Luming:
    def __init__(self):
        self.registry = load_skills()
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
        
    async def accept_msg(self,msg_type,msg:str) -> AsyncGenerator[Msg_type, str]:
        if msg_type == Msg_type.USERQ:
            async for response in self.userq_trigger(msg):
                yield response

    async def userq_trigger(self, user_input):
        async for response in self.run_async(user_input):
            yield response
    
    async def run_async(self, user_input):
        sys_prompt = self.sys_prompt_concat()
        context = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_input, "name":"user"},
        ]
        while True:
            message = await self.request_llm(context)
            response = message["choices"][0]["message"]["content"]
            if response.startswith("{"):
                try:
                    # log(response)
                    tool_call = json.loads(response)
                    cmd = tool_call["command"]
                    # 执行命令并捕获输出
                    result = subprocess.run(
                        cmd,
                        shell=True,
                        capture_output=True,
                        text=True
                    )
                    # 记录命令和输出
                    context.append({"role": "assistant", "content": f"{response}"})
                    context.append({"role": "user", "content": f"\nTool call stdout:{result.stdout}\nTool call stderr:{result.stderr}","name":"function caller"})
                    yield Msg_type.TOOLCALL,f"tool call:{cmd}"
                except Exception as e:
                    # context.append({"role": "assistant", "content": f"\nTool call{str(e)}"})
                    context.append({"role":"user", "content": f"your output is wrong format because:{str(e)}","name":"function caller"})
            else:
                # 最终返回 拼接结果 + 最终回复
                yield Msg_type.USERQ,response
                break
    
    def sys_prompt_concat(self):
        assistant_desc = open() # TODO
        skills_desc = self.get_skills_metadata()
        return f"{assistant_desc}\nAvailable skills:\n{skills_desc}"
    
    def get_skills_metadata(self) -> str:
        skills_prompt = ""
        for skill in self.registry.list_all():
            skills_prompt += f"{skill.name}: {skill.description}"
        return skills_prompt
        
    async def request_llm(self, context: list) -> str:
        """
        请求LLM提供商进行聊天补全
        Args:
            context: 消息上下文列表
        Returns:
            API响应数据
        """
        try:
            # 验证提供商配置
            if not self.llm_provider.validate_config():
                raise ValueError(f"{self.provider_type}提供商配置无效")
            # 调用提供商接口
            response = await self.llm_provider.chat_completion(
                messages=context,
                model=self.model,
                temperature=0.7,
            )
            return response
        except Exception as e:
            log(f"LLM请求失败: {e}")
            raise RuntimeError(f"LLM请求失败: {e}")