import json
import shlex
import subprocess
from .baseAgent import BaseAgent
from ...type import Msg_type
import xml.etree.ElementTree as ET

MAX_TOOL_CALLS = 5

ALLOWED_COMMANDS = {
    "ls",
    "pwd",
    "echo",
    "cat"
}

PROMPT = """
You are an interpreter that translates natural language into formatted XML output.

When calling a tool:
- Output ONLY valid XML
- No explanation
- No markdown
- No extra text
- No JSON
- No comments

-------------------------------------

XML format for tool call:

<tool_call>
  <tool_use>skill_name</tool_use>
  <command>command_string</command>
</tool_call>

-------------------------------------

XML format if no tool is required:

<response>
  natural language answer
</response>

-------------------------------------

You MUST follow this reasoning process:

1. You MUST first query the skill description using get_skill.
2. To query a skill description, use:

<tool_call>
  <tool_use>get_skill</tool_use>
  <command>
    python -c "from core.agent.skills import load_skills;registry = load_skills();print(registry.get('<skill_name>').get_prompt())"
  </command>
</tool_call>

3. NEVER assume a command exists.
4. Even when executing on terminal, you MUST get skill description first.
5. If no tool is required, respond using <response> format.

-------------------------------------

Output ONLY XML.
Do not output explanations.
Do not output reasoning.
"""

class RealityAgent(BaseAgent):
    
    def __init__(self, prompt_file_path) -> None:
        super().__init__(prompt_file_path)
        self.prompt=PROMPT
        
    async def suggest(self, user_input):
        context = [
            {"role": "system", "content": self.prompt},
            {"role": "user", "content": user_input}
        ]
        tool_call_count = 0
        MAX_TOOL_CALLS = 5
        while tool_call_count < MAX_TOOL_CALLS:
            message = await self.request_llm(context)
            response = message["choices"][0]["message"]["content"].strip()
            parsed = self._safe_parse_xml(response)
            # ---------- 如果是 tool_call ----------
            if parsed and parsed["type"] == "tool_call":
                cmd = parsed.get("command")
                tool_name = parsed.get("tool_use")
                if not cmd:
                    context.append({
                        "role": "user",
                        "content": "Tool call missing <command> field.",
                        "name": "function_caller"
                    })
                    continue
                parsed_cmd = shlex.split(cmd)
                if parsed_cmd[0] not in ALLOWED_COMMANDS:
                    context.append({
                        "role": "user",
                        "content": f"Command '{parsed_cmd[0]}' is not allowed.",
                        "name": "function_caller"
                    })
                    continue
                try:
                    result = subprocess.run(
                        parsed_cmd,
                        capture_output=True,
                        text=True
                    )
                    tool_call_count += 1
                    # 记录 assistant 的 XML 调用
                    context.append({
                        "role": "assistant",
                        "content": response
                    })
                    # 把工具执行结果回传给模型
                    context.append({
                        "role": "user",
                        "content": f"""Tool call result:stdout:{result.stdout}\nstderr:{result.stderr}\n""",
                        "name": "function_caller"
                    })
                    return f"tool call: {cmd}"
                except Exception as e:
                    context.append({
                        "role": "user",
                        "content": f"Tool execution error: {str(e)}",
                        "name": "function_caller"
                    })
            # ---------- 如果是最终回答 ----------
            elif parsed and parsed["type"] == "response":
                return parsed["content"]
            # ---------- 无法解析 ----------
            else:
                return response
        return "Tool call limit reached."
        
    def _safe_parse_xml(self, text: str):
        try:
            root = ET.fromstring(text.strip())
            if root.tag == "tool_call":
                return {
                    "type": "tool_call",
                    "tool_use": root.find("tool_use").text.strip(),
                    "command": root.find("command").text.strip()
                }
            elif root.tag == "response":
                return {
                    "type": "response",
                    "content": root.text.strip() if root.text else ""
                }
        except Exception:
            return None
        return None