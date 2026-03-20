from typing import TypedDict, Dict, Any
from langgraph.graph import StateGraph, END
import asyncio
import httpx

class AgentState(TypedDict):
    user_input: str
    retrieved_memory: str
    blackboard: Dict[str, Any]
    personality: str
    final_answer: str
    
class MultiAgentSystem:

    def __init__(self, api_key, base_url):
        self.api_key = api_key
        self.base_url = base_url
        self.long_term_memory = []

        self.PERSONALITY_PRESETS = {
            "calm": {"logic": 1.5, "emotion": 0.7, "memory": 1.2, "function": 1.0},
            "emotional": {"logic": 0.8, "emotion": 1.6, "memory": 1.0, "function": 1.0}
        }

    async def request_llm(self, context: list) -> dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": "deepseek-chat",
            "messages": context,
            "temperature": 0.7,
        }

        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )

        response.raise_for_status()
        return response.json()
    
async def memory_node(state: AgentState, system: MultiAgentSystem):
    relevant = []
    for mem in system.long_term_memory:
        if any(word in mem for word in state["user_input"].split()):
            relevant.append(mem)

    return {
        "retrieved_memory": "\n".join(relevant[:3]),
        "blackboard": {"round": 1, "opinions": {}}
    }
    
async def run_agent(state: AgentState, system: MultiAgentSystem, name: str, role: str):

    if state["blackboard"]["round"] == 1:
        prompt = f"""
你是{name} agent。
角色职责：{role}

问题：{state['user_input']}
长期记忆：{state['retrieved_memory']}
请给出专业建议。
"""
    else:
        prompt = f"""
你是{name} agent。
问题：{state['user_input']}

当前黑板：
{state['blackboard']['opinions']}

请评估其他观点并修正。
"""

    context = [{"role": "user", "content": prompt}]
    result = await system.request_llm(context)

    content = result["choices"][0]["message"]["content"]

    state["blackboard"]["opinions"][name] = {
        "content": content,
        "confidence": 0.8
    }

    return state

async def round_node(state: AgentState, system: MultiAgentSystem):

    agents = [
        ("logic", "负责逻辑推理"),
        ("emotion", "负责情感分析"),
        ("memory", "负责个性化理解"),
        ("function", "负责执行方案"),
    ]

    tasks = [
        run_agent(state, system, name, role)
        for name, role in agents
    ]

    await asyncio.gather(*tasks)

    return state

def negotiation_gate(state: AgentState):

    if state["blackboard"]["round"] == 1:
        state["blackboard"]["round"] = 2
        return "second_round"
    else:
        return "fusion"
    
def fusion_node(state: AgentState, system: MultiAgentSystem):

    weights = system.PERSONALITY_PRESETS[state["personality"]]
    opinions = state["blackboard"]["opinions"]

    scored = []

    for agent, data in opinions.items():
        score = weights.get(agent, 1.0) * data["confidence"]
        scored.append((score, data["content"]))

    scored.sort(key=lambda x: x[0], reverse=True)

    state["final_answer"] = "\n\n".join([x[1] for x in scored[:2]])

    return state

def build_graph(system: MultiAgentSystem):

    builder = StateGraph(AgentState)

    builder.add_node("memory", lambda s: memory_node(s, system))
    builder.add_node("round", lambda s: round_node(s, system))
    builder.add_node("fusion", lambda s: fusion_node(s, system))

    builder.set_entry_point("memory")

    builder.add_edge("memory", "round")

    builder.add_conditional_edges(
        "round",
        negotiation_gate,
        {
            "second_round": "round",
            "fusion": "fusion"
        }
    )

    builder.add_edge("fusion", END)

    return builder.compile()

async def main():

    system = MultiAgentSystem(
        api_key="YOUR_KEY",
        base_url="https://api.deepseek.com"
    )

    system.long_term_memory.append("用户偏向理性决策。")
    system.long_term_memory.append("用户对创业风险敏感。")

    graph = build_graph(system)

    result = await graph.ainvoke(input={
        "user_input": "我是否应该辞职创业？",
        "personality": "calm"
    })

    print(result["final_answer"])
    
asyncio.run(main())