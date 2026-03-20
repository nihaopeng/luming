from langgraph.graph import StateGraph, END
from .emotionAgent import EmotionAgent
from .logicAgent import LogicAgent
from .memoryAgent import MemoryAgent
from .realityAgent import RealityAgent
from .skillAgent import SkillAgent
from .hostAgent import HostAgent
from .baseAgent import AgentState

class Luming:
    def __init__(self) -> None:
        self.builder = StateGraph(AgentState)
        self.logicAgent = LogicAgent(AgentState)
        self.memoryAgent = MemoryAgent(AgentState)
        self.emotionAgent = EmotionAgent(AgentState)
        self.realityAgent = RealityAgent(AgentState)
        self.hostAgent = HostAgent(AgentState)
        self.graph = self.build_graph()
    
    async def ainvoke(self,input):
        return await self.graph.ainvoke(input={"user_input":input})
        
    def build_graph(self):
        self.builder.add_node("entry",lambda s: s)
        self.builder.add_node("reality",self.realityAgent)
        self.builder.add_node("memory", self.memoryAgent)
        self.builder.add_node("logic", self.logicAgent)
        self.builder.add_node("emotion", self.emotionAgent)
        self.builder.add_node("host",self.hostAgent)
        self.builder.set_entry_point("entry")
        
        self.builder.add_conditional_edges(
            "host",
            self.negotiation_gate,
            {
                "second_round": "entry",
                "end": END
            }
        )
        self.builder.add_edge("entry", "reality")
        self.builder.add_edge("entry", "memory")
        self.builder.add_edge("entry", "logic")
        self.builder.add_edge("entry", "emotion")
        
        self.builder.add_edge("reality", "host")
        self.builder.add_edge("memory", "host")
        self.builder.add_edge("logic", "host")
        self.builder.add_edge("emotion", "host")
        
        return self.builder.compile()
    
    def negotiation_gate(state: AgentState):
        if state["blackboard"]["round"] == 1:
            state["blackboard"]["round"] = 2
            return "second_round"
        else:
            return "end"