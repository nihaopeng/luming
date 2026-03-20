import asyncio
from pathlib import PurePath
from textual.app import App, ComposeResult
from textual.driver import Driver
from textual.widgets import Static, Input
from textual.containers import Container,Vertical
from textual.geometry import Offset
from textual.widget import Widget
from core.agent.luming import Luming
from .type import Msg_type
from .client import CliClient

class HUDApp(App):
    luming = Luming()
    CSS_PATH = "style.css"
    
    def __init__(self, driver_class: Driver | None = None, css_path: str | PurePath | list[str | PurePath] | None = None, watch_css: bool = False, ansi_color: bool = False,server_host="localhost",server_port=8888):
        super().__init__(driver_class, css_path, watch_css, ansi_color)
        self.client = CliClient(server_host,server_port,
                                self.right_bar_add,
                                self.userq_ack,
                                self.cancel_waiting,
                                
                            )
        self._left_bar_list = {}
        self._right_bar_list = {}
        self._is_waiting = False
        self._right_bar_max_item = 50
    
    async def on_input_submitted(self, event: Input.Submitted):
        self.input_bar.disabled = True
        user_input = event.value.strip()
        if not user_input:
            return
        # 追加到聊天区
        user_chat = Static(f"{user_input} <<<",classes="user_chat")
        await self.chat_container.mount(user_chat)
        self.chat_container.scroll_end(animate=False)
        # 清空输入框
        self.input_bar.value = ""
        self._is_waiting = True
        asyncio.create_task(self.waiting_loop())
        await self.client.send(Msg_type.USERQ,user_input)
    
    async def waiting_loop(self):
        loading = Static(content="waiting",classes="luming_chat")
        await self.chat_container.mount(loading)
        i = 0
        while self._is_waiting:
            loading.content = "waiting"+ "."*i
            i = (i+1)%4
            await asyncio.sleep(0.3)
        loading.remove()
        
    async def userq_ack(self,msg):
        self.cancel_waiting()
        luming_chat = Static(f">>> {msg}", classes="luming_chat")
        await self.chat_container.mount(luming_chat)
        self.chat_container.scroll_end(animate=False)
        
    def cancel_waiting(self):
        self._is_waiting = False
        self.input_bar.disabled = False
        self.input_bar.focus()
    
    def on_key(self, event):
        if event.key == "up":
            self.scroll_chat("up")
        elif event.key == "down":
            self.scroll_chat("down")
    
    def scroll_chat(self, direction):
        if direction == "up":
            self.chat_container.scroll_up(animate=True)
        elif direction == "down":
            self.chat_container.scroll_down(animate=True)
    
    # =========================
    # UI
    # =========================
    def compose(self) -> ComposeResult:
        self.top_bar = Static("💠 心情：平静   |   专注度：92%", id="top_bar")
        self.left_bar =  Vertical(id="left_bar")
        self.chat_container = Vertical(id="chat_container")
        self.chat_layout_container =  Container(self.chat_container,id="chat_layout_container")
        self.right_bar =  Vertical(id="right_bar")
        self.input_bar =  Input(placeholder=">>> 输入指令或对话", id="input_bar")
        yield self.top_bar
        yield self.left_bar
        yield self.chat_layout_container
        yield self.right_bar
        yield self.input_bar
        
    # =========================
    # 进度条
    # =========================
    def bar(self, value, width=18):
        filled = int(width * value)
        return "+" * filled + "-" * (width - filled)

    # =========================
    # 左侧
    # =========================
    async def left_bar_add(self,id,content):
        static = Static(content,id=id)
        self._left_bar_list[id]=static
        self.left_bar.mount(static)
        
    async def left_bar_del(self,id):
        self._left_bar_list.pop(id)
        self.left_bar.remove_children(f"#{id}")

    # =========================
    # 右侧
    # =========================
    async def right_bar_add(self, content):
        static = Static(content,classes="right_bar_msg")
        await self.right_bar.mount(static)
        # 如果超过最大条数，删除最早的
        while len(self.right_bar.children) > self._right_bar_max_item:
            await self.right_bar.children[0].remove()
        self.right_bar.scroll_end(animate=False)

    # =========================
    # 动画
    # =========================
    
    def expand_chat(self):
        self.chat_container.styles.animate("opacity", 1, duration=1.4)
        self.input_bar.animate("offset", Offset(0, 0), duration=0.4)
        
    async def on_mount(self):
        # ===== 连接服务 =====
        asyncio.create_task(self.client.connect())
        # ===== 初始状态 =====
        self.left = self.query_one("#left_bar")
        self.right = self.query_one("#right_bar")
        self.top = self.query_one("#top_bar")
        self.chat_container = self.query_one("#chat_container")
        self.chat_layout_container = self.query_one("#chat_layout_container")
        self.input_bar = self.query_one("#input_bar")
        await self.left_bar_add("init",f"""
SYSTEM STATUS]
CPU      [{self.bar(0.37)}] 37%
GPU      [{self.bar(0.42)}] 42%
MEMORY   [{self.bar(0.63)}] 6.3 / 16G
NET      [{self.bar(1.00)}] ONLINE
SENSORS]
CORE     [{self.bar(0.54)}] 54°C
CASE     [{self.bar(0.38)}] 38°C
FAN      [{self.bar(0.75)}] 1800RPM
POWER]
BAT      [{self.bar(0.92)}] 92%
""")
        self.left.styles.offset = Offset(-30, 0)
        self.right.styles.offset = Offset(30, 0)
        self.top.styles.offset = Offset(0, -3)
        self.input_bar.styles.offset = Offset(0, 5)

        # ===== 动画序列 =====
        self.right.animate("offset", Offset(0, 0), duration=1)
        self.left.animate(
            "offset", Offset(0, 0), duration=1,
            on_complete=lambda:
                self.top.animate("offset", Offset(0, 0), duration=0.4,
                on_complete=lambda:
                    self.expand_chat()
            )
        )
        


if __name__ == "__main__":
    HUDApp().run()