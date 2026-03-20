
import asyncio
import struct
import websockets
from typing import Callable, Awaitable
from .type import Msg_type

class CliClient:
    def __init__(self,_host,_port,
                 _handle_msg:Callable[[str],Awaitable[None]],
                 _handle_userq:Callable[[str],Awaitable[None]],
                 _cancel_waiting:Callable[[None],Awaitable[None]],
                 ) -> None:
        self._host = _host
        self._port = _port
        self._handle_msg = _handle_msg
        self._handle_userq = _handle_userq
        self._cancel_waiting = _cancel_waiting
        self._websocket = None
        self._heartbit_num = 0
        self._reconnecting = False
        self._connected = False
        
    async def receive_loop(self):
        try:
            while self._connected:
                try:
                    message = await self._websocket.recv()
                    # 确保消息是二进制格式
                    if isinstance(message, str):
                        message_bytes = message.encode('utf-8')
                    else:
                        message_bytes = message
                    # 解码消息
                    msg_type, data = self.decode_message(message_bytes)
                    message_text = data.decode('utf-8')
                    if msg_type == Msg_type.USERQ:
                        asyncio.create_task(self._handle_userq(message_text))
                    elif msg_type == Msg_type.TOOLCALL:
                        await self._handle_msg("▶ "+message_text)
                except ValueError as e:
                    print(f"消息格式错误：{e}")
                except websockets.exceptions.ConnectionClosed:
                    await self.handle_disconnect("服务器关闭连接")
                    break
                except Exception as e:
                    await self._handle_msg(f"接收消息出错: {e}")
        except Exception as e:
            await self.handle_disconnect(f"接收循环异常: {e}")
    
    async def send(self, msg_type:int, msg:str):
        if self._websocket and self._connected:
            try:
                # 编码消息
                msg_bytes = msg.encode('utf-8')
                message = self.encode_message(msg_type, msg_bytes)
                await self._websocket.send(message)
                return True
            except websockets.exceptions.ConnectionClosed:
                await self.handle_disconnect("连接已关闭")
                return False
            except Exception as e:
                await self._handle_msg(f"发送消息失败: {e}")
                return False
        else:
            self._cancel_waiting()
            await self._handle_msg("消息发送失败,连接未建立")
            return False
    
    async def connect(self):
        try:
            # 使用WebSocket连接，启用内置心跳机制
            self._websocket = await asyncio.wait_for(
                websockets.connect(
                    f"ws://{self._host}:{self._port}",
                    ping_interval=20,    # 每20秒发送Ping
                    ping_timeout=20,     # 20秒内没收到Pong则断开
                    close_timeout=10,    # 关闭超时
                ),
                timeout=5  # 连接超时5秒
            )
            self._connected = True
            # 成功连接后启动接收循环
            asyncio.create_task(self.receive_loop())
            # 更新右侧状态
            await self._handle_msg("✅ 已连接到WebSocket服务器")
            self._reconnecting = False
            await self._handle_msg("✅ 心跳监控已启动")
        except asyncio.TimeoutError:
            # 连接超时
            await self._handle_msg("⚠️ WebSocket连接超时，请检查服务器")
            await self._handle_msg("正在重连...")
            asyncio.create_task(self.reconnect())
        except ConnectionRefusedError:
            # 服务器未启动
            await self._handle_msg("❌ WebSocket连接被拒绝，服务器未启动")
            await self._handle_msg("正在重连...")
            asyncio.create_task(self.reconnect())
        except Exception as e:
            # 其他异常
            await self._handle_msg(f"❌ WebSocket连接失败: {e}")
            await self._handle_msg("正在重连...")
            asyncio.create_task(self.reconnect())
            
    async def reconnect(self):
        """重新连接"""
        if self._reconnecting:
            return
        self._reconnecting = True
        await asyncio.sleep(5)  # 等待5秒后重试
        self._reconnecting = False
        await self.connect()

    async def handle_disconnect(self, reason=""):
        self._connected = False
        self._cancel_waiting()
        if reason:
            await self._handle_msg(f"连接已关闭: {reason}")
        else:
            await self._handle_msg("连接已关闭")
        await self._handle_msg("正在重新连接")
        # 关闭现有连接
        if self._websocket:
            try:
                await self._websocket.close()
            except:
                pass
        await self.connect()
    
    @staticmethod
    def encode_message(msg_type: int, data: bytes) -> bytes:
        """编码消息：msg_type(1字节) + length(4字节) + data"""
        length = len(data)
        header = struct.pack('!BI', msg_type, length)  # network byte order
        return header + data
    
    @staticmethod
    def decode_message(raw: bytes) -> tuple[int, bytes]:
        """解码消息：msg_type(1字节) + length(4字节) + data"""
        if len(raw) < 5:
            raise ValueError(f"消息长度不足：{len(raw)} < 5")
        msg_type, length = struct.unpack('!BI', raw[:5])
        if len(raw) != 5 + length:
            raise ValueError(f"消息长度不匹配：预期{length}，实际{len(raw)-5}")
        data = raw[5:5+length]
        return msg_type, data