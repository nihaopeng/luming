import asyncio
import struct
import websockets
from ..agent.luming import Luming
from ..type import Msg_type
from ..utils.log import log

class AsyncServer:
    def __init__(self, host, port, core:Luming):
        self.host = host
        self.port = port
        self.core = core
        self.connected_clients = set()
        
    async def start(self):
        """启动WebSocket服务器"""
        server = await websockets.serve(
            self.handle_client,
            self.host,
            self.port
        )
        log(f"WebSocket服务端启动：ws://{self.host}:{self.port}")
        # 保持服务器运行
        await server.wait_closed()

    async def handle_client(self, websocket):
        """处理WebSocket客户端连接"""
        client_id = id(websocket)
        self.connected_clients.add(websocket)
        log(f"WebSocket客户端已连接：{client_id}")
        try:
            async for message in websocket:
                try:
                    # 确保消息是二进制格式
                    if isinstance(message, str):
                        message_bytes = message.encode('utf-8')
                    else:
                        message_bytes = message
                    # 解码消息
                    msg_type, data = self.decode_message(message_bytes)
                    message_text = data.decode('utf-8')
                    log(f"[{client_id}] 收到消息类型：{msg_type}，长度：{len(data)}，内容：{message_text}")
                    # 处理消息
                    async for resp_type, reply in self.core.accept_msg(msg_type, message_text):
                        log(f"[{client_id}] 准备回复：{reply}")
                        # 编码回复消息
                        reply_bytes = reply.encode('utf-8')
                        response = self.encode_message(resp_type, reply_bytes)
                        # 发送回复
                        await websocket.send(response)
                except ValueError as e:
                    log(f"[{client_id}] 消息格式错误：{e}")
                    # 发送格式错误响应
                    error_msg = f"消息格式错误：{str(e)}"
                    error_bytes = error_msg.encode('utf-8')
                    error_response = self.encode_message(0, error_bytes)  # 0表示错误类型
                    await websocket.send(error_response)
                except Exception as e:
                    log(f"[{client_id}] 处理消息时出错：{e}")
                    # 发送错误响应
                    error_msg = f"处理消息时出错：{str(e)}"
                    error_bytes = error_msg.encode('utf-8')
                    error_response = self.encode_message(0, error_bytes)
                    await websocket.send(error_response)
        except websockets.exceptions.ConnectionClosed:
            log(f"[{client_id}] WebSocket连接已关闭")
        except Exception as e:
            log(f"[{client_id}] 连接处理出错：{e}")
        finally:
            self.connected_clients.discard(websocket)
            log(f"[{client_id}] 客户端断开连接")
        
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

if __name__ == "__main__":
    # 测试用
    core = Luming()
    asyncio.run(AsyncServer("0.0.0.0", 8888, core).start())