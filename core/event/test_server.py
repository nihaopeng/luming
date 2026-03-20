import asyncio

clients = set()  # 存储所有客户端的 writer

async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    addr = writer.get_extra_info('peername')
    print(f"Client connected: {addr}")
    clients.add(writer)

    try:
        while True:
            data = await reader.readline()
            if not data:
                break
            message = data.decode().strip()
            print(f"Received from {addr}: {message}")

            # 这里可以触发程序内部事件
            # 示例：广播收到的消息给所有客户端
            await broadcast(f"{addr} says: {message}")
    except asyncio.CancelledError:
        pass
    finally:
        print(f"Client disconnected: {addr}")
        clients.remove(writer)
        writer.close()
        await writer.wait_closed()

async def broadcast(message: str):
    # 向所有客户端发送消息
    for writer in clients:
        writer.write((message + "\n").encode())
        try:
            await writer.drain()
        except ConnectionResetError:
            pass  # 忽略已断开的客户端

async def main():
    server = await asyncio.start_server(handle_client, '0.0.0.0', 9999)
    addr = server.sockets[0].getsockname()
    print(f"Server listening on {addr}")
    async with server:
        await server.serve_forever()

asyncio.run(main())