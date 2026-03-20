import asyncio

async def tcp_client():
    reader, writer = await asyncio.open_connection('127.0.0.1', 9999)

    async def send_loop():
        while True:
            msg = input("Send event: ")
            writer.write((msg + "\n").encode())
            await writer.drain()

    async def recv_loop():
        while True:
            data = await reader.readline()
            if not data:
                break
            print("Received from EventBus:", data.decode().strip())
            # 这里可以执行触发动作

    # 并发收发
    await asyncio.gather(send_loop(), recv_loop())

asyncio.run(tcp_client())