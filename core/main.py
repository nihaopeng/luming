from .server.listener import AsyncServer
import asyncio
from .agent.luming import Luming
from .config import settings

if __name__ == "__main__":
    core = Luming()
    print(f"port:{settings.PORT}")
    server = AsyncServer(settings.HOST, settings.PORT, core)
    asyncio.run(server.start())