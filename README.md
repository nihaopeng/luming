# Luming - AI助手系统

Luming 是一个模块化的AI助手系统，支持技能扩展和自定义工具调用。系统采用客户端-服务器架构，提供美观的终端界面和灵活的API接口。

## ✨ 特性

- **模块化技能系统**: 支持自定义技能扩展，通过SKILL.md文件定义
- **美观的终端界面**: 使用Textual框架构建的现代化终端UI
- **WebSocket通信**: 基于WebSocket的实时双向通信
- **工具调用能力**: AI可以调用系统命令和工具执行任务
- **异步处理**: 全异步架构，支持高并发

## 🏗️ 系统架构

```
Luming 系统
├── 核心服务端 (Core Server)
│   ├── AI代理 (Luming Agent)
│   ├── 技能管理器 (Skill Manager)
│   └── WebSocket服务器
├── 客户端界面 (CLI Client)
│   ├── 终端UI (Textual App)
│   └── WebSocket客户端
└── 技能库 (Skills)
    ├── 基础命令技能
    └── 自定义技能
```

## 📦 快速安装

### 前置要求
- Python 3.8+
- pip 包管理器

### 安装步骤
```bash
# 克隆项目
git clone <repository-url>
cd luming

# 安装依赖
pip install pydantic pydantic_settings textual httpx pyyaml websockets

# 配置环境变量
cp core/.env.example core/.env
# 编辑 core/.env 文件，设置API密钥等配置
```

## 🚀 使用方法

### 启动服务
```bash
# 启动服务端
python -m core.main

# 启动客户端（新终端）
python -m interaction.Cli.app
```

### 基本交互
1. 启动服务端和客户端
2. 在客户端界面输入问题或指令
3. AI处理请求并返回响应
4. 支持工具调用和技能执行

## 📡 WebSocket集成

### 通信协议
系统使用自定义二进制协议通过WebSocket进行实时通信：

**消息格式：**
```
[1字节]: 消息类型
[4字节]: 消息长度 (大端序)
[N字节]: 消息内容
```

**消息类型：**
- `USERQ` (1): 用户问题/指令
- `TOOLCALL` (2): 工具调用通知

### Python客户端示例
```python
import websockets
import struct

async def encode_message(msg_type: int, data: bytes) -> bytes:
    length = len(data)
    header = struct.pack('!BI', msg_type, length)
    return header + data

async def client_example():
    uri = "ws://localhost:8888"
    async with websockets.connect(uri) as websocket:
        # 发送消息
        message = await encode_message(1, b"Hello World")
        await websocket.send(message)
        
        # 接收响应
        response = await websocket.recv()
        print(f"收到响应: {response}")
```

## 🛠️ 技能系统

### 技能结构
每个技能是一个目录，包含 `SKILL.md` 文件：
```
skill_name/
└── SKILL.md          # 技能定义文件
```

### SKILL.md 格式
```markdown
---
name: skill_name
description: 技能描述
license: MIT
allowed-tools:
  - bash
  - file_read
---

# 技能名称

技能详细说明和使用方法...
```

### 创建自定义技能
1. 在 `core/my_skills/` 目录下创建新目录
2. 创建 `SKILL.md` 文件并定义技能
3. 重启Luming服务即可使用

## 🏗️ 项目结构

```
luming/
├── core/                    # 核心模块
│   ├── agent/              # AI代理
│   ├── server/             # 服务器模块
│   ├── my_skills/          # 自定义技能
│   └── config.py           # 配置管理
├── interaction/            # 交互模块
│   └── Cli/                # 命令行界面
├── requirements.txt        # 依赖列表
└── README.md              # 项目说明
```

## 📄 许可证

本项目采用 MIT 许可证。详细信息请查看 [LICENSE](LICENSE) 文件。

### 第三方代码
项目中的技能系统代码 (`core/agent/skills/` 目录) 基于 [Minion](https://github.com/femto/minion) 项目的代码修改而来，原代码同样遵循 MIT 许可证。

## 🙏 致谢

- [DeepSeek](https://www.deepseek.com/) - AI API服务
- [Textual](https://textual.textualize.io/) - 终端UI框架
- [WebSockets](https://websockets.readthedocs.io/) - WebSocket库
- [Minion](https://github.com/femto/minion) - 技能系统代码基础

---

**注意**: 本项目仍在积极开发中，API和功能可能会有变动。