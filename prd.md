## 数字伴侣与助手设计

### core

1，memory subsystem

1.1 description

记忆系统,，分为两层，一层是近期的短期记忆，直接使用文本存储，更详细，包含了聊天记录和操作记录等；另一层是长期记忆，通过chroma进行存储，通过压缩短期记忆进行持久化存储，格式如下：

| ID | 001 |
| --- | --- |
| type | personality |
| summary | 用户害怕公开演讲 |
| tags | [演讲, 焦虑, 工作] |
| importance | 0.9 |

1.2 向其他组件提供的服务接口

1. short_mem_get
2. long_mem_get
3. short_mem_update
4. long_mem_item_add
5. long_mem_item_del

2，persona subsystem

2.1 description

情感系统，采用多维度进行量化

| Talkativeness: | 0.3 |
| --- | --- |
| Warmth: | 0.4 |
| Humor: | 0.2 |
| Strictness |  0.3 |
| Proactivity: | 0.4 |
| Formality: | 0.5 |
| Emotionality: | 0.3 |

2.2 向其他组件提供的接口

1. persona_state_get
2. persona_state_update

3，event subsystem

3.1 description

事件子系统，一个事件包括创建<事件，触发事件，事件内容，调用skills>，以事件总线的方式存在，当一个事件触发时，将会触发agent进行prompt的构建然后做出响应。

3.2 向其他组件提供的接口

1. event_get
2. event_set

4，skills subsystem

4.1 description

skills子系统，在这里可以获取skills的metadata，完成skills的调用与结果返回，更详细的资料请访问 [Equipping agents for the real world with Agent Skills \ Anthropic | Claude](https://claude.com/blog/equipping-agents-for-the-real-world-with-agent-skills)

3.2 向其他组件提供的接口

1. skills_register
2. skills_metadata_get
3. skills_use
4. skills_del

### interaction

1，command line

1.1 description

可以通过命令行的方式进行交互，就是一个模拟的聊天界面，如果用户没有打开聊天命令行，助手可以直接维护聊天记录而不更新命令行，当用户打开命令行时渲染所有的聊天。

2，system info

2.1 description

同时助手在linux等系统上可以通过wall命令通知指定用户，如果是在windows上可以弹出一个后台通知。

3，UI

暂时不实现

### application

应用层负责所有系统的调配，流程如下：

*1 当一个事件（用户主动聊天，定时任务，随机任务）被触发时

*2 此时应用层将调度各个系统进行prompt的装配与skills的调用

1，skill use

应用层负责系统调用

2，prompt manage

应用层负责将各系统的信息装配成一个完整的prompt输入给大模型

prompt的变化如下

2.1 事件触发时

| system prompt |
| --- |
| memory（long and short） |
| persona state |
| context（聊天的上下文，可以适当压缩） |
| event/user input（实际上用户输入就是一种事件） |

2.2 大模型输出skills调用

| system prompt |
| --- |
| memory（long and short） |
| persona state |
| context（聊天的上下文，可以适当压缩） |
| event/user input（实际上用户输入就是一种事件） |
| skills use（大模型认为应该调用skills，然后在这里放调用的skills的信息） |
| skills的响应结果 |
| 重复上面的skills的过程 |

2.3 大模型根据以上信息输出最终结果

| system prompt |
| --- |
| memory（long and short） |
| persona state |
| context（聊天的上下文，可以适当压缩） |
| event/user input（实际上用户输入就是一种事件） |
| skills use（大模型认为应该调用skills，然后在这里放调用的skills的信息） |
| skills的响应结果 |
| 重复上面的skills的过程 |
| assistant output |

3，interaction

将结果响应到交互系统。