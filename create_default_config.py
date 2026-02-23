#!/usr/bin/env python3
"""创建默认配置文件"""

import os
from pathlib import Path

def create_default_config():
    """创建默认配置文件"""
    
    # 创建配置目录
    config_dir = Path.home() / '.digital-companion'
    config_dir.mkdir(exist_ok=True)
    
    # 创建数据目录
    data_dir = config_dir / 'data'
    data_dir.mkdir(exist_ok=True)
    
    # 创建子目录
    (data_dir / 'memory').mkdir(exist_ok=True)
    (data_dir / 'personas').mkdir(exist_ok=True)
    (data_dir / 'events').mkdir(exist_ok=True)
    (data_dir / 'skills').mkdir(exist_ok=True)
    
    # 创建配置文件
    config_file = config_dir / 'config.yaml'
    if not config_file.exists():
        config_content = '''app_name: Digital Companion
model:
  default_provider: deepseek
  deepseek:
    api_key: sk-1f85de5d4cca4d66a0f6d659864bac81
    api_base: https://api.deepseek.com
    model: deepseek-chat
memory:
  short_term:
    capacity: 100
    compress_threshold: 15
    compress_ratio: 0.7
  long_term:
    persist_directory: ~/.digital-companion/data/memory
    collection_name: digital_companion_memories
persona:
  data_dir: ~/.digital-companion/data/personas
event:
  storage:
    storage_type: memory
    max_events: 1000
skills:
  storage:
    storage_type: memory
logging:
  level: INFO
  file_path: ~/.digital-companion/logs/digital-companion.log
  max_file_size: 10485760
  backup_count: 5
  enable_console: true
'''
        config_file.write_text(config_content)
        print(f'✓ 已创建配置文件: {config_file}')
    else:
        print(f'✓ 配置文件已存在: {config_file}')
    
    # 创建 .env 文件
    env_file = Path('.env')
    if not env_file.exists():
        env_content = '''# DeepSeek API (provided for testing)
DEEPSEEK_API_KEY=sk-1f85de5d4cca4d66a0f6d659864bac81
DEEPSEEK_API_BASE=https://api.deepseek.com

# Minimax API (optional)
# MINIMAX_API_KEY=your_minimax_api_key

# Ollama (optional, for local models)
# OLLAMA_BASE_URL=http://localhost:11434
'''
        env_file.write_text(env_content)
        print(f'✓ 已创建 .env 文件: {env_file}')
    else:
        print(f'✓ .env 文件已存在: {env_file}')
    
    # 复制示例技能
    skills_source = Path('skills')
    skills_dest = config_dir / 'skills'
    
    if skills_source.exists():
        import shutil
        for skill_dir in skills_source.iterdir():
            if skill_dir.is_dir():
                dest_dir = skills_dest / skill_dir.name
                if not dest_dir.exists():
                    shutil.copytree(skill_dir, dest_dir)
                    print(f'✓ 已复制技能: {skill_dir.name}')
    
    print('\n' + '=' * 60)
    print('配置创建完成！')
    print('现在可以运行:')
    print('  1. start_cli.bat (Windows)')
    print('  2. python -m interaction.cli.main --config "%USERPROFILE%\\.digital-companion"')
    print('=' * 60)

if __name__ == "__main__":
    create_default_config()