#!/usr/bin/env python3
"""测试 CLI 交互功能"""

import sys
import os
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from interaction.cli.main import DigitalCompanionCLI

def test_cli_commands():
    """测试 CLI 命令"""
    
    # 配置路径
    config_path = Path.home() / '.digital-companion'
    
    print("=" * 60)
    print("测试 Digital Companion CLI 命令")
    print("=" * 60)
    
    try:
        # 创建 CLI 实例
        cli = DigitalCompanionCLI(config_path=str(config_path))
        print("✓ CLI 初始化成功")
        
        # 测试 help 命令
        print("\n1. 测试 help 命令:")
        cli.do_help("")
        
        # 测试 skills list 命令
        print("\n2. 测试 skills list 命令:")
        cli.do_skills("list")
        
        # 测试 memory stats 命令
        print("\n3. 测试 memory stats 命令:")
        cli.do_memory("stats")
        
        # 测试 persona list 命令
        print("\n4. 测试 persona list 命令:")
        cli.do_persona("list")
        
        # 测试 config show 命令
        print("\n5. 测试 config show 命令:")
        cli.do_config("show")
        
        print("\n" + "=" * 60)
        print("所有命令测试完成！")
        print("=" * 60)
        
    except Exception as e:
        print(f"✗ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_cli_commands()