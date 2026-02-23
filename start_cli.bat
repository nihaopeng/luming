@echo off
REM Digital Companion CLI 启动脚本
echo 启动 Digital Companion CLI...
echo.

REM 设置配置路径
set CONFIG_PATH=%USERPROFILE%\.digital-companion

REM 检查配置文件是否存在
if not exist "%CONFIG_PATH%\config.yaml" (
    echo 错误: 配置文件不存在
    echo 请先运行: python create_default_config.py
    pause
    exit /b 1
)

REM 运行 CLI
python -m interaction.cli.main --config "%CONFIG_PATH%"

pause