## 激活环境

+ ${ESP_IDF_PATH}\Espressif\frameworks\esp-idf-v5.5.3\export.bat

+ C:\softwares\espidf\v5.5.4\Espressif\frameworks\esp-idf-v5.5.4

## 设置目标硬件

idf.py set-target esp32s3

## menuconfig

idf.py menuconfig

1, 16MB 80MHZ - Disable Octal - DIO
2, partition table partitions\v2\16m.csv
3, Xiaozhi board --> esp32s3-Touch-AMOLED-1.75c
4, Compiler options --> [enable RTTI] and [enable c++ exception]
5, CONFIG_LV_USE_IMGFONT=y
6, LV_FONT_FMT_TXT_LARGE=y

## 配置assets

python scripts/gen_lang.py --language zh-CN --output main/assets/lang_config.h

python scripts/spiffs_assets/build.py --wakenet_model managed_components/espressif__esp-sr/model/wakenet_model/wn9_nihaoxiaozhi_tts --text_font managed_components/78_xiaozhi-fonts/build/font_puhui_common_20_4.bin --emoji_collection managed_components/78_xiaozhi-fonts/build/emojis_64/

copy /y scripts\spiffs_assets\build\assets.bin build\generated_assets.bin

## 编译且烧录
idf.py -p COM4 flash

## 修改需求

1，连接wifi那块新建一个右滑界面，提供一个上下滑动的键盘输入密码，提供wifi列表，点击列表可以自动填充密码，点击连接按钮可以连接wifi，连接成功后返回主界面。

2，新增一个月经提醒功能，用户可以通过点击的方式确认今天是否来月经，时间设置在设置界面，提醒方式为语音播报和屏幕显示，算法使用简单的日期计算，用户可以在设置界面设置月经周期和经期长度，系统会根据这些信息计算出下次月经的时间，并在到达提醒时间时进行提醒。

3，OTA升级功能，用户可以通过点击的方式进行OTA升级，升级包可以通过网络下载，升级过程中需要显示进度条和提示信息，升级完成后需要重启设备。OTA的链接地址让我可以自定义。