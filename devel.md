## 激活环境

+ ${ESP_IDF_PATH}\Espressif\frameworks\esp-idf-v5.5.3\export.bat

+ C:\softwares\espidf\v5.5.4\Espressif\frameworks\esp-idf-v5.5.4\export.bat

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

python scripts/gen_lang.py --language en-US --output main/assets/lang_config.h

python scripts/gen_lang.py --language zh-CN --output main/assets/lang_config.h

python scripts/spiffs_assets/build.py --wakenet_model managed_components/espressif__esp-sr/model/wakenet_model/wn9_nihaoxiaozhi_tts --text_font managed_components/78_xiaozhi-fonts/build/font_puhui_common_20_4.bin --emoji_collection managed_components/78_xiaozhi-fonts/build/emojis_64/

copy /y scripts\spiffs_assets\build\assets.bin build\generated_assets.bin

copy /y assets.bin build\generated_assets.bin

## 编译且烧录
idf.py -p COM3 flash

## 修改需求

1，将配网模式改为蓝牙配网，api参考：https://docs.espressif.com/projects/esp-idf/zh_CN/v5.5.4/esp32/api-reference/provisioning/wifi_provisioning.html

2，新增一个月经提醒功能，用户可以通过点击的方式确认今天是否来月经，提醒方式为语音播报和屏幕显示，算法使用简单的日期计算，用户可以在设置界面设置月经周期和经期长度，系统会根据这些信息计算出下次月经的时间，并在到达提醒时间时进行提醒。

月经界面通过滑动屏幕切换界面，注意如果增加新界面以及滑动事件，需要去除覆盖的遮罩，避免遮罩挡住滑动事件，导致滑动事件无法触发.

---

## 修改计划

### 修改一：配网模式改为蓝牙配网 (BluFi)

**背景**：项目已内置 BluFi 蓝牙配网支持（`main/boards/common/blufi.h` / `blufi.cpp`），只需将目标板卡从 Hotspot (AP) 模式切换为 BluFi 模式即可。

#### 修改文件 1：`main/Kconfig.projbuild`
- **作用**：Kconfig 配置，控制 WiFi 配网方式的选择
- **修改内容**：无需修改代码。在 `menuconfig` 中，将 `WiFi Configuration Method` 从 `Hotspot` 改为 `Esp Blufi`。或者修改默认值，将 Hotspot 的 `default y` 改为 `default n`，将 Esp Blufi 的 `default n` 改为 `default y`。

#### 修改文件 2：`main/boards/waveshare/esp32-s3-touch-amoled-1.75/config.json`
- **作用**：板卡构建配置，定义 sdkconfig 追加项
- **修改内容**：在两个 build 配置（1.75 和 1.75c）的 `sdkconfig_append` 中增加 BluFi 配网配置，关闭 Hotspot 配网：
  ```json
  "CONFIG_USE_ESP_BLUFI_WIFI_PROVISIONING=y",
  "CONFIG_USE_HOTSPOT_WIFI_PROVISIONING=n"
  ```

#### 修改文件 3（无需修改，仅确认）：`main/boards/common/wifi_board.cc`
- **作用**：WiFi 配网核心逻辑，`StartWifiConfigMode()` 已根据 Kconfig 宏选择配网方式
- **修改内容**：无需修改。现有代码（第 177-180 行）已支持 `CONFIG_USE_ESP_BLUFI_WIFI_PROVISIONING` 分支，会初始化 BluFi 协议。

#### 修改文件 4（无需修改，仅确认）：`main/CMakeLists.txt`
- **作用**：编译配置，第 883-885 行已根据 `CONFIG_USE_ESP_BLUFI_WIFI_PROVISIONING` 自动添加 `blufi.cpp`
- **修改内容**：无需修改。

---

### 修改二：新增月经提醒功能

#### 2.1 新建文件：`main/menstrual_reminder.h`
- **作用**：月经提醒模块头文件，定义 `MenstrualReminder` 类
- **修改内容**：新建文件，包含以下接口：
  - `static MenstrualReminder& GetInstance()` — 单例模式
  - `void Initialize()` — 初始化，从 NVS 加载设置和历史记录
  - `void MarkTodayAsPeriodStart()` — 用户点击确认今天来月经
  - `void SetCycleLength(int days)` / `int GetCycleLength()` — 设置/获取周期长度（默认 28 天）
  - `void SetPeriodLength(int days)` / `int GetPeriodLength()` — 设置/获取经期长度（默认 5 天）
  - `bool IsPeriodDay()` — 判断今天是否在经期内
  - `bool ShouldRemindToday()` — 判断今天是否需要提醒（预计经期开始日）
  - `int DaysUntilNextPeriod()` — 距离下次经期的天数
  - `void CheckAndRemind()` — 在每日时钟 tick 时检查是否需要提醒
  - 数据结构：存储经期历史记录（开始日期），使用 NVS 持久化

#### 2.2 新建文件：`main/menstrual_reminder.cc`
- **作用**：月经提醒模块实现
- **修改内容**：
  - 使用 `Settings` 类（NVS）持久化存储：周期长度、经期长度、历史经期开始日期列表
  - 日期计算算法：基于用户设置的周期长度和上次经期开始日期，推算下次经期时间
  - 提醒逻辑：在预计经期开始当天（早上）进行语音和屏幕提醒
  - 当日已提醒标记，避免重复提醒

#### 2.3 新建文件：`main/display/menstrual_display_helper.h`
- **作用**：月经界面 LVGL UI 辅助类
- **修改内容**：
  - 提供创建月经提醒界面所需的 LVGL 对象的静态方法
  - `static lv_obj_t* CreateMenstrualPage(lv_obj_t* parent, MenstrualReminder* reminder)` — 创建月经页面
  - 界面元素：经期状态显示、下次经期倒计时、确认按钮、周期/经期长度设置控件
  - **字体**：所有文本使用现有 `BUILTIN_TEXT_FONT`（`font_puhui_basic_30_4`），图标使用现有 `BUILTIN_ICON_FONT`（`font_awesome_30_4`），不新增任何字体

#### 2.4 新建文件：`main/display/menstrual_display_helper.cc`
- **作用**：月经界面 LVGL UI 实现
- **修改内容**：
  - 实现月经页面 UI：显示日期信息、经期状态、倒计时天数
  - 提供按钮用于确认 today's period（使用 `Lang::Strings::*` 获取字符串）
  - 提供周期和经期天数的加减调节控件
  - **不引入新字体大小**，全部复用已有的 `font_puhui_basic_30_4` / `font_awesome_30_4`

#### 2.5 修改文件：`main/display/lcd_display.h`
- **作用**：LCD 显示类头文件，定义显示基类
- **修改内容**：
  - 在 `LcdDisplay` 类中增加受保护的成员变量：
    - `lv_obj_t* menstrual_page_ = nullptr` — 月经提醒页面
    - `bool menstrual_page_visible_ = false` — 月经页面是否可见
  - 增加公共方法：
    - `virtual void ShowMenstrualPage()` — 显示月经页面
    - `virtual void HideMenstrualPage()` — 隐藏月经页面
    - `virtual bool IsMenstrualPageVisible()` — 月经页面是否可见

#### 2.6 修改文件：`main/display/lcd_display.cc`
- **作用**：LCD 显示类实现，包含 `SetupUI()` 和 UI 布局
- **修改内容**：
  - 在 `SetupUI()` 中：
    - **关键**：修改 `container_` 的尺寸，从固定大小改为创建多个屏幕页面，使其支持滑动
    - **关键**：去除 `container_` 上可能阻挡滑动事件的遮罩层。目前 `container_` 覆盖整个屏幕（`LV_HOR_RES x LV_VER_RES`），需要改为滑动容器（`lv_obj_create(screen)` + 添加手势事件）
    - 创建月经页面作为 `container_` 内部的一个子页面（或与 `container_` 同级的独立 layer）
  - 实现滑动切换逻辑：
    - 在主屏幕 `container_` 上注册 `LV_EVENT_GESTURE` 事件回调
    - 向左滑动 → 切换到月经页面
    - 在月经页面上向右滑动 → 切换回主屏幕
  - 实现 `ShowMenstrualPage()` / `HideMenstrualPage()` 方法
  - 所有新增 UI 文本使用 `Lang::Strings::*`（现有模式），不引入新字体
  - 更新 `UpdateStatusBar()` 以显示月经相关状态图标

#### 2.7 修改文件：`main/application.h`
- **作用**：应用程序主类头文件
- **修改内容**：无需修改。`clock_timer_handle_` 和 `MAIN_EVENT_CLOCK_TICK` 机制已存在，可用于触发每日检查。

#### 2.8 修改文件：`main/application.cc`
- **作用**：应用程序主逻辑
- **修改内容**：
  - 在 `Initialize()` 中添加 `MenstrualReminder::GetInstance().Initialize()`
  - 在 `Run()` 中处理 `MAIN_EVENT_CLOCK_TICK` 时，调用 `MenstrualReminder::GetInstance().CheckAndRemind()`
  - 当需要提醒时，调用 `Alert()` 方法进行语音播报和屏幕显示

#### 2.9 修改文件：语言 JSON 文件（`assets/locales/zh-CN/language.json` 和 `assets/locales/en-US/language.json`）
- **作用**：多语言字符串资源，所有 UI 文本通过 `Lang::Strings::*` 引用，遵循项目现有国际化模式
- **修改内容**：在两个 JSON 文件的 `strings` 对象中新增以下 key（代码中通过 `Lang::Strings::MENSTRUAL_REMINDER` 等方式引用）：
  - `MENSTRUAL_REMINDER` / `MENSTRUAL_TODAY_IS_PERIOD` / `MENSTRUAL_PERIOD_START_CONFIRMED`
  - `MENSTRUAL_NEXT_PERIOD_IN` / `MENSTRUAL_DAYS` / `MENSTRUAL_CYCLE_LENGTH`
  - `MENSTRUAL_PERIOD_LENGTH` / `MENSTRUAL_REMINDER_MSG`
- **注意**：修改 JSON 后需重新运行 `python scripts/gen_lang.py --language zh-CN --output main/assets/lang_config.h` 重新生成 `lang_config.h`，确保 `Lang::Strings` 中包含新 key

#### 2.10 修改文件：`main/CMakeLists.txt`
- **作用**：编译配置，添加新的源文件
- **修改内容**：在 `SOURCES` 列表中添加：
  - `"menstrual_reminder.cc"`
  - `"display/menstrual_display_helper.cc"`

#### 2.11 修改文件：`main/boards/waveshare/esp32-s3-touch-amoled-1.75/esp32-s3-touch-amoled-1.75.cc`
- **作用**：目标板卡的 CustomLcdDisplay 定制
- **修改内容**：
  - 在 `CustomLcdDisplay::SetupUI()` 中：
    - 确保 `container_` 支持滑动事件（通过 `lv_obj_add_flag(container_, LV_OBJ_FLAG_CLICKABLE)` 或不设置 `LV_OBJ_FLAG_CLICKABLE` 让手势穿透）
    - **关键修改**：当前 `container_` 是全屏覆盖的不透明容器，会阻挡触摸事件的传递。需要确认容器层级不影响手势识别。可通过以下方式处理：
      1. 给 `container_` 添加 `lv_obj_add_event_cb(container_, gesture_event_handler, LV_EVENT_GESTURE, nullptr)` 手势回调
      2. 在月经页面上也需要注册手势回调以支持滑回主界面
    - 添加月经页面的 UI 创建（调用 `MenstrualDisplayHelper`）

---

### 修改总结

| # | 文件 | 操作 | 用途 |
|---|------|------|------|
| 1 | `main/Kconfig.projbuild` | 修改 | 默认选 BluFi 蓝牙配网 |
| 2 | `main/boards/waveshare/esp32-s3-touch-amoled-1.75/config.json` | 修改 | 板卡启用 BluFi 配网 |
| 3 | `main/boards/common/wifi_board.cc` | 确认无需修改 | 已支持 BluFi 分支 |
| 4 | `main/CMakeLists.txt` | 修改 | 添加新源文件 |
| 5 | `main/menstrual_reminder.h` | **新建** | 月经提醒模块头文件 |
| 6 | `main/menstrual_reminder.cc` | **新建** | 月经提醒模块实现 |
| 7 | `main/display/menstrual_display_helper.h` | **新建** | 月经页面 UI 辅助类 |
| 8 | `main/display/menstrual_display_helper.cc` | **新建** | 月经页面 UI 实现 |
| 9 | `main/display/lcd_display.h` | 修改 | 增加月经页面相关接口 |
| 10 | `main/display/lcd_display.cc` | 修改 | 实现滑动切换和月经页面 |
| 11 | `main/application.cc` | 修改 | 集成月经提醒到主循环 |
| 12 | `main/assets/locales/zh-CN/language.json` + `en-US/language.json` | 修改 | 新增字符串 key |
| 13 | `main/boards/waveshare/esp32-s3-touch-amoled-1.75/esp32-s3-touch-amoled-1.75.cc` | 修改 | 板卡级滑动事件处理、移除遮罩阻挡 |