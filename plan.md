# 修改计划 (Modification Plan)

> 基于 `devel.md` 中的三项修改需求，结合现有代码架构分析，制定以下详细修改计划。

---

## 一、项目架构概述

### 现有架构
- **入口**: `main/main.cc` → `Application::GetInstance()`
- **核心调度**: `application.cc/h` — 基于 FreeRTOS EventGroup 的事件驱动主循环
- **状态机**: `device_state_machine.cc/h` — 管理设备状态转换（Starting → WifiConfiguring → Idle → Connecting → Listening → Speaking → Upgrading 等）
- **显示层**: `display/display.h` 基类 → `lvgl_display/lvgl_display.cc` (LVGL 实现)
- **音频**: `audio/audio_service.cc` — 麦克风、扬声器、TTS 播报
- **协议**: `protocols/mqtt_protocol.cc`, `protocols/websocket_protocol.cc`
- **设置**: `settings.cc/h` — 基于 NVS 的 KV 存储
- **OTA**: `ota.cc/h` — 已实现版本检查、固件下载、升级回调
- **板级**: `boards/` 目录下各板卡配置（目标板: `esp32s3-Touch-AMOLED-1.75c`）

### 目标硬件
- **芯片**: ESP32-S3
- **屏幕**: 触控 AMOLED 1.75寸 (LVGL 驱动)
- **Flash**: 16MB, 80MHz, DIO 模式
- **分区表**: `partitions/v2/16m.csv`
- **LVGL 配置**: `CONFIG_LV_USE_IMGFONT=y`, `LV_FONT_FMT_TXT_LARGE=y`

---

## 二、需求一：WiFi 连接右滑界面

### 需求描述
新建一个右滑界面，提供：
1. 上下滑动的键盘输入密码
2. WiFi 列表显示
3. 点击列表可自动填充 SSID
4. 点击连接按钮连接 WiFi
5. 连接成功后返回主界面

### 修改计划

#### 2.1 新建文件：`main/display/wifi_config_screen.h`
```cpp
// WiFi 触屏配置界面（LVGL 实现）
// - 右滑面板动画进入/退出
// - QWERTY 键盘布局（可上下滚动）
// - WiFi 列表（LVGL list/table 实现）
// - 连接按钮
// - 状态回调接口
```

#### 2.2 新建文件：`main/display/wifi_config_screen.cc`
核心实现：
- **右滑动画**: 使用 LVGL `lv_anim_t` 将配置面板从右侧滑入屏幕
- **QWERTY 键盘**: 使用 LVGL `lv_keyboard` 控件或自定义 button matrix，支持上下滚动显示完整键盘
- **WiFi 列表**: 
  - 复用 `esp_wifi_scan_start()` 扫描周边 WiFi（参考 `m5stack-cardputer-adv/wifi_config_ui.cc` 中的 `DoWifiScan()`）
  - 使用 LVGL `lv_list` 或 `lv_table` 展示 SSID 和信号强度
  - 点击列表项自动填充 SSID 到输入框
- **连接按钮**: 
  - 点击后调用 `wifi_manager` 连接 WiFi
  - 连接中显示 loading 动画
  - 成功/失败显示状态
- **状态回调**: 
  - `on_connected`: WiFi 连接成功 → 触发状态转换 `kDeviceStateActivating`
  - `on_cancelled`: 用户取消 → 返回主界面

#### 2.3 修改文件：`main/application.h`
- 新增事件位: `MAIN_EVENT_WIFI_CONFIG_UI` 
- 新增方法: `ShowWifiConfigScreen()`, `HideWifiConfigScreen()`

#### 2.4 修改文件：`main/application.cc`
- 在 `Initialize()` 中注册 WiFi 配置界面的触发逻辑
- 在 `Run()` 主循环中处理 `MAIN_EVENT_WIFI_CONFIG_UI` 事件
- 在 `NetworkEvent::WifiConfigModeEnter` 回调中显示 WiFi 配置界面

#### 2.5 修改文件：目标板卡配置（`main/boards/` 下对应 `esp32s3-Touch-AMOLED-1.75c` 目录）
- 在板卡初始化中创建 `WifiConfigScreen` 实例
- 绑定触屏事件（右滑手势触发）
- 绑定物理按键（如有）

#### 2.6 修改文件：`main/assets/lang_config.h`
- 新增字符串资源:
  - `WIFI_CONFIG_TITLE` = "WiFi 设置"
  - `WIFI_PASSWORD_HINT` = "请输入密码"
  - `WIFI_CONNECT_BTN` = "连接"
  - `WIFI_SCANNING` = "正在扫描..."
  - `WIFI_CONNECTING` = "连接中..."
  - `WIFI_CONNECT_SUCCESS` = "连接成功"
  - `WIFI_CONNECT_FAILED` = "连接失败"

---

## 三、需求二：月经提醒功能

### 需求描述
1. 用户可点击确认今天是否来月经
2. 时间设置在设置界面
3. 提醒方式：语音播报 + 屏幕显示
4. 算法：简单日期计算
5. 设置项：月经周期长度、经期长度
6. 系统根据设置计算下次月经时间，到达提醒时间时提醒

### 修改计划

#### 3.1 新建文件：`main/menstrual_reminder.h`
```cpp
class MenstrualReminder {
public:
    static MenstrualReminder& GetInstance();

    // 初始化（从 NVS 读取设置）
    void Initialize();

    // 每日检查（由 clock_tick 触发）
    void CheckAndRemind();

    // 用户确认今天来月经
    void ConfirmToday();

    // 设置周期/经期长度
    void SetCycleLength(int days);       // 月经周期（默认28天）
    void SetPeriodLength(int days);      // 经期长度（默认5天）
    int GetCycleLength() const;
    int GetPeriodLength() const;

    // 获取下次预计日期
    time_t GetNextPeriodDate() const;

    // 计算下次月经日期
    time_t CalculateNextPeriod(time_t last_period_start, int cycle_length);

private:
    int cycle_length_ = 28;
    int period_length_ = 5;
    time_t last_period_start_ = 0;   // 上次月经开始日期
};
```

#### 3.2 新建文件：`main/menstrual_reminder.cc`
核心实现：
- **日期计算算法**:
  - 存储上次月经开始日期 `last_period_start_`
  - 下次月经日期 = `last_period_start_ + cycle_length_ * 86400` 秒
  - 提醒窗口：预计日期前 1 天、当天、经期内每天
- **NVS 存储**: 使用 `Settings` 类存储:
  - `menstrual.cycle_length` (int)
  - `menstrual.period_length` (int)
  - `menstrual.last_period_start` (int64_t, unix timestamp)
- **提醒逻辑**:
  - 在 `CheckAndRemind()` 中判断当前日期是否在提醒窗口内
  - 若是，调用 `Application::Alert()` 语音播报
  - 同时调用 `Display::ShowNotification()` 屏幕显示
- **确认逻辑**:
  - `ConfirmToday()` 更新 `last_period_start_` 为今天
  - 清除今日提醒标记，避免重复提醒

#### 3.3 修改文件：`main/application.h`
- 新增事件位: `MAIN_EVENT_MENSTRUAL_CHECK`
- 新增成员: `MenstrualReminder menstrual_reminder_`
- 新增方法: `OnMenstrualReminder()`

#### 3.4 修改文件：`main/application.cc`
- 在 `Initialize()` 中初始化 `menstrual_reminder_.Initialize()`
- 在 `Run()` 主循环的 `MAIN_EVENT_CLOCK_TICK` 处理中，每 60 秒调用一次 `menstrual_reminder_.CheckAndRemind()`
- 添加 MCP 工具用于远程查询/设置月经提醒

#### 3.5 新建文件：`main/display/menstrual_settings_screen.h` / `.cc`
- LVGL 设置界面：
  - 月经周期设置（滑块/加减按钮，范围 20-45 天）
  - 经期长度设置（滑块/加减按钮，范围 2-10 天）
  - 显示上次月经日期
  - 显示下次预计日期
  - "今天来月经了"确认按钮

#### 3.6 新建文件：`main/display/menstrual_reminder_popup.h` / `.cc`
- LVGL 弹窗提醒界面：
  - 显示提醒文字（如"预计明天是月经期"、"今天是经期第X天"）
  - 确认按钮（"知道了" / "今天来月经了"）
  - 自动消失计时器

#### 3.7 修改文件：`main/assets/lang_config.h`
- 新增字符串资源:
  - `MENSTRUAL_TITLE` = "月经提醒"
  - `MENSTRUAL_CYCLE_LENGTH` = "月经周期"
  - `MENSTRUAL_PERIOD_LENGTH` = "经期长度"
  - `MENSTRUAL_TODAY_CONFIRM` = "今天来月经了"
  - `MENSTRUAL_NEXT_PERIOD` = "下次月经预计"
  - `MENSTRUAL_REMINDER_MSG` = "今天是经期第%d天"
  - `MENSTRUAL_UPCOMING_MSG` = "预计明天开始月经期"
  - `MENSTRUAL_TODAY_MSG` = "预计今天开始月经期"
  - `MENSTRUAL_DAYS` = "天"
  - `MENSTRUAL_LAST_PERIOD` = "上次月经"
  - `MENSTRUAL_SAVE` = "保存设置"

#### 3.8 修改文件：`main/CMakeLists.txt`
- 添加 `menstrual_reminder.cc` 到编译源列表
- 添加新的 display 文件

---

## 四、需求三：OTA 开机自动检查 + 一键升级

### 需求描述
1. **每次开机自动检查**：设备启动并联网成功后，自动向服务器请求版本信息，发现新版本则弹出升级提示
2. **用户可手动触发**：在设置界面提供"检查更新"入口
3. 升级包通过网络下载，显示进度条和下载速度
4. 升级完成后自动重启设备
5. OTA 服务器地址可自定义（设置界面中配置）

### 自动检查流程

```
设备开机 → 初始化 → 连接网络 → 激活完成
    ↓
自动调用 Ota::CheckVersion()（后台静默）
    ↓
┌─ 无新版本 → 静默结束，不打扰用户
└─ 有新版本 → 弹出升级提示弹窗:
         "发现新版本 v2.0.0（当前 v1.0.0），是否升级？"
         [立即升级]  [稍后再说]
              ↓
         显示进度条界面 → 下载固件 → 自动重启
```

### 修改计划

#### 4.1 新建文件：`main/display/ota_screen.h`
```cpp
// OTA 升级触屏界面（下载进度）
class OtaScreen {
public:
    // 显示升级确认弹窗
    void ShowConfirmDialog(const std::string& current_ver, const std::string& new_ver);

    // 显示下载进度界面
    void ShowProgress();

    // 更新下载进度
    void UpdateProgress(int progress, size_t speed);

    // 显示结果
    void ShowResult(bool success, const std::string& message);

    // 隐藏
    void Hide();

    // 回调
    using ConfirmCallback = std::function<void()>;  // 用户确认升级
    using CancelCallback = std::function<void()>;   // 用户取消
    void SetCallbacks(ConfirmCallback on_confirm, CancelCallback on_cancel);

private:
    lv_obj_t* screen_;
    lv_obj_t* progress_bar_;
    lv_obj_t* progress_label_;
    lv_obj_t* speed_label_;
    lv_obj_t* status_label_;
    lv_obj_t* version_label_;
};
```

#### 4.2 新建文件：`main/display/ota_screen.cc`
核心实现：
- **升级确认弹窗** (`ShowConfirmDialog`):
  - 居中弹窗显示"发现新版本"
  - 显示当前版本 vs 新版本号
  - [立即升级] 按钮 → 触发 `on_confirm` 回调
  - [稍后再说] 按钮 → 关闭弹窗
- **下载进度界面** (`ShowProgress`):
  - `lv_bar` 控件显示下载进度 (0-100%)
  - `lv_label` 显示百分比和下载速度 (KB/s)
  - 升级过程中禁用返回操作
- **升级流程**:
  1. 服务端返回新版本 → `OtaScreen::ShowConfirmDialog()`
  2. 用户确认 → `Ota::StartUpgrade(callback)` 或 `Ota::Upgrade(url, callback)`
  3. 实时更新进度条（通过 callback 获取 progress & speed）
  4. 下载完成 → `OtaScreen::ShowResult(true, "升级成功")` → 3 秒倒计时 → `esp_restart()`
  5. 下载失败 → `OtaScreen::ShowResult(false, err_msg)` → 用户点击关闭返回

#### 4.3 修改文件：`main/ota.h`
- 新增方法：`bool HasNewVersion() const` — 快速判断（已有 `has_new_version_` 成员）
- 新增方法：`int GetNewVersionTimeout() const` — 设置启动检查超时
- `StartUpgrade()` 已存在，callback 签名保持不变
- 添加标志 `auto_check_enabled_` 控制是否开机自动检查（从 NVS 读取）

#### 4.4 修改文件：`main/ota.cc`
- **开机自动检查版本**:
  - 在 `Initialize()` 或网络连接后自动调用 `CheckVersion()`
  - 已经有 `has_new_version_` 标志，只需在 application 中触发检查
- **进度回调线程安全**:
  - callback 内部调用 `Application::Schedule()` 投递到主任务
  - 主任务中持有 `DisplayLockGuard` 更新 LVGL UI
- **配置持久化**:
  - `auto_check_enabled_` 从 NVS `"wifi"` namespace 的 `"ota_auto_check"` key 读取
  - 默认值为 `true`（开机自动检查）
  - 用户在设置界面可关闭自动检查

#### 4.5 修改文件：`main/application.h`
- 新增事件位: `MAIN_EVENT_OTA_CHECK`（触发版本检查）
- 新增事件位: `MAIN_EVENT_OTA_PROGRESS`（进度更新）
- 新增成员: `std::unique_ptr<OtaScreen> ota_screen_`
- 新增方法:
  - `CheckOtaVersion()` — 执行版本检查
  - `ShowOtaUpdateDialog()` — 弹出升级确认弹窗
  - `StartOtaUpgrade()` — 开始下载升级
- 新增标志: `ota_auto_check_done_` — 标记开机自动检查已完成

#### 4.6 修改文件：`main/application.cc`
- **开机自动检查触发时机**:
  - 在 `HandleActivationDoneEvent()` 中，激活成功后：
    1. 状态转为 `kDeviceStateIdle`
    2. 短暂延迟（如 2 秒）后发送 `MAIN_EVENT_OTA_CHECK` 事件
    3. 检查 `Settings("wifi").GetBool("ota_auto_check", true)` 是否启用
    4. 若启用 → 后台调用 `ota_.CheckVersion()`
    5. 若 `ota_.HasNewVersion()` → 发送 `MAIN_EVENT_OTA_UI` 弹出确认弹窗
    6. 若没有新版本 → 静默结束
- **进度事件处理**:
  - `MAIN_EVENT_OTA_PROGRESS` → `ota_screen_->UpdateProgress()`
- **手动触发入口**:
  - 提供 MCP 工具 `check_ota_version` 供远程/语音触发
  - 设置界面中的"检查更新"按钮

#### 4.7 修改文件：`main/assets/lang_config.h`
- 新增字符串资源:
  - `OTA_TITLE` = "系统升级"
  - `OTA_CHECKING` = "正在检查更新..."
  - `OTA_NEW_VERSION` = "发现新版本"
  - `OTA_CURRENT_VERSION` = "当前版本"
  - `OTA_START_UPGRADE` = "立即升级"
  - `OTA_LATER` = "稍后再说"
  - `OTA_DOWNLOADING` = "正在下载..."
  - `OTA_PROGRESS` = "下载进度"
  - `OTA_SPEED` = "下载速度"
  - `OTA_SUCCESS` = "升级成功"
  - `OTA_RESTART` = "即将重启..."
  - `OTA_RESTART_COUNTDOWN` = "%d 秒后重启"
  - `OTA_FAILED` = "升级失败"
  - `OTA_URL_HINT` = "OTA 服务器地址"
  - `OTA_URL_SAVE` = "保存地址"
  - `OTA_CONFIRM_UPGRADE` = "确认升级到 %s？"
  - `OTA_NO_UPDATE` = "已是最新版本"
  - `OTA_AUTO_CHECK` = "开机自动检查更新"
  - `OTA_CHECK_NOW` = "检查更新"

#### 4.8 修改文件：`main/mcp_server.cc`
- 新增 MCP 工具:
  - `check_ota_version`: 手动触发版本检查
  - `start_ota_upgrade`: 参数 `url` (可选，不传则使用服务器返回的 URL)
  - `get_ota_url`: 获取当前 OTA 服务器地址
  - `set_ota_url`: 设置 OTA 服务器地址
  - `get_ota_auto_check`: 查询是否启用开机自动检查
  - `set_ota_auto_check`: 启用/禁用开机自动检查

---

## 五、文件变更汇总

| 类型 | 文件路径 | 操作 |
|------|----------|------|
| **新建** | `main/display/wifi_config_screen.h` | WiFi 配置界面头文件 |
| **新建** | `main/display/wifi_config_screen.cc` | WiFi 配置界面实现 |
| **新建** | `main/menstrual_reminder.h` | 月经提醒模块头文件 |
| **新建** | `main/menstrual_reminder.cc` | 月经提醒模块实现 |
| **新建** | `main/display/menstrual_settings_screen.h` | 月经设置界面头文件 |
| **新建** | `main/display/menstrual_settings_screen.cc` | 月经设置界面实现 |
| **新建** | `main/display/menstrual_reminder_popup.h` | 月经提醒弹窗头文件 |
| **新建** | `main/display/menstrual_reminder_popup.cc` | 月经提醒弹窗实现 |
| **新建** | `main/display/ota_screen.h` | OTA 升级界面头文件（确认弹窗 + 进度条） |
| **新建** | `main/display/ota_screen.cc` | OTA 升级界面实现 |
| **新建** | `main/display/ota_settings_screen.h` | OTA 设置界面头文件（URL 输入 + 自动检查开关） |
| **新建** | `main/display/ota_settings_screen.cc` | OTA 设置界面实现 |
| **修改** | `main/application.h` | 新增事件位、成员变量、方法声明 |
| **修改** | `main/application.cc` | 事件处理、状态机扩展、界面调度 |
| **修改** | `main/device_state.h` | 可能新增状态（如 kDeviceStateWifiConfigUI） |
| **修改** | `main/device_state_machine.cc` | 状态转换规则更新 |
| **修改** | `main/ota.h` | 新增 auto_check 开关、线程安全 callback |
| **修改** | `main/ota.cc` | 进度回调 Schedule 机制、auto_check 持久化 |
| **修改** | `main/mcp_server.cc` | 新增 MCP 工具 |
| **修改** | `main/assets/lang_config.h` | 新增字符串资源 |
| **修改** | `main/CMakeLists.txt` | 添加新源文件 |
| **修改** | 目标板卡 `.cc` 文件 | 集成 WiFi 配置界面和触屏事件 |

---

## 六、执行顺序建议

```
Phase 1: 基础依赖
├── 1.1 更新 lang_config.h（所有新字符串资源）
├── 1.2 更新 CMakeLists.txt（添加所有新源文件）
└── 1.3 更新 device_state.h / device_state_machine.cc（如需新状态）

Phase 2: 需求三 - OTA 开机自动检查 + 一键升级
├── 2.1 创建 ota_screen.h / ota_screen.cc（确认弹窗 + 下载进度界面）
├── 2.2 修改 ota.h / ota.cc（线程安全回调、auto_check 开关）
├── 2.3 修改 application.h / application.cc（开机自动检查逻辑、进度事件处理）
├── 2.4 修改 mcp_server.cc（新增 OTA MCP 工具：检查/升级/URL配置/自动检查开关）
└── 2.5 添加设置界面入口（手动"检查更新"按钮 + "开机自动检查"开关）

Phase 3: 需求一 - WiFi 配置界面
├── 3.1 创建 wifi_config_screen.h / wifi_config_screen.cc
├── 3.2 修改 application.h / application.cc（集成 WiFi 配置界面）
└── 3.3 修改目标板卡配置（触屏事件绑定）

Phase 4: 需求二 - 月经提醒功能
├── 4.1 创建 menstrual_reminder.h / menstrual_reminder.cc
├── 4.2 创建 menstrual_settings_screen.h / menstrual_settings_screen.cc
├── 4.3 创建 menstrual_reminder_popup.h / menstrual_reminder_popup.cc
├── 4.4 修改 application.h / application.cc（集成月经提醒）
└── 4.5 修改 mcp_server.cc（新增月经提醒 MCP 工具）

Phase 5: 集成测试
├── 5.1 编译验证
├── 5.2 烧录测试
└── 5.3 各功能验收
```

---

## 七、关键技术注意事项

1. **LVGL 线程安全**: 所有 LVGL UI 操作必须在持有 `DisplayLockGuard` 锁的情况下进行，callback 中需要使用 `Application::Schedule()` 投递到主任务。

2. **内存管理**: ESP32-S3 内存有限，WiFi 扫描结果的存储需限制数量（建议最多 20 个），大数组使用 `heap_caps_malloc` 分配 PSRAM。

3. **触屏事件**: 使用 LVGL 的 `lv_indev` 输入设备接口处理触屏事件，右滑手势通过检测 `LV_EVENT_GESTURE` 或手动追踪触摸坐标实现。

4. **NVS 存储**: 新增的配置项使用独立的 NVS namespace（如 `"menstrual"`），避免与现有 `"wifi"`、`"mqtt"`、`"websocket"` 命名空间冲突。OTA 自动检查开关沿用 `"wifi"` namespace（`ota_auto_check` key），与现有 `ota_url` 保持一致。

5. **OTA URL**: 自定义 URL 存储在 NVS `"wifi"` namespace 的 `"ota_url"` key 中，与 `Ota::GetCheckVersionUrl()` 已实现的读取逻辑一致。

6. **语音播报**: 月经提醒语音可使用 `Application::Alert()` 或 `Application::PlaySound()` 播放预置 OGG 音频文件，如需自定义语音需在 `scripts/spiffs_assets/` 中添加音频资源。

7. **OTA 开机自动检查时机**: 
   - 触发点：`HandleActivationDoneEvent()` 激活完成后（此时网络已就绪、时间已同步）
   - 延迟 2-3 秒后再发起检查，避免与激活完成后的首次 MQTT/WS 连接抢资源
   - 检查过程中设备保持 `kDeviceStateIdle` 状态，仅在用户确认升级后才切换到 `kDeviceStateUpgrading`
   - 检查失败（网络超时等）不弹出任何提示，静默跳过
   - 每次开机只自动检查一次，通过 `ota_auto_check_done_` 标志防重复
