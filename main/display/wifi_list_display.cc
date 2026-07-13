#include "wifi_list_display.h"
#include "board.h"
#include "display.h"
#include "lcd_display.h"
#include "wifi_board.h"
#include "application.h"
#include "assets/lang_config.h"
#include "blufi.h"

#include <esp_log.h>
#include <ssid_manager.h>
#include <cstdio>
#include <cstring>
#include <algorithm>

#define TAG "WifiListDisp"

LV_FONT_DECLARE(BUILTIN_TEXT_FONT);

const char* WifiListDisplay::PASSWORD_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*.-_";

// ---- Helpers ----

static int rssi_to_bars(int rssi) {
    if (rssi >= -55) return 4;
    if (rssi >= -65) return 3;
    if (rssi >= -75) return 2;
    if (rssi >= -85) return 1;
    return 0;
}

static bool wifi_is_open(wifi_auth_mode_t auth) {
    return auth == WIFI_AUTH_OPEN;
}


// ---- WiFi List Page ----

lv_obj_t* WifiListDisplay::CreateWifiListPage(lv_obj_t* parent) {
    auto* text_font = &BUILTIN_TEXT_FONT;

    lv_obj_t* page = lv_obj_create(parent);
    lv_obj_set_size(page, lv_pct(100), lv_pct(100));
    lv_obj_set_style_radius(page, 0, 0);
    lv_obj_set_style_pad_all(page, 0, 0);
    lv_obj_set_style_border_width(page, 0, 0);
    lv_obj_set_style_bg_opa(page, LV_OPA_COVER, 0);
    lv_obj_set_scrollbar_mode(page, LV_SCROLLBAR_MODE_OFF);
    lv_obj_add_flag(page, LV_OBJ_FLAG_HIDDEN);

    auto* data = new WifiListData();
    lv_obj_set_user_data(page, data);

    // Title — stay inside round area
    lv_obj_t* title = lv_label_create(page);
    lv_obj_set_style_text_font(title, text_font, 0);
    lv_label_set_text(title, "WiFi Networks");
    lv_obj_align(title, LV_ALIGN_TOP_MID, 0, 24);

    // Status
    data->status_label = lv_label_create(page);
    lv_obj_set_style_text_font(data->status_label, text_font, 0);
    lv_obj_set_width(data->status_label, lv_pct(80));
    lv_obj_set_style_text_align(data->status_label, LV_TEXT_ALIGN_CENTER, 0);
    lv_label_set_text(data->status_label, "Press [Scan] to search");
    lv_obj_align(data->status_label, LV_ALIGN_TOP_MID, 0, 56);

    // Scrollable list — narrower for round display
    data->list_container = lv_obj_create(page);
    lv_obj_set_size(data->list_container, lv_pct(80), lv_pct(45));
    lv_obj_set_style_radius(data->list_container, 4, 0);
    lv_obj_set_style_border_width(data->list_container, 1, 0);
    lv_obj_set_style_pad_all(data->list_container, 4, 0);
    lv_obj_set_scrollbar_mode(data->list_container, LV_SCROLLBAR_MODE_OFF);
    lv_obj_align(data->list_container, LV_ALIGN_TOP_MID, 0, 90);

    // Create 6 SSID buttons
    for (int i = 0; i < 6; i++) {
        lv_obj_t* btn = lv_btn_create(data->list_container);
        lv_obj_set_size(btn, lv_pct(100), 34);
        lv_obj_set_style_radius(btn, 4, 0);
        lv_obj_set_style_pad_all(btn, 2, 0);
        lv_obj_add_event_cb(btn, OnSsidClicked, LV_EVENT_CLICKED, page);
        lv_obj_add_flag(btn, LV_OBJ_FLAG_HIDDEN);
        lv_obj_set_pos(btn, 0, i * 36);

        lv_obj_t* label = lv_label_create(btn);
        lv_obj_set_style_text_font(label, text_font, 0);
        lv_obj_set_width(label, lv_pct(100));
        lv_label_set_long_mode(label, LV_LABEL_LONG_SCROLL_CIRCULAR);
        lv_obj_align(label, LV_ALIGN_LEFT_MID, 4, 0);

        data->ssid_buttons[i] = btn;
    }

    // Scan button (left)
    data->scan_btn = lv_btn_create(page);
    lv_obj_set_size(data->scan_btn, 100, 44);
    lv_obj_set_style_radius(data->scan_btn, 10, 0);
    lv_obj_align(data->scan_btn, LV_ALIGN_BOTTOM_MID, -70, -24);
    lv_obj_add_event_cb(data->scan_btn, OnScanButtonClicked, LV_EVENT_CLICKED, page);

    lv_obj_t* scan_label = lv_label_create(data->scan_btn);
    lv_obj_set_style_text_font(scan_label, text_font, 0);
    lv_label_set_text(scan_label, "Scan");
    lv_obj_center(scan_label);

    // Clear button (right) — for testing, clears saved credentials
    lv_obj_t* clear_btn = lv_btn_create(page);
    lv_obj_set_size(clear_btn, 100, 44);
    lv_obj_set_style_radius(clear_btn, 10, 0);
    lv_obj_align(clear_btn, LV_ALIGN_BOTTOM_MID, 70, -24);
    lv_obj_add_event_cb(clear_btn, OnClearButtonClicked, LV_EVENT_CLICKED, page);

    lv_obj_t* clear_label = lv_label_create(clear_btn);
    lv_obj_set_style_text_font(clear_label, text_font, 0);
    lv_label_set_text(clear_label, "Clear");
    lv_obj_center(clear_label);

    return page;
}

void WifiListDisplay::OnClearButtonClicked(lv_event_t* e) {
    SsidManager::GetInstance().Clear();
    ESP_LOGI(TAG, "WiFi credentials cleared");
    auto* page = static_cast<lv_obj_t*>(lv_event_get_user_data(e));
    auto* data = static_cast<WifiListData*>(lv_obj_get_user_data(page));
    if (data) {
        lv_label_set_text(data->status_label, "Cleared. Reboot to re-provision.");
    }
}

void WifiListDisplay::OnScanButtonClicked(lv_event_t* e) {
    lv_obj_t* page = static_cast<lv_obj_t*>(lv_event_get_user_data(e));
    auto* data = static_cast<WifiListData*>(lv_obj_get_user_data(page));
    if (!data) return;

    // Try BluFi cache first
    data->ap_records.clear();
#ifdef CONFIG_USE_ESP_BLUFI_WIFI_PROVISIONING
    data->ap_records = Blufi::GetInstance().GetApRecords();
#endif

    if (!data->ap_records.empty()) {
        RefreshWifiList(page);
        return;
    }

    // No cache — defer active scan to main task (don't block LVGL)
    lv_label_set_text(data->status_label, "Scanning...");
    lv_obj_t* page_ref = page;
    Application::GetInstance().Schedule([page_ref]() {
        auto* d = static_cast<WifiListData*>(lv_obj_get_user_data(page_ref));
        if (!d) return;
        auto* board = static_cast<WifiBoard*>(&Board::GetInstance());
        board->ScanWifiNetworks(d->ap_records);
        // Now update UI under display lock
        auto* display = Board::GetInstance().GetDisplay();
        DisplayLockGuard lock(display);
        RefreshWifiList(page_ref);
    });
}

void WifiListDisplay::RefreshWifiList(lv_obj_t* page) {
    auto* data = static_cast<WifiListData*>(lv_obj_get_user_data(page));
    if (!data) return;

    int count = static_cast<int>(data->ap_records.size());

    // Hide all buttons first
    for (int i = 0; i < 6; i++) {
        lv_obj_add_flag(data->ssid_buttons[i], LV_OBJ_FLAG_HIDDEN);
    }

    if (count == 0) {
        lv_label_set_text(data->status_label, "No networks found. Press [Scan] to retry");
        return;
    }

    char buf[64];
    snprintf(buf, sizeof(buf), "Found %d APs", count);
    lv_label_set_text(data->status_label, buf);

    int show = std::min(count, 6);
    for (int i = 0; i < show; i++) {
        auto& ap = data->ap_records[i];
        lv_obj_t* btn = data->ssid_buttons[i];
        lv_obj_remove_flag(btn, LV_OBJ_FLAG_HIDDEN);

        lv_obj_t* label = lv_obj_get_child(btn, 0);
        if (label) {
            int bars = rssi_to_bars(ap.rssi);
            const char* bar_str = "";
            switch (bars) { case 4: bar_str = "****"; break; case 3: bar_str = "***"; break;
                           case 2: bar_str = "**"; break; case 1: bar_str = "*"; break; default: break; }
            const char* lock_str = wifi_is_open(ap.authmode) ? "" : " LOCK";
            snprintf(buf, sizeof(buf), "%s %s%s", bar_str, (const char*)ap.ssid, lock_str);
            lv_label_set_text(label, buf);
        }
    }
}

void WifiListDisplay::OnSsidClicked(lv_event_t* e) {
    lv_obj_t* btn = static_cast<lv_obj_t*>(lv_event_get_target(e));
    lv_obj_t* page = static_cast<lv_obj_t*>(lv_event_get_user_data(e));
    auto* data = static_cast<WifiListData*>(lv_obj_get_user_data(page));
    if (!data) return;

    int idx = -1;
    for (int i = 0; i < 6; i++) {
        if (data->ssid_buttons[i] == btn) { idx = i; break; }
    }
    if (idx < 0 || idx >= (int)data->ap_records.size()) return;

    std::string ssid(reinterpret_cast<const char*>(data->ap_records[idx].ssid));

    // Open network: defer connect to main task (don't block LVGL callback)
    if (wifi_is_open(data->ap_records[idx].authmode)) {
        Application::GetInstance().Schedule([ssid]() {
            auto* board = static_cast<WifiBoard*>(&Board::GetInstance());
            if (board->ConnectToWifi(ssid, "")) {
                auto* display = static_cast<LcdDisplay*>(Board::GetInstance().GetDisplay());
                display->HideWifiListPage();
                Application::GetInstance().Alert("WiFi", "Connecting...", "", Lang::Sounds::OGG_SUCCESS);
            }
        });
        return;
    }

    // Password-protected: show password page
    lv_obj_t* parent = lv_obj_get_parent(page);
    lv_obj_t* pw_page = CreatePasswordPage(parent, ssid);
    auto* pw_data = static_cast<PasswordPageData*>(lv_obj_get_user_data(pw_page));
    if (pw_data) pw_data->list_page_ref = page;

    lv_obj_add_flag(page, LV_OBJ_FLAG_HIDDEN);
    lv_obj_remove_flag(pw_page, LV_OBJ_FLAG_HIDDEN);
}

// ---- Password Input Page ----

lv_obj_t* WifiListDisplay::CreatePasswordPage(lv_obj_t* parent, const std::string& ssid) {
    auto* text_font = &BUILTIN_TEXT_FONT;

    lv_obj_t* page = lv_obj_create(parent);
    lv_obj_set_size(page, lv_pct(100), lv_pct(100));
    lv_obj_set_style_radius(page, 0, 0);
    lv_obj_set_style_pad_all(page, 0, 0);
    lv_obj_set_style_border_width(page, 0, 0);
    lv_obj_set_style_bg_opa(page, LV_OPA_COVER, 0);
    lv_obj_set_scrollbar_mode(page, LV_SCROLLBAR_MODE_OFF);
    lv_obj_add_flag(page, LV_OBJ_FLAG_HIDDEN);

    auto* data = new PasswordPageData();
    data->ssid = ssid;
    memset(data->password, 0, sizeof(data->password));
    data->cursor_pos = 0;
    data->list_page_ref = nullptr;
    lv_obj_set_user_data(page, data);

    // SSID at top
    data->ssid_label = lv_label_create(page);
    lv_obj_set_style_text_font(data->ssid_label, text_font, 0);
    lv_obj_set_width(data->ssid_label, lv_pct(85));
    lv_obj_set_style_text_align(data->ssid_label, LV_TEXT_ALIGN_CENTER, 0);
    lv_label_set_text(data->ssid_label, ssid.c_str());
    lv_obj_align(data->ssid_label, LV_ALIGN_TOP_MID, 0, 20);

    // Password display
    data->password_label = lv_label_create(page);
    lv_obj_set_style_text_font(data->password_label, text_font, 0);
    lv_obj_set_width(data->password_label, lv_pct(85));
    lv_obj_set_style_text_align(data->password_label, LV_TEXT_ALIGN_CENTER, 0);
    lv_label_set_text(data->password_label, "Password:");
    lv_obj_align(data->password_label, LV_ALIGN_TOP_MID, 0, 52);

    // Status line
    data->status_label = lv_label_create(page);
    lv_obj_set_style_text_font(data->status_label, text_font, 0);
    lv_obj_set_width(data->status_label, lv_pct(80));
    lv_obj_set_style_text_align(data->status_label, LV_TEXT_ALIGN_CENTER, 0);
    lv_obj_align(data->status_label, LV_ALIGN_BOTTOM_MID, 0, -20);

    // ---- Scrollable character column in the center ----
    data->char_list = lv_obj_create(page);
    lv_obj_set_size(data->char_list, 64, lv_pct(46));
    lv_obj_set_style_radius(data->char_list, 6, 0);
    lv_obj_set_style_border_width(data->char_list, 1, 0);
    lv_obj_set_style_pad_all(data->char_list, 0, 0);
    lv_obj_set_scrollbar_mode(data->char_list, LV_SCROLLBAR_MODE_ON);
    lv_obj_set_scroll_dir(data->char_list, LV_DIR_VER);
    lv_obj_align(data->char_list, LV_ALIGN_CENTER, 0, 10);

    // Populate with all 72 character buttons (scrollable)
    int char_count = strlen(PASSWORD_CHARS);
    for (int i = 0; i < char_count && i < 72; i++) {
        lv_obj_t* btn = lv_btn_create(data->char_list);
        lv_obj_set_size(btn, 60, 32);
        lv_obj_set_style_radius(btn, 2, 0);
        lv_obj_set_style_pad_all(btn, 0, 0);
        lv_obj_set_pos(btn, 0, i * 34);
        char label_text[2] = {PASSWORD_CHARS[i], 0};
        lv_obj_t* lbl = lv_label_create(btn);
        lv_obj_set_style_text_font(lbl, text_font, 0);
        lv_label_set_text(lbl, label_text);
        lv_obj_center(lbl);
        lv_obj_add_event_cb(btn, OnCharSelected, LV_EVENT_CLICKED, page);
        data->char_buttons[i] = btn;
    }

    // ---- Position controls: [<] [>] ----
    lv_obj_t* btn_left = lv_btn_create(page);
    lv_obj_set_size(btn_left, 48, 44);
    lv_obj_set_style_radius(btn_left, 8, 0);
    lv_obj_align(btn_left, LV_ALIGN_CENTER, -110, 10);
    lv_obj_add_event_cb(btn_left, OnPosLeft, LV_EVENT_CLICKED, page);
    lv_obj_t* bl = lv_label_create(btn_left);
    lv_obj_set_style_text_font(bl, text_font, 0);
    lv_label_set_text(bl, "<");
    lv_obj_center(bl);

    lv_obj_t* btn_right = lv_btn_create(page);
    lv_obj_set_size(btn_right, 48, 44);
    lv_obj_set_style_radius(btn_right, 8, 0);
    lv_obj_align(btn_right, LV_ALIGN_CENTER, 110, 10);
    lv_obj_add_event_cb(btn_right, OnPosRight, LV_EVENT_CLICKED, page);
    lv_obj_t* br = lv_label_create(btn_right);
    lv_obj_set_style_text_font(br, text_font, 0);
    lv_label_set_text(br, ">");
    lv_obj_center(br);

    // ---- Row: Del + Connect ----
    lv_obj_t* btn_back = lv_btn_create(page);
    lv_obj_set_size(btn_back, 72, 44);
    lv_obj_set_style_radius(btn_back, 8, 0);
    lv_obj_align(btn_back, LV_ALIGN_BOTTOM_MID, -60, -56);
    lv_obj_add_event_cb(btn_back, OnBackspace, LV_EVENT_CLICKED, page);
    lv_obj_t* bb = lv_label_create(btn_back);
    lv_obj_set_style_text_font(bb, text_font, 0);
    lv_label_set_text(bb, "Del");
    lv_obj_center(bb);

    lv_obj_t* btn_connect = lv_btn_create(page);
    lv_obj_set_size(btn_connect, 90, 44);
    lv_obj_set_style_radius(btn_connect, 8, 0);
    lv_obj_align(btn_connect, LV_ALIGN_BOTTOM_MID, 60, -56);
    lv_obj_add_event_cb(btn_connect, OnConnect, LV_EVENT_CLICKED, page);
    lv_obj_t* bc = lv_label_create(btn_connect);
    lv_obj_set_style_text_font(bc, text_font, 0);
    lv_label_set_text(bc, "Connect");
    lv_obj_center(bc);

    // Cancel — bottom center, below Del/Connect
    lv_obj_t* btn_cancel = lv_btn_create(page);
    lv_obj_set_size(btn_cancel, 80, 40);
    lv_obj_set_style_radius(btn_cancel, 8, 0);
    lv_obj_align(btn_cancel, LV_ALIGN_BOTTOM_MID, 0, -12);
    lv_obj_add_event_cb(btn_cancel, OnCancelPassword, LV_EVENT_CLICKED, page);
    lv_obj_t* bca = lv_label_create(btn_cancel);
    lv_obj_set_style_text_font(bca, text_font, 0);
    lv_label_set_text(bca, "Back");
    lv_obj_center(bca);

    return page;
}

// ---- Password Callbacks ----

void WifiListDisplay::UpdatePasswordDisplay(lv_obj_t* page) {
    auto* data = static_cast<PasswordPageData*>(lv_obj_get_user_data(page));
    if (!data) return;

    char buf[160];
    int pos = snprintf(buf, sizeof(buf), "PW:");
    int pw_len = strlen(data->password);
    for (int i = 0; i < pw_len; i++) {
        if (i == data->cursor_pos) {
            pos += snprintf(buf + pos, sizeof(buf) - pos, "[%c]", data->password[i]);
        } else {
            buf[pos++] = '*';
            buf[pos] = '\0';
        }
    }
    if (data->cursor_pos >= pw_len) {
        snprintf(buf + pos, sizeof(buf) - pos, "[_]");
    }
    lv_label_set_text(data->password_label, buf);
}

void WifiListDisplay::OnCharSelected(lv_event_t* e) {
    lv_obj_t* btn = static_cast<lv_obj_t*>(lv_event_get_target(e));
    auto* page = static_cast<lv_obj_t*>(lv_event_get_user_data(e));
    auto* data = static_cast<PasswordPageData*>(lv_obj_get_user_data(page));
    if (!data) return;

    lv_obj_t* label = lv_obj_get_child(btn, 0);
    if (!label) return;
    char selected = lv_label_get_text(label)[0];

    int pw_len = strlen(data->password);
    if (data->cursor_pos >= pw_len || data->cursor_pos >= 63) {
        data->password[pw_len] = selected; data->password[pw_len + 1] = '\0';
    } else {
        data->password[data->cursor_pos] = selected;
    }
    UpdatePasswordDisplay(page);
}

void WifiListDisplay::OnPosLeft(lv_event_t* e) {
    auto* page = static_cast<lv_obj_t*>(lv_event_get_user_data(e));
    auto* data = static_cast<PasswordPageData*>(lv_obj_get_user_data(page));
    if (!data) return;
    if (data->cursor_pos > 0) data->cursor_pos--;
    UpdatePasswordDisplay(page);
}

void WifiListDisplay::OnPosRight(lv_event_t* e) {
    auto* page = static_cast<lv_obj_t*>(lv_event_get_user_data(e));
    auto* data = static_cast<PasswordPageData*>(lv_obj_get_user_data(page));
    if (!data) return;
    int pw_len = strlen(data->password);
    if (data->cursor_pos < pw_len || data->cursor_pos < 63) data->cursor_pos++;
    UpdatePasswordDisplay(page);
}

void WifiListDisplay::OnBackspace(lv_event_t* e) {
    auto* page = static_cast<lv_obj_t*>(lv_event_get_user_data(e));
    auto* data = static_cast<PasswordPageData*>(lv_obj_get_user_data(page));
    if (!data) return;
    int pw_len = strlen(data->password);
    if (pw_len > 0 && data->cursor_pos < pw_len) {
        memmove(&data->password[data->cursor_pos], &data->password[data->cursor_pos + 1], pw_len - data->cursor_pos);
        if (data->cursor_pos >= (int)strlen(data->password))
            data->cursor_pos = std::max(0, (int)strlen(data->password) - 1);
    }
    UpdatePasswordDisplay(page);
}

void WifiListDisplay::OnConnect(lv_event_t* e) {
    auto* page = static_cast<lv_obj_t*>(lv_event_get_user_data(e));
    auto* data = static_cast<PasswordPageData*>(lv_obj_get_user_data(page));
    if (!data || strlen(data->password) < 8) {
        if (data) lv_label_set_text(data->status_label, "Need 8+ characters");
        return;
    }
    // Hide pages immediately, defer WiFi ops to main task
    lv_obj_add_flag(page, LV_OBJ_FLAG_HIDDEN);
    if (data->list_page_ref) lv_obj_add_flag(data->list_page_ref, LV_OBJ_FLAG_HIDDEN);

    std::string ssid_copy = data->ssid;
    std::string pw_copy = data->password;
    Application::GetInstance().Schedule([ssid_copy, pw_copy]() {
        auto* board = static_cast<WifiBoard*>(&Board::GetInstance());
        if (board->ConnectToWifi(ssid_copy, pw_copy)) {
            auto* display = static_cast<LcdDisplay*>(Board::GetInstance().GetDisplay());
            display->HideWifiListPage();
            Application::GetInstance().Alert("WiFi", "Connecting...", "", Lang::Sounds::OGG_SUCCESS);
        }
    });
}

void WifiListDisplay::OnCancelPassword(lv_event_t* e) {
    auto* page = static_cast<lv_obj_t*>(lv_event_get_user_data(e));
    auto* data = static_cast<PasswordPageData*>(lv_obj_get_user_data(page));
    if (!data) return;
    lv_obj_add_flag(page, LV_OBJ_FLAG_HIDDEN);
    if (data->list_page_ref) lv_obj_remove_flag(data->list_page_ref, LV_OBJ_FLAG_HIDDEN);
}
