#ifndef WIFI_LIST_DISPLAY_H
#define WIFI_LIST_DISPLAY_H

#include <lvgl.h>
#include <esp_wifi_types_generic.h>
#include <vector>
#include <string>

/**
 * Self-contained WiFi provisioning UI for the device display.
 * Flow: WiFi List Page -> Password Input Page -> Connect
 * Designed for 466x466 round AMOLED with touch.
 */
class WifiListDisplay {
public:
    struct WifiListData {
        lv_obj_t* list_container;
        lv_obj_t* status_label;
        lv_obj_t* scan_btn;
        lv_obj_t* ssid_buttons[6];
        std::vector<wifi_ap_record_t> ap_records;
    };

    struct PasswordPageData {
        std::string ssid;
        char password[64];
        int cursor_pos;
        lv_obj_t* ssid_label;
        lv_obj_t* password_label;
        lv_obj_t* status_label;
        lv_obj_t* list_page_ref;
        lv_obj_t* char_list;
        lv_obj_t* char_buttons[72];
    };

    static lv_obj_t* CreateWifiListPage(lv_obj_t* parent);
    static void RefreshWifiList(lv_obj_t* page);

    static lv_obj_t* CreatePasswordPage(lv_obj_t* parent, const std::string& ssid);

private:
    static void OnSsidClicked(lv_event_t* e);
    static void OnScanButtonClicked(lv_event_t* e);
    static void OnClearButtonClicked(lv_event_t* e);

    static void OnCharSelected(lv_event_t* e);
    static void OnPosLeft(lv_event_t* e);
    static void OnPosRight(lv_event_t* e);
    static void OnBackspace(lv_event_t* e);
    static void OnConnect(lv_event_t* e);
    static void OnCancelPassword(lv_event_t* e);

    static void UpdatePasswordDisplay(lv_obj_t* page);

    static const char* PASSWORD_CHARS;
};

#endif // WIFI_LIST_DISPLAY_H
