#include "menstrual_display_helper.h"
#include "menstrual_reminder.h"
#include "assets/lang_config.h"
#include "application.h"
#include "board.h"
#include "display.h"

#include <esp_log.h>
#include <ctime>
#include <cstdio>

#define TAG "MenstrualDisplay"

struct MenstrualPageData {
    MenstrualReminder* reminder;
    lv_obj_t* status_label;
    lv_obj_t* info_label;
    lv_obj_t* start_btn;
    lv_obj_t* start_btn_label;
    lv_obj_t* end_btn;
    lv_obj_t* end_btn_label;
};

static MenstrualPageData* get_page_data(lv_obj_t* page) {
    return static_cast<MenstrualPageData*>(lv_obj_get_user_data(page));
}

// ---------- Start button ----------

void MenstrualDisplayHelper::OnStartButtonClicked(lv_event_t* e) {
    lv_obj_t* btn = static_cast<lv_obj_t*>(lv_event_get_target(e));
    lv_obj_t* page = lv_obj_get_parent(btn);
    auto* data = get_page_data(page);
    if (!data || !data->reminder) return;

    // Instant visual feedback (we hold the LVGL lock)
    if (data->start_btn_label) lv_label_set_text(data->start_btn_label, "OK!");

    // Defer NVS + sound to main task
    auto* reminder = data->reminder;
    Application::GetInstance().Schedule([reminder, page]() {
        reminder->MarkTodayAsPeriodStart();

        auto* display = Board::GetInstance().GetDisplay();
        {
            DisplayLockGuard lock(display);
            if (lv_obj_is_valid(page))
                RefreshMenstrualPage(page, reminder);
        }

        Application::GetInstance().PlaySound(Lang::Sounds::OGG_VIBRATION);
    });
}

// ---------- End button ----------

void MenstrualDisplayHelper::OnEndButtonClicked(lv_event_t* e) {
    lv_obj_t* btn = static_cast<lv_obj_t*>(lv_event_get_target(e));
    lv_obj_t* page = lv_obj_get_parent(btn);
    auto* data = get_page_data(page);
    if (!data || !data->reminder) return;

    if (!data->reminder->IsPeriodActive()) {
        ESP_LOGW(TAG, "End button clicked but no active period");
        return;
    }

    // Instant visual feedback
    if (data->end_btn_label) lv_label_set_text(data->end_btn_label, "OK!");

    // Defer NVS + sound to main task
    auto* reminder = data->reminder;
    Application::GetInstance().Schedule([reminder, page]() {
        reminder->MarkTodayAsPeriodEnd();

        auto* display = Board::GetInstance().GetDisplay();
        {
            DisplayLockGuard lock(display);
            if (lv_obj_is_valid(page))
                RefreshMenstrualPage(page, reminder);
        }

        Application::GetInstance().PlaySound(Lang::Sounds::OGG_VIBRATION);
    });
}

// ---------- Page Creation ----------

lv_obj_t* MenstrualDisplayHelper::CreateMenstrualPage(lv_obj_t* parent, MenstrualReminder* reminder) {
    // Fonts are NOT set on individual labels — they inherit from the page.
    // The caller (ShowMenstrualPage) sets the font on the page object.

    lv_obj_t* page = lv_obj_create(parent);
    lv_obj_set_size(page, lv_pct(100), lv_pct(100));
    lv_obj_set_style_radius(page, 0, 0);
    lv_obj_set_style_pad_all(page, 0, 0);
    lv_obj_set_style_border_width(page, 0, 0);
    lv_obj_set_style_bg_opa(page, LV_OPA_TRANSP, 0);
    lv_obj_set_scrollbar_mode(page, LV_SCROLLBAR_MODE_OFF);
    lv_obj_add_flag(page, LV_OBJ_FLAG_HIDDEN);

    auto* data = new MenstrualPageData();
    data->reminder = reminder;
    lv_obj_set_user_data(page, data);

    // ---- Title ----
    lv_obj_t* title = lv_label_create(page);
    lv_label_set_text(title, Lang::Strings::MENSTRUAL_REMINDER);
    lv_obj_align(title, LV_ALIGN_TOP_MID, 0, 20);

    // ---- Info block (Last / Next / Cycle / Together) ----
    data->info_label = lv_label_create(page);
    lv_obj_set_width(data->info_label, lv_pct(85));
    lv_obj_set_style_text_align(data->info_label, LV_TEXT_ALIGN_CENTER, 0);
    lv_label_set_long_mode(data->info_label, LV_LABEL_LONG_WRAP);
    lv_obj_align(data->info_label, LV_ALIGN_TOP_MID, 0, 56);

    // ---- Status line ----
    data->status_label = lv_label_create(page);
    lv_obj_set_width(data->status_label, lv_pct(85));
    lv_obj_set_style_text_align(data->status_label, LV_TEXT_ALIGN_CENTER, 0);
    lv_label_set_long_mode(data->status_label, LV_LABEL_LONG_WRAP);
    lv_obj_align(data->status_label, LV_ALIGN_CENTER, 0, 8);

    // ---- Two action buttons side-by-side ----
    // [ Period Started ]   [ Period Ended ]
    static const int BTN_W = 130;
    static const int BTN_H = 52;
    static const int BTN_GAP = 16;
    static const int BTN_RADIUS = 12;

    // --- Start button (left) ---
    data->start_btn = lv_btn_create(page);
    lv_obj_set_size(data->start_btn, BTN_W, BTN_H);
    lv_obj_set_style_radius(data->start_btn, BTN_RADIUS, 0);
    lv_obj_align(data->start_btn, LV_ALIGN_CENTER, -(BTN_W / 2 + BTN_GAP / 2), 64);
    lv_obj_add_event_cb(data->start_btn, OnStartButtonClicked, LV_EVENT_CLICKED, nullptr);

    data->start_btn_label = lv_label_create(data->start_btn);
    lv_label_set_text(data->start_btn_label, Lang::Strings::MENSTRUAL_TODAY_IS_PERIOD);
    lv_obj_center(data->start_btn_label);

    // --- End button (right) ---
    data->end_btn = lv_btn_create(page);
    lv_obj_set_size(data->end_btn, BTN_W, BTN_H);
    lv_obj_set_style_radius(data->end_btn, BTN_RADIUS, 0);
    lv_obj_align(data->end_btn, LV_ALIGN_CENTER, (BTN_W / 2 + BTN_GAP / 2), 64);
    lv_obj_add_event_cb(data->end_btn, OnEndButtonClicked, LV_EVENT_CLICKED, nullptr);

    data->end_btn_label = lv_label_create(data->end_btn);
    lv_label_set_text(data->end_btn_label, Lang::Strings::MENSTRUAL_PERIOD_END);
    lv_obj_center(data->end_btn_label);

    RefreshMenstrualPage(page, reminder);
    return page;
}

// ---------- Refresh ----------

void MenstrualDisplayHelper::RefreshMenstrualPage(lv_obj_t* page, MenstrualReminder* reminder) {
    auto* data = get_page_data(page);
    if (!data || !reminder) return;

    // ---- Info: Last / Next / Cycle / Together ----
    char info[200];
    int cycle = reminder->GetCycleLength();
    int days_until = reminder->DaysUntilNextPeriod();
    static const int ANNIVERSARY_EPOCH_DAYS = 20563;
    int today_days = static_cast<int>(time(nullptr) / 86400);
    int anniv_days = today_days - ANNIVERSARY_EPOCH_DAYS;
    snprintf(info, sizeof(info),
             "Last: %s\nNext: %s (%dd)\nCycle: %dd\nTogether: %d days",
             reminder->GetLastPeriodDateStr().c_str(),
             reminder->GetNextPeriodDateStr().c_str(),
             days_until >= 0 ? days_until : 0,
             cycle, anniv_days);
    lv_label_set_text(data->info_label, info);

    // ---- Status line ----
    if (reminder->IsPeriodActive()) {
        // Currently in a period (start clicked, end not yet clicked)
        char buf[64];
        snprintf(buf, sizeof(buf), "%s: %s",
                 Lang::Strings::MENSTRUAL_PERIOD_START_CONFIRMED,
                 reminder->GetLastPeriodDateStr().c_str());
        lv_label_set_text(data->status_label, buf);
    } else if (reminder->IsPeriodDay()) {
        lv_label_set_text(data->status_label, Lang::Strings::MENSTRUAL_REMINDER_MSG);
    } else if (reminder->GetLastPeriodDateStr() != "--") {
        char buf[64];
        snprintf(buf, sizeof(buf), "Last: %s • %dd",
                 reminder->GetLastPeriodDateStr().c_str(),
                 reminder->GetPeriodLength());
        lv_label_set_text(data->status_label, buf);
    } else {
        lv_label_set_text(data->status_label, "");
    }

    // ---- Button labels: always show defaults (user can re-click anytime) ----
    if (data->start_btn_label)
        lv_label_set_text(data->start_btn_label, Lang::Strings::MENSTRUAL_TODAY_IS_PERIOD);
    if (data->end_btn_label)
        lv_label_set_text(data->end_btn_label, Lang::Strings::MENSTRUAL_PERIOD_END);
}
