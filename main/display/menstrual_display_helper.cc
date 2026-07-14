#include "menstrual_display_helper.h"
#include "menstrual_reminder.h"
#include "assets/lang_config.h"
#include "application.h"
#include "board.h"
#include "lvgl_theme.h"

#include <esp_log.h>
#include <cstdio>

#define TAG "MenstrualDisplay"

LV_FONT_DECLARE(BUILTIN_TEXT_FONT);

struct MenstrualPageData {
    MenstrualReminder* reminder;
    lv_obj_t* cycle_label;
    lv_obj_t* period_label;
    lv_obj_t* next_period_label;
    lv_obj_t* last_period_label;
    lv_obj_t* status_label;
};

static MenstrualPageData* get_page_data(lv_obj_t* page) {
    return static_cast<MenstrualPageData*>(lv_obj_get_user_data(page));
}

void MenstrualDisplayHelper::OnConfirmButtonClicked(lv_event_t* e) {
    lv_obj_t* btn = static_cast<lv_obj_t*>(lv_event_get_target(e));
    lv_obj_t* page = lv_obj_get_parent(btn);
    auto* data = get_page_data(page);
    if (!data || !data->reminder) return;

    data->reminder->MarkTodayAsPeriodStart();

    // Visual feedback: change button text briefly
    lv_obj_t* confirm_label = lv_obj_get_child(btn, 0);
    if (confirm_label) lv_label_set_text(confirm_label, "OK!");

    RefreshMenstrualPage(page, data->reminder);
}

void MenstrualDisplayHelper::OnCycleAdjustClicked(lv_event_t* e) {
    lv_obj_t* btn = static_cast<lv_obj_t*>(lv_event_get_target(e));
    lv_obj_t* page = lv_obj_get_parent(lv_obj_get_parent(btn));
    auto* data = get_page_data(page);
    if (!data || !data->reminder) return;

    int delta = reinterpret_cast<intptr_t>(lv_event_get_user_data(e));
    int new_val = data->reminder->GetCycleLength() + delta;
    data->reminder->SetCycleLength(new_val);

    RefreshMenstrualPage(page, data->reminder);
}

void MenstrualDisplayHelper::OnPeriodAdjustClicked(lv_event_t* e) {
    lv_obj_t* btn = static_cast<lv_obj_t*>(lv_event_get_target(e));
    lv_obj_t* page = lv_obj_get_parent(lv_obj_get_parent(btn));
    auto* data = get_page_data(page);
    if (!data || !data->reminder) return;

    int delta = reinterpret_cast<intptr_t>(lv_event_get_user_data(e));
    int new_val = data->reminder->GetPeriodLength() + delta;
    data->reminder->SetPeriodLength(new_val);

    RefreshMenstrualPage(page, data->reminder);
}

lv_obj_t* MenstrualDisplayHelper::CreateMenstrualPage(lv_obj_t* parent, MenstrualReminder* reminder) {
    // Use the theme's font (may be SPIFFS-loaded from assets.bin, e.g. font_puhui_common_20_4)
    auto display = Board::GetInstance().GetDisplay();
    auto* theme = static_cast<LvglTheme*>(display->GetTheme());
    auto* text_font = theme ? theme->text_font()->font() : &BUILTIN_TEXT_FONT;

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

    // === Top: title + status ===
    lv_obj_t* title = lv_label_create(page);
    lv_obj_set_style_text_font(title, text_font, 0);
    lv_label_set_text(title, Lang::Strings::MENSTRUAL_REMINDER);
    lv_obj_align(title, LV_ALIGN_TOP_MID, 0, 32);

    data->status_label = lv_label_create(page);
    lv_obj_set_style_text_font(data->status_label, text_font, 0);
    lv_obj_set_width(data->status_label, lv_pct(82));
    lv_obj_set_style_text_align(data->status_label, LV_TEXT_ALIGN_CENTER, 0);
    lv_label_set_long_mode(data->status_label, LV_LABEL_LONG_WRAP);
    lv_obj_align(data->status_label, LV_ALIGN_TOP_MID, 0, 68);

    // === Center: info + big action button ===
    data->last_period_label = lv_label_create(page);
    lv_obj_set_style_text_font(data->last_period_label, text_font, 0);
    lv_obj_set_width(data->last_period_label, lv_pct(82));
    lv_obj_set_style_text_align(data->last_period_label, LV_TEXT_ALIGN_CENTER, 0);
    lv_obj_align(data->last_period_label, LV_ALIGN_CENTER, 0, -64);

    data->next_period_label = lv_label_create(page);
    lv_obj_set_style_text_font(data->next_period_label, text_font, 0);
    lv_obj_set_width(data->next_period_label, lv_pct(82));
    lv_obj_set_style_text_align(data->next_period_label, LV_TEXT_ALIGN_CENTER, 0);
    lv_obj_align(data->next_period_label, LV_ALIGN_CENTER, 0, -26);

    // Big confirm button
    lv_obj_t* confirm_btn = lv_btn_create(page);
    lv_obj_set_height(confirm_btn, 52);
    lv_obj_set_style_radius(confirm_btn, 14, 0);
    lv_obj_set_style_pad_hor(confirm_btn, 24, 0);
    lv_obj_align(confirm_btn, LV_ALIGN_CENTER, 0, 22);
    lv_obj_add_event_cb(confirm_btn, OnConfirmButtonClicked, LV_EVENT_CLICKED, nullptr);

    lv_obj_t* btn_label = lv_label_create(confirm_btn);
    lv_obj_set_style_text_font(btn_label, text_font, 0);
    lv_label_set_text(btn_label, Lang::Strings::MENSTRUAL_TODAY_IS_PERIOD);
    lv_obj_center(btn_label);

    // === Bottom: settings ===
    // Cycle:  [-]  28d  [+]
    lv_obj_t* cycle_row = lv_obj_create(page);
    lv_obj_set_size(cycle_row, lv_pct(78), 42);
    lv_obj_set_style_bg_opa(cycle_row, LV_OPA_TRANSP, 0);
    lv_obj_set_style_border_width(cycle_row, 0, 0);
    lv_obj_set_style_pad_all(cycle_row, 0, 0);
    lv_obj_align(cycle_row, LV_ALIGN_CENTER, 0, 90);

    lv_obj_t* c_minus = lv_btn_create(cycle_row);
    lv_obj_set_size(c_minus, 50, 38);
    lv_obj_set_style_radius(c_minus, 10, 0);
    lv_obj_add_event_cb(c_minus, OnCycleAdjustClicked, LV_EVENT_CLICKED, reinterpret_cast<void*>(-1));
    lv_obj_align(c_minus, LV_ALIGN_LEFT_MID, 0, 0);
    lv_obj_t* cm = lv_label_create(c_minus);
    lv_obj_set_style_text_font(cm, text_font, 0);
    lv_label_set_text(cm, "-");
    lv_obj_center(cm);

    lv_obj_t* ct = lv_label_create(cycle_row);
    lv_obj_set_style_text_font(ct, text_font, 0);
    lv_label_set_text(ct, Lang::Strings::MENSTRUAL_CYCLE_LENGTH);
    lv_obj_align(ct, LV_ALIGN_CENTER, -18, 0);

    data->cycle_label = lv_label_create(cycle_row);
    lv_obj_set_style_text_font(data->cycle_label, text_font, 0);
    lv_obj_align(data->cycle_label, LV_ALIGN_CENTER, 18, 0);

    lv_obj_t* c_plus = lv_btn_create(cycle_row);
    lv_obj_set_size(c_plus, 50, 38);
    lv_obj_set_style_radius(c_plus, 10, 0);
    lv_obj_add_event_cb(c_plus, OnCycleAdjustClicked, LV_EVENT_CLICKED, reinterpret_cast<void*>(1));
    lv_obj_align(c_plus, LV_ALIGN_RIGHT_MID, 0, 0);
    lv_obj_t* cp = lv_label_create(c_plus);
    lv_obj_set_style_text_font(cp, text_font, 0);
    lv_label_set_text(cp, "+");
    lv_obj_center(cp);

    // Period:  [-]  5d  [+]
    lv_obj_t* period_row = lv_obj_create(page);
    lv_obj_set_size(period_row, lv_pct(78), 42);
    lv_obj_set_style_bg_opa(period_row, LV_OPA_TRANSP, 0);
    lv_obj_set_style_border_width(period_row, 0, 0);
    lv_obj_set_style_pad_all(period_row, 0, 0);
    lv_obj_align(period_row, LV_ALIGN_CENTER, 0, 140);

    lv_obj_t* p_minus = lv_btn_create(period_row);
    lv_obj_set_size(p_minus, 50, 38);
    lv_obj_set_style_radius(p_minus, 10, 0);
    lv_obj_add_event_cb(p_minus, OnPeriodAdjustClicked, LV_EVENT_CLICKED, reinterpret_cast<void*>(-1));
    lv_obj_align(p_minus, LV_ALIGN_LEFT_MID, 0, 0);
    lv_obj_t* pm = lv_label_create(p_minus);
    lv_obj_set_style_text_font(pm, text_font, 0);
    lv_label_set_text(pm, "-");
    lv_obj_center(pm);

    lv_obj_t* pt = lv_label_create(period_row);
    lv_obj_set_style_text_font(pt, text_font, 0);
    lv_label_set_text(pt, Lang::Strings::MENSTRUAL_PERIOD_LENGTH);
    lv_obj_align(pt, LV_ALIGN_CENTER, -18, 0);

    data->period_label = lv_label_create(period_row);
    lv_obj_set_style_text_font(data->period_label, text_font, 0);
    lv_obj_align(data->period_label, LV_ALIGN_CENTER, 18, 0);

    lv_obj_t* p_plus = lv_btn_create(period_row);
    lv_obj_set_size(p_plus, 50, 38);
    lv_obj_set_style_radius(p_plus, 10, 0);
    lv_obj_add_event_cb(p_plus, OnPeriodAdjustClicked, LV_EVENT_CLICKED, reinterpret_cast<void*>(1));
    lv_obj_align(p_plus, LV_ALIGN_RIGHT_MID, 0, 0);
    lv_obj_t* pp = lv_label_create(p_plus);
    lv_obj_set_style_text_font(pp, text_font, 0);
    lv_label_set_text(pp, "+");
    lv_obj_center(pp);

    RefreshMenstrualPage(page, reminder);
    return page;
}

void MenstrualDisplayHelper::RefreshMenstrualPage(lv_obj_t* page, MenstrualReminder* reminder) {
    auto* data = get_page_data(page);
    if (!data || !reminder) return;

    if (reminder->IsTodayMarked()) {
        lv_label_set_text(data->status_label, Lang::Strings::MENSTRUAL_PERIOD_START_CONFIRMED);
    } else if (reminder->IsPeriodDay()) {
        lv_label_set_text(data->status_label, Lang::Strings::MENSTRUAL_REMINDER_MSG);
    } else {
        lv_label_set_text(data->status_label, "");
    }

    int days_until = reminder->DaysUntilNextPeriod();
    std::string next_date = reminder->GetNextPeriodDateStr();
    char next_buf[128];
    if (days_until >= 0) {
        snprintf(next_buf, sizeof(next_buf), "%s: %s (%d %s)",
                 Lang::Strings::MENSTRUAL_NEXT_PERIOD_IN,
                 next_date.c_str(), days_until,
                 Lang::Strings::MENSTRUAL_DAYS);
    } else {
        snprintf(next_buf, sizeof(next_buf), "%s: --", Lang::Strings::MENSTRUAL_NEXT_PERIOD_IN);
    }
    lv_label_set_text(data->next_period_label, next_buf);

    std::string last_date = reminder->GetLastPeriodDateStr();
    char last_buf[64];
    snprintf(last_buf, sizeof(last_buf), "Last: %s", last_date.c_str());
    lv_label_set_text(data->last_period_label, last_buf);

    char buf[16];
    snprintf(buf, sizeof(buf), "%dd", reminder->GetCycleLength());
    lv_label_set_text(data->cycle_label, buf);
    snprintf(buf, sizeof(buf), "%dd", reminder->GetPeriodLength());
    lv_label_set_text(data->period_label, buf);
}
