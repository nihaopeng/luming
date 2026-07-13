#include "menstrual_display_helper.h"
#include "menstrual_reminder.h"
#include "assets/lang_config.h"
#include "application.h"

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

    auto& app = Application::GetInstance();
    app.Alert(Lang::Strings::MENSTRUAL_REMINDER,
              Lang::Strings::MENSTRUAL_PERIOD_START_CONFIRMED,
              "", Lang::Sounds::OGG_SUCCESS);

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
    auto* text_font = &BUILTIN_TEXT_FONT;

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

    // Layout tuned for 466x466 round display (usable center ~350px diameter)
    // Title
    lv_obj_t* title = lv_label_create(page);
    lv_obj_set_style_text_font(title, text_font, 0);
    lv_label_set_text(title, Lang::Strings::MENSTRUAL_REMINDER);
    lv_obj_align(title, LV_ALIGN_TOP_MID, 0, 40);

    // Status line — allow 2-line wrap for long Chinese strings
    data->status_label = lv_label_create(page);
    lv_obj_set_style_text_font(data->status_label, text_font, 0);
    lv_obj_set_width(data->status_label, lv_pct(82));
    lv_obj_set_style_text_align(data->status_label, LV_TEXT_ALIGN_CENTER, 0);
    lv_label_set_long_mode(data->status_label, LV_LABEL_LONG_WRAP);
    lv_obj_align(data->status_label, LV_ALIGN_TOP_MID, 0, 80);

    // Next period
    data->next_period_label = lv_label_create(page);
    lv_obj_set_style_text_font(data->next_period_label, text_font, 0);
    lv_obj_set_width(data->next_period_label, lv_pct(82));
    lv_obj_set_style_text_align(data->next_period_label, LV_TEXT_ALIGN_CENTER, 0);
    lv_obj_align(data->next_period_label, LV_ALIGN_CENTER, 0, -56);

    // Last period
    data->last_period_label = lv_label_create(page);
    lv_obj_set_style_text_font(data->last_period_label, text_font, 0);
    lv_obj_set_width(data->last_period_label, lv_pct(82));
    lv_obj_set_style_text_align(data->last_period_label, LV_TEXT_ALIGN_CENTER, 0);
    lv_obj_align(data->last_period_label, LV_ALIGN_CENTER, 0, -20);

    // Confirm button — auto-width to fit Chinese text, never clip
    lv_obj_t* confirm_btn = lv_btn_create(page);
    lv_obj_set_height(confirm_btn, 50);
    lv_obj_set_style_radius(confirm_btn, 12, 0);
    lv_obj_set_style_pad_hor(confirm_btn, 20, 0);
    lv_obj_align(confirm_btn, LV_ALIGN_CENTER, 0, 22);
    lv_obj_add_event_cb(confirm_btn, OnConfirmButtonClicked, LV_EVENT_CLICKED, nullptr);

    lv_obj_t* btn_label = lv_label_create(confirm_btn);
    lv_obj_set_style_text_font(btn_label, text_font, 0);
    lv_label_set_text(btn_label, Lang::Strings::MENSTRUAL_TODAY_IS_PERIOD);
    lv_obj_center(btn_label);

    // ---- Settings rows (moved higher to stay inside circle) ----
    // Cycle row
    lv_obj_t* cycle_row = lv_obj_create(page);
    lv_obj_set_size(cycle_row, lv_pct(75), 38);
    lv_obj_set_style_bg_opa(cycle_row, LV_OPA_TRANSP, 0);
    lv_obj_set_style_border_width(cycle_row, 0, 0);
    lv_obj_set_style_pad_all(cycle_row, 0, 0);
    lv_obj_align(cycle_row, LV_ALIGN_CENTER, 0, 80);

    lv_obj_t* cycle_minus = lv_btn_create(cycle_row);
    lv_obj_set_size(cycle_minus, 44, 34);
    lv_obj_set_style_radius(cycle_minus, 8, 0);
    lv_obj_add_event_cb(cycle_minus, OnCycleAdjustClicked, LV_EVENT_CLICKED, reinterpret_cast<void*>(-1));
    lv_obj_align(cycle_minus, LV_ALIGN_LEFT_MID, 0, 0);
    lv_obj_t* minus1 = lv_label_create(cycle_minus);
    lv_obj_set_style_text_font(minus1, text_font, 0);
    lv_label_set_text(minus1, "-");
    lv_obj_center(minus1);

    lv_obj_t* cycle_title = lv_label_create(cycle_row);
    lv_obj_set_style_text_font(cycle_title, text_font, 0);
    lv_label_set_text(cycle_title, Lang::Strings::MENSTRUAL_CYCLE_LENGTH);
    lv_obj_align(cycle_title, LV_ALIGN_LEFT_MID, 52, 0);

    data->cycle_label = lv_label_create(cycle_row);
    lv_obj_set_style_text_font(data->cycle_label, text_font, 0);
    lv_obj_align(data->cycle_label, LV_ALIGN_RIGHT_MID, -52, 0);

    lv_obj_t* cycle_plus = lv_btn_create(cycle_row);
    lv_obj_set_size(cycle_plus, 44, 34);
    lv_obj_set_style_radius(cycle_plus, 8, 0);
    lv_obj_add_event_cb(cycle_plus, OnCycleAdjustClicked, LV_EVENT_CLICKED, reinterpret_cast<void*>(1));
    lv_obj_align(cycle_plus, LV_ALIGN_RIGHT_MID, 0, 0);
    lv_obj_t* plus1 = lv_label_create(cycle_plus);
    lv_obj_set_style_text_font(plus1, text_font, 0);
    lv_label_set_text(plus1, "+");
    lv_obj_center(plus1);

    // Period row
    lv_obj_t* period_row = lv_obj_create(page);
    lv_obj_set_size(period_row, lv_pct(75), 38);
    lv_obj_set_style_bg_opa(period_row, LV_OPA_TRANSP, 0);
    lv_obj_set_style_border_width(period_row, 0, 0);
    lv_obj_set_style_pad_all(period_row, 0, 0);
    lv_obj_align(period_row, LV_ALIGN_CENTER, 0, 128);

    lv_obj_t* period_minus = lv_btn_create(period_row);
    lv_obj_set_size(period_minus, 44, 34);
    lv_obj_set_style_radius(period_minus, 8, 0);
    lv_obj_add_event_cb(period_minus, OnPeriodAdjustClicked, LV_EVENT_CLICKED, reinterpret_cast<void*>(-1));
    lv_obj_align(period_minus, LV_ALIGN_LEFT_MID, 0, 0);
    lv_obj_t* minus2 = lv_label_create(period_minus);
    lv_obj_set_style_text_font(minus2, text_font, 0);
    lv_label_set_text(minus2, "-");
    lv_obj_center(minus2);

    lv_obj_t* period_title = lv_label_create(period_row);
    lv_obj_set_style_text_font(period_title, text_font, 0);
    lv_label_set_text(period_title, Lang::Strings::MENSTRUAL_PERIOD_LENGTH);
    lv_obj_align(period_title, LV_ALIGN_LEFT_MID, 52, 0);

    data->period_label = lv_label_create(period_row);
    lv_obj_set_style_text_font(data->period_label, text_font, 0);
    lv_obj_align(data->period_label, LV_ALIGN_RIGHT_MID, -52, 0);

    lv_obj_t* period_plus = lv_btn_create(period_row);
    lv_obj_set_size(period_plus, 44, 34);
    lv_obj_set_style_radius(period_plus, 8, 0);
    lv_obj_add_event_cb(period_plus, OnPeriodAdjustClicked, LV_EVENT_CLICKED, reinterpret_cast<void*>(1));
    lv_obj_align(period_plus, LV_ALIGN_RIGHT_MID, 0, 0);
    lv_obj_t* plus2 = lv_label_create(period_plus);
    lv_obj_set_style_text_font(plus2, text_font, 0);
    lv_label_set_text(plus2, "+");
    lv_obj_center(plus2);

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
    snprintf(buf, sizeof(buf), "%d", reminder->GetCycleLength());
    lv_label_set_text(data->cycle_label, buf);
    snprintf(buf, sizeof(buf), "%d", reminder->GetPeriodLength());
    lv_label_set_text(data->period_label, buf);
}
