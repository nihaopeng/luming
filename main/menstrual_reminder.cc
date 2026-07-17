#include "menstrual_reminder.h"
#include "settings.h"
#include "application.h"
#include "board.h"
#include "assets/lang_config.h"

#include <esp_log.h>
#include <ctime>
#include <cstring>
#include <cstdio>
#include <algorithm>

#define TAG "MenstrualReminder"

static const char* NVS_NS = "menstrual";
static const char* KEY_LAST_PERIOD = "last_p";
static const char* KEY_LAST_END    = "last_e";
static const char* KEY_HISTORY_CNT = "hist_n";
static const char* KEY_HISTORY_PFX = "h_";
static const char* KEY_LAST_REM    = "rem";

MenstrualReminder::MenstrualReminder() {}
MenstrualReminder::~MenstrualReminder() {}

void MenstrualReminder::Initialize() {
    if (initialized_) return;
    initialized_ = true;
    LoadSettings();
    LoadHistory();
    ESP_LOGI(TAG, "Initialized: last=%d, end=%d, history=%d records, cycle=%d",
             last_period_start_days_, period_end_days_,
             (int)period_history_.size(), GetCycleLength());
}

int MenstrualReminder::GetTodayDays() const {
    return static_cast<int>(time(nullptr) / 86400);
}

std::string MenstrualReminder::DaysToDateStr(int days) const {
    time_t t = static_cast<time_t>(days) * 86400;
    struct tm tm_info;
    localtime_r(&t, &tm_info);
    char buf[32];
    int y = tm_info.tm_year + 1900;
    int m = tm_info.tm_mon + 1;
    int d = tm_info.tm_mday;
    snprintf(buf, sizeof(buf), "%04d-%02d-%02d", y, m, d);
    return std::string(buf);
}

void MenstrualReminder::LoadSettings() {
    Settings settings(NVS_NS, false);
    last_period_start_days_ = settings.GetInt(KEY_LAST_PERIOD, 0);
    period_end_days_        = settings.GetInt(KEY_LAST_END, 0);
    last_reminder_day_      = settings.GetInt(KEY_LAST_REM, 0);
}

void MenstrualReminder::SaveSettings() {
    Settings settings(NVS_NS, true);
    settings.SetInt(KEY_LAST_PERIOD, last_period_start_days_);
    settings.SetInt(KEY_LAST_END,    period_end_days_);
    settings.SetInt(KEY_LAST_REM,    last_reminder_day_);
}

void MenstrualReminder::LoadHistory() {
    Settings settings(NVS_NS, false);
    int count = settings.GetInt(KEY_HISTORY_CNT, 0);
    period_history_.clear();
    for (int i = 0; i < count && i < 24; i++) {
        char key[16];
        snprintf(key, sizeof(key), "%s%d", KEY_HISTORY_PFX, i);
        int val = settings.GetInt(key, 0);
        if (val > 0) period_history_.push_back(val);
    }
    std::sort(period_history_.begin(), period_history_.end(), std::greater<int>());
}

void MenstrualReminder::SaveHistory() {
    Settings settings(NVS_NS, true);
    int count = static_cast<int>(period_history_.size());
    settings.SetInt(KEY_HISTORY_CNT, count);
    for (int i = 0; i < count && i < 24; i++) {
        char key[16];
        snprintf(key, sizeof(key), "%s%d", KEY_HISTORY_PFX, i);
        settings.SetInt(key, period_history_[i]);
    }
}

int MenstrualReminder::CalcCycleLength() const {
    if (period_history_.size() < 2) return 28;
    int sum = 0, count = 0;
    for (size_t i = 1; i < period_history_.size(); i++) {
        int diff = period_history_[i - 1] - period_history_[i];
        if (diff > 15 && diff < 60) { // sanity range
            sum += diff;
            count++;
        }
    }
    return count > 0 ? sum / count : 28;
}

int MenstrualReminder::GetCycleLength() const {
    return CalcCycleLength();
}

int MenstrualReminder::GetPeriodLength() const {
    if (last_period_start_days_ > 0 && period_end_days_ > 0) {
        int len = period_end_days_ - last_period_start_days_ + 1;
        if (len >= 1 && len <= 14) return len; // sanity check
    }
    return 5; // default
}

void MenstrualReminder::MarkTodayAsPeriodStart() {
    int today = GetTodayDays();

    // Always reset start to today (anti-mistouch: user can re-click)
    last_period_start_days_ = today;
    period_end_days_ = 0; // reset end — new period begins

    // Add to history if not already the latest entry
    if (period_history_.empty() || period_history_[0] != today) {
        period_history_.insert(period_history_.begin(), today);
        if (period_history_.size() > 24) period_history_.pop_back();
    }

    SaveSettings();
    SaveHistory();

    int cycle = GetCycleLength();
    ESP_LOGI(TAG, "Period start: %s, cycle=%d", DaysToDateStr(today).c_str(), cycle);
}

void MenstrualReminder::MarkTodayAsPeriodEnd() {
    if (last_period_start_days_ == 0) {
        ESP_LOGW(TAG, "Cannot end period — no start recorded");
        return;
    }

    int today = GetTodayDays();
    if (today < last_period_start_days_) {
        ESP_LOGW(TAG, "Cannot end period — end date before start date");
        return;
    }

    period_end_days_ = today;
    SaveSettings();

    int len = today - last_period_start_days_ + 1;
    ESP_LOGI(TAG, "Period end: %s, duration=%d days",
             DaysToDateStr(today).c_str(), len);
}

bool MenstrualReminder::IsPeriodActive() const {
    if (last_period_start_days_ == 0) return false;
    if (period_end_days_ > 0) return false; // already ended
    return true;
}

bool MenstrualReminder::IsPeriodDay() const {
    if (last_period_start_days_ == 0) return false;
    int today = GetTodayDays();
    if (today < last_period_start_days_) return false;

    // If end is recorded, today must be ≤ end; otherwise use estimated end
    int end = (period_end_days_ > 0)
                  ? period_end_days_
                  : last_period_start_days_ + GetPeriodLength() - 1;
    return today <= end;
}

bool MenstrualReminder::ShouldRemindToday() const {
    if (last_period_start_days_ == 0) return false;
    int today = GetTodayDays();
    int next = last_period_start_days_ + GetCycleLength();
    return (today == next);
}

int MenstrualReminder::DaysUntilNextPeriod() const {
    if (last_period_start_days_ == 0) return -1;
    int today = GetTodayDays();
    int next = last_period_start_days_ + GetCycleLength();
    while (next <= today) next += GetCycleLength();
    return next - today;
}

std::string MenstrualReminder::GetNextPeriodDateStr() const {
    int d = DaysUntilNextPeriod();
    return d >= 0 ? DaysToDateStr(GetTodayDays() + d) : "--";
}

std::string MenstrualReminder::GetLastPeriodDateStr() const {
    if (last_period_start_days_ == 0) return "--";

    if (period_end_days_ > 0) {
        // Complete period — show range
        return DaysToDateStr(last_period_start_days_) + " ~ "
             + DaysToDateStr(period_end_days_);
    }

    // Only start recorded, period may still be ongoing
    return DaysToDateStr(last_period_start_days_);
}

bool MenstrualReminder::ReminderAlreadyShownToday() const {
    return last_reminder_day_ == GetTodayDays();
}

bool MenstrualReminder::CheckAndRemind() {
    if (!initialized_) return false;
    if (ReminderAlreadyShownToday()) return false;
    if (!ShouldRemindToday()) return false;

    last_reminder_day_ = GetTodayDays();
    SaveSettings();

    Application::GetInstance().Alert(
        Lang::Strings::MENSTRUAL_REMINDER,
        Lang::Strings::MENSTRUAL_REMINDER_MSG,
        "", Lang::Sounds::OGG_VIBRATION);

    ESP_LOGI(TAG, "Reminder triggered");
    return true;
}

std::string MenstrualReminder::GetStatusJson() {
    char buf[256];
    snprintf(buf, sizeof(buf),
        "{\"last_period\":\"%s\",\"next_period\":\"%s\",\"days_until\":%d,"
        "\"cycle_days\":%d,\"period_days\":%d,\"history_count\":%d,"
        "\"is_period_day\":%s,\"period_active\":%s}",
        GetLastPeriodDateStr().c_str(),
        GetNextPeriodDateStr().c_str(),
        DaysUntilNextPeriod(),
        GetCycleLength(),
        GetPeriodLength(),
        (int)period_history_.size(),
        IsPeriodDay() ? "true" : "false",
        IsPeriodActive() ? "true" : "false");
    return std::string(buf);
}
