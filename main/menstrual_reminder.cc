#include "menstrual_reminder.h"
#include "settings.h"
#include "application.h"
#include "board.h"
#include "assets/lang_config.h"

#include <esp_log.h>
#include <ctime>
#include <cstring>
#include <algorithm>

#define TAG "MenstrualReminder"

static const char* NVS_NS = "menstrual";
static const char* KEY_CYCLE_LENGTH = "cycle_len";
static const char* KEY_PERIOD_LENGTH = "period_len";
static const char* KEY_LAST_PERIOD = "last_period";
static const char* KEY_HISTORY_COUNT = "hist_cnt";
static const char* KEY_HISTORY_PREFIX = "hist_";
static const char* KEY_LAST_REMINDER = "last_rem";

MenstrualReminder::MenstrualReminder() {
}

MenstrualReminder::~MenstrualReminder() {
}

void MenstrualReminder::Initialize() {
    if (initialized_) return;
    initialized_ = true;

    LoadSettings();
    LoadHistory();

    ESP_LOGI(TAG, "Initialized: cycle=%d days, period=%d days, last_period=%d",
             cycle_length_, period_length_, last_period_start_days_);
}

int MenstrualReminder::GetTodayDays() const {
    time_t now = time(nullptr);
    // Days since epoch
    return static_cast<int>(now / 86400);
}

std::string MenstrualReminder::DaysToDateStr(int days) const {
    time_t t = static_cast<time_t>(days) * 86400;
    struct tm tm_info;
    localtime_r(&t, &tm_info);
    char buf[32];
    int year = tm_info.tm_year + 1900;
    int mon = tm_info.tm_mon + 1;
    int mday = tm_info.tm_mday;
    snprintf(buf, sizeof(buf), "%04d-%02d-%02d", year, mon, mday);
    return std::string(buf);
}

void MenstrualReminder::LoadSettings() {
    Settings settings(NVS_NS, false);
    cycle_length_ = settings.GetInt(KEY_CYCLE_LENGTH, 28);
    period_length_ = settings.GetInt(KEY_PERIOD_LENGTH, 5);
    last_period_start_days_ = settings.GetInt(KEY_LAST_PERIOD, 0);
    last_reminder_day_ = settings.GetInt(KEY_LAST_REMINDER, 0);

    // Sanity checks
    if (cycle_length_ < 20) cycle_length_ = 28;
    if (cycle_length_ > 60) cycle_length_ = 28;
    if (period_length_ < 1) period_length_ = 5;
    if (period_length_ > 14) period_length_ = 5;
}

void MenstrualReminder::SaveSettings() {
    Settings settings(NVS_NS, true);
    settings.SetInt(KEY_CYCLE_LENGTH, cycle_length_);
    settings.SetInt(KEY_PERIOD_LENGTH, period_length_);
    settings.SetInt(KEY_LAST_PERIOD, last_period_start_days_);
    settings.SetInt(KEY_LAST_REMINDER, last_reminder_day_);
}

void MenstrualReminder::LoadHistory() {
    Settings settings(NVS_NS, false);
    int count = settings.GetInt(KEY_HISTORY_COUNT, 0);
    period_history_.clear();
    for (int i = 0; i < count && i < 24; i++) {
        char key[16];
        snprintf(key, sizeof(key), "%s%d", KEY_HISTORY_PREFIX, i);
        int val = settings.GetInt(key, 0);
        if (val > 0) {
            period_history_.push_back(val);
        }
    }
    // Keep sorted (newest first)
    std::sort(period_history_.begin(), period_history_.end(), std::greater<int>());
}

void MenstrualReminder::SaveHistory() {
    Settings settings(NVS_NS, true);
    int count = static_cast<int>(period_history_.size());
    settings.SetInt(KEY_HISTORY_COUNT, count);
    for (int i = 0; i < count && i < 24; i++) {
        char key[16];
        snprintf(key, sizeof(key), "%s%d", KEY_HISTORY_PREFIX, i);
        settings.SetInt(key, period_history_[i]);
    }
}

void MenstrualReminder::SetCycleLength(int days) {
    if (days < 20) days = 20;
    if (days > 60) days = 60;
    cycle_length_ = days;
    SaveSettings();
}

void MenstrualReminder::SetPeriodLength(int days) {
    if (days < 1) days = 1;
    if (days > 14) days = 14;
    period_length_ = days;
    SaveSettings();
}

void MenstrualReminder::MarkTodayAsPeriodStart() {
    int today = GetTodayDays();

    // Don't record duplicate entries for the same day
    if (!period_history_.empty() && period_history_[0] == today) {
        ESP_LOGI(TAG, "Today already marked as period start");
        return;
    }

    last_period_start_days_ = today;
    period_history_.insert(period_history_.begin(), today);

    // Keep maximum 24 history entries
    if (period_history_.size() > 24) {
        period_history_.pop_back();
    }

    SaveSettings();
    SaveHistory();

    ESP_LOGI(TAG, "Marked today (%s) as period start", DaysToDateStr(today).c_str());
}

bool MenstrualReminder::IsTodayMarked() const {
    int today = GetTodayDays();
    return (last_period_start_days_ == today);
}

bool MenstrualReminder::IsPeriodDay() {
    if (last_period_start_days_ == 0) return false;

    int today = GetTodayDays();
    int days_since_start = today - last_period_start_days_;

    // Check if we're within the period window
    if (days_since_start >= 0 && days_since_start < period_length_) {
        return true;
    }

    // Also check if current day falls within any predicted period window
    // in case today is a predicted period start day
    return ShouldRemindToday();
}

bool MenstrualReminder::ShouldRemindToday() {
    if (last_period_start_days_ == 0) return false;

    int today = GetTodayDays();

    // Predicted next period: last_period_start + cycle_length
    int next_period_days = last_period_start_days_ + cycle_length_;

    // Also check the cycle after that
    int next_next_period_days = next_period_days + cycle_length_;

    return (today == next_period_days || today == next_next_period_days);
}

int MenstrualReminder::DaysUntilNextPeriod() {
    if (last_period_start_days_ == 0) return -1;

    int today = GetTodayDays();
    int next_period_days = last_period_start_days_ + cycle_length_;

    // If next period is in the past, calculate the one after
    while (next_period_days <= today) {
        next_period_days += cycle_length_;
    }

    return next_period_days - today;
}

std::string MenstrualReminder::GetNextPeriodDateStr() {
    int days_until = DaysUntilNextPeriod();
    if (days_until < 0) return "--";
    return DaysToDateStr(GetTodayDays() + days_until);
}

std::string MenstrualReminder::GetLastPeriodDateStr() {
    if (last_period_start_days_ == 0) return "--";
    return DaysToDateStr(last_period_start_days_);
}

bool MenstrualReminder::ReminderAlreadyShownToday() {
    int today = GetTodayDays();
    return (last_reminder_day_ == today);
}

bool MenstrualReminder::CheckAndRemind() {
    if (!initialized_) return false;

    // Only remind once per day
    if (ReminderAlreadyShownToday()) return false;

    if (!ShouldRemindToday()) return false;

    // Mark reminder as shown
    last_reminder_day_ = GetTodayDays();
    SaveSettings();

    // Trigger alert
    auto& app = Application::GetInstance();
    app.Alert(Lang::Strings::MENSTRUAL_REMINDER,
              Lang::Strings::MENSTRUAL_REMINDER_MSG,
              "", Lang::Sounds::OGG_VIBRATION);

    ESP_LOGI(TAG, "Reminder triggered for predicted period today");
    return true;
}
