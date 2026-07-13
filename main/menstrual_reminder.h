#ifndef MENSTRUAL_REMINDER_H
#define MENSTRUAL_REMINDER_H

#include <string>
#include <vector>
#include <cstdint>

class MenstrualReminder {
public:
    static MenstrualReminder& GetInstance() {
        static MenstrualReminder instance;
        return instance;
    }

    MenstrualReminder(const MenstrualReminder&) = delete;
    MenstrualReminder& operator=(const MenstrualReminder&) = delete;

    /**
     * Initialize the reminder module, loading settings and history from NVS
     */
    void Initialize();

    /**
     * Mark today as the start of a period
     */
    void MarkTodayAsPeriodStart();

    /**
     * Check if today is a period start day (user already confirmed)
     */
    bool IsTodayMarked() const;

    /**
     * Set/Get menstrual cycle length (default 28 days)
     */
    void SetCycleLength(int days);
    int GetCycleLength() const { return cycle_length_; }

    /**
     * Set/Get period duration (default 5 days)
     */
    void SetPeriodLength(int days);
    int GetPeriodLength() const { return period_length_; }

    /**
     * Check if today is within an active period
     */
    bool IsPeriodDay();

    /**
     * Check if today is the predicted next period start day (for reminders)
     */
    bool ShouldRemindToday();

    /**
     * Get days until the next predicted period
     */
    int DaysUntilNextPeriod();

    /**
     * Get the predicted next period date as a formatted string
     */
    std::string GetNextPeriodDateStr();

    /**
     * Called every clock tick (1Hz) to check if a reminder should be triggered.
     * Returns true if a reminder was triggered this call.
     */
    bool CheckAndRemind();

    /**
     * Get the last period start date as a formatted string
     */
    std::string GetLastPeriodDateStr();

    /**
     * Check if today's reminder has already been shown
     */
    bool ReminderAlreadyShownToday();

private:
    MenstrualReminder();
    ~MenstrualReminder();

    void LoadSettings();
    void SaveSettings();
    void LoadHistory();
    void SaveHistory();

    // Get current date as days since epoch (for easy comparison)
    int GetTodayDays() const;
    // Convert days-since-epoch to YYYY-MM-DD string
    std::string DaysToDateStr(int days) const;

    int cycle_length_ = 28;       // Default cycle length in days
    int period_length_ = 5;       // Default period duration in days
    int last_period_start_days_ = 0;  // Days since epoch of last period start
    std::vector<int> period_history_; // History of period start dates (days since epoch)
    int last_reminder_day_ = 0;   // Last day a reminder was shown (to avoid duplicates)
    bool initialized_ = false;
};

#endif // MENSTRUAL_REMINDER_H
