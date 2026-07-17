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

    void Initialize();

    /** Record today as period start — always overwrites (anti-mistouch:
     *  user can re-click to reset). Resets period_end to 0. */
    void MarkTodayAsPeriodStart();

    /** Record today as period end — completes the current period.
     *  Safe to call multiple times (last call wins). */
    void MarkTodayAsPeriodEnd();

    /** Check if a period is currently active (started, not yet ended) */
    bool IsPeriodActive() const;

    /** Auto-calculated average cycle length from history (default 28) */
    int GetCycleLength() const;

    /** Period duration: if end is recorded → end-start+1, else fixed 5 */
    int GetPeriodLength() const;

    bool IsPeriodDay() const;
    bool ShouldRemindToday() const;
    int DaysUntilNextPeriod() const;
    std::string GetNextPeriodDateStr() const;
    bool CheckAndRemind();

    /** Return last period range: "YYYY-MM-DD ~ YYYY-MM-DD" if complete,
     *  otherwise just the start date, or "--" if never recorded. */
    std::string GetLastPeriodDateStr() const;

    bool ReminderAlreadyShownToday() const;

    /** Return JSON string for MCP tool: last, next, cycle, count */
    std::string GetStatusJson();

private:
    MenstrualReminder();
    ~MenstrualReminder();

    void LoadSettings();
    void SaveSettings();
    void LoadHistory();
    void SaveHistory();

    int GetTodayDays() const;
    std::string DaysToDateStr(int days) const;
    int CalcCycleLength() const;

    int last_period_start_days_ = 0;
    int period_end_days_ = 0;         // 0 = period not yet ended
    std::vector<int> period_history_; // start dates (newest first)
    int last_reminder_day_ = 0;
    bool initialized_ = false;
};

#endif
