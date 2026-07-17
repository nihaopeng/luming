#ifndef MENSTRUAL_DISPLAY_HELPER_H
#define MENSTRUAL_DISPLAY_HELPER_H

#include <lvgl.h>

class MenstrualReminder;

/**
 * Helper class to create menstrual reminder UI elements using LVGL.
 * All UI text uses Lang::Strings::* for i18n.
 * Fonts inherit from the page object (set by caller in ShowMenstrualPage).
 */
class MenstrualDisplayHelper {
public:
    /**
     * Create a menstrual tracking page as a child of parent.
     * @param parent  Parent LVGL object (typically the screen or container)
     * @param reminder Reference to the MenstrualReminder singleton
     * @return The page object (hidden by default)
     */
    static lv_obj_t* CreateMenstrualPage(lv_obj_t* parent, MenstrualReminder* reminder);

    /**
     * Refresh the contents of an already-created menstrual page.
     */
    static void RefreshMenstrualPage(lv_obj_t* page, MenstrualReminder* reminder);

private:
    // "Period Started Today" button — always resets start to today
    static void OnStartButtonClicked(lv_event_t* e);

    // "Period Ended Today" button — records end date
    static void OnEndButtonClicked(lv_event_t* e);

    // ---- deprecated / stubs (keep ABI compatible) ----
    static void OnConfirmButtonClicked(lv_event_t* e) {}
    static void OnCycleAdjustClicked(lv_event_t* e) {}
    static void OnPeriodAdjustClicked(lv_event_t* e) {}
};

#endif // MENSTRUAL_DISPLAY_HELPER_H
