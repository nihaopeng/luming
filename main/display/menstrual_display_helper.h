#ifndef MENSTRUAL_DISPLAY_HELPER_H
#define MENSTRUAL_DISPLAY_HELPER_H

#include <lvgl.h>

class MenstrualReminder;

/**
 * Helper class to create menstrual reminder UI elements using LVGL.
 * All UI text uses Lang::Strings::* for i18n.
 * All fonts reuse existing BUILTIN_TEXT_FONT / BUILTIN_ICON_FONT — no new fonts.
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
    // Internal callback for period-start confirm button
    static void OnConfirmButtonClicked(lv_event_t* e);

    // Internal callback for cycle +/- buttons
    static void OnCycleAdjustClicked(lv_event_t* e);

    // Internal callback for period +/- buttons
    static void OnPeriodAdjustClicked(lv_event_t* e);
};

#endif // MENSTRUAL_DISPLAY_HELPER_H
