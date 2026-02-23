"""
System notifications for Digital Companion.

This package provides cross-platform system notifications
for Linux (wall) and Windows systems.
"""

__version__ = "1.0.0"
__all__ = [
    "NotificationType",
    "Notification",
    "NotificationManager",
    "LinuxWallNotifier",
    "WindowsNotifier",
    "get_notification_manager",
]