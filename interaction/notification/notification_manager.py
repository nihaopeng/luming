"""
System notification manager for Digital Companion.

This module provides cross-platform system notifications
for Linux (wall) and Windows systems.
"""

import logging
import platform
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class NotificationType(str, Enum):
    """Notification type enumeration."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    SUCCESS = "success"


@dataclass
class Notification:
    """A system notification."""
    
    title: str
    message: str
    notification_type: NotificationType = NotificationType.INFO
    timeout: int = 5000  # milliseconds
    urgency: str = "normal"  # low, normal, critical
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert notification to dictionary."""
        result = {
            "title": self.title,
            "message": self.message,
            "type": self.notification_type.value,
            "timeout": self.timeout,
            "urgency": self.urgency,
        }
        
        if self.metadata:
            result["metadata"] = self.metadata
        
        return result


class BaseNotifier(ABC):
    """Abstract base class for system notifiers."""
    
    @abstractmethod
    def send(self, notification: Notification) -> bool:
        """Send a system notification.
        
        Args:
            notification: Notification to send
            
        Returns:
            True if successful, False otherwise
        """
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if the notifier is available on the current system.
        
        Returns:
            True if available, False otherwise
        """
        pass
    
    def get_name(self) -> str:
        """Get the name of the notifier.
        
        Returns:
            Notifier name
        """
        return self.__class__.__name__


class LinuxWallNotifier(BaseNotifier):
    """Linux wall command notifier."""
    
    def send(self, notification: Notification) -> bool:
        """Send notification using Linux wall command.
        
        Args:
            notification: Notification to send
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Format message for wall command
            message = f"{notification.title}\n{notification.message}"
            
            # Use wall command to broadcast to all users
            result = subprocess.run(
                ["wall", message],
                capture_output=True,
                text=True,
                timeout=5,
            )
            
            if result.returncode == 0:
                logger.debug(f"Wall notification sent: {notification.title}")
                return True
            else:
                logger.warning(f"Wall command failed: {result.stderr}")
                return False
                
        except FileNotFoundError:
            logger.warning("wall command not found")
            return False
        except subprocess.TimeoutExpired:
            logger.warning("wall command timed out")
            return False
        except Exception as e:
            logger.error(f"Failed to send wall notification: {e}")
            return False
    
    def is_available(self) -> bool:
        """Check if wall command is available.
        
        Returns:
            True if available, False otherwise
        """
        try:
            # Check if we're on Linux
            if platform.system() != "Linux":
                return False
            
            # Check if wall command exists
            result = subprocess.run(
                ["which", "wall"],
                capture_output=True,
                text=True,
            )
            
            return result.returncode == 0
            
        except Exception:
            return False


class WindowsNotifier(BaseNotifier):
    """Windows system notifier."""
    
    def send(self, notification: Notification) -> bool:
        """Send notification on Windows.
        
        Args:
            notification: Notification to send
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Try to use win10toast if available
            try:
                from win10toast import ToastNotifier
                
                toaster = ToastNotifier()
                
                # Map notification type to duration
                duration = notification.timeout // 1000  # Convert to seconds
                
                toaster.show_toast(
                    title=notification.title,
                    msg=notification.message,
                    duration=duration,
                    threaded=True,
                )
                
                logger.debug(f"Windows notification sent: {notification.title}")
                return True
                
            except ImportError:
                logger.warning("win10toast not installed, trying alternative methods")
                
                # Try using ctypes for simple message box
                import ctypes
                
                # Map notification type to message box icon
                icon_map = {
                    NotificationType.INFO: 0x40,  # MB_ICONINFORMATION
                    NotificationType.WARNING: 0x30,  # MB_ICONWARNING
                    NotificationType.ERROR: 0x10,  # MB_ICONERROR
                    NotificationType.SUCCESS: 0x40,  # MB_ICONINFORMATION
                }
                
                icon = icon_map.get(notification.notification_type, 0x40)
                
                ctypes.windll.user32.MessageBoxW(
                    0,
                    notification.message,
                    notification.title,
                    icon,
                )
                
                logger.debug(f"Windows message box sent: {notification.title}")
                return True
                
        except Exception as e:
            logger.error(f"Failed to send Windows notification: {e}")
            return False
    
    def is_available(self) -> bool:
        """Check if Windows notifier is available.
        
        Returns:
            True if available, False otherwise
        """
        try:
            # Check if we're on Windows
            if platform.system() != "Windows":
                return False
            
            # Check if we can import win10toast or use ctypes
            try:
                import win10toast  # noqa: F401
                return True
            except ImportError:
                # Check if ctypes is available
                import ctypes  # noqa: F401
                return True
                
        except Exception:
            return False


class ConsoleNotifier(BaseNotifier):
    """Fallback console notifier."""
    
    def send(self, notification: Notification) -> bool:
        """Print notification to console.
        
        Args:
            notification: Notification to send
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Format console output
            type_symbol = {
                NotificationType.INFO: "ℹ️",
                NotificationType.WARNING: "⚠️",
                NotificationType.ERROR: "❌",
                NotificationType.SUCCESS: "✅",
            }.get(notification.notification_type, "ℹ️")
            
            print(f"\n{type_symbol} {notification.title}")
            print(f"   {notification.message}")
            print()
            
            logger.debug(f"Console notification sent: {notification.title}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to send console notification: {e}")
            return False
    
    def is_available(self) -> bool:
        """Console notifier is always available.
        
        Returns:
            True
        """
        return True


class NotificationManager:
    """Manager for system notifications."""
    
    def __init__(self):
        """Initialize the notification manager."""
        self.notifiers: List[BaseNotifier] = []
        self._initialize_notifiers()
    
    def _initialize_notifiers(self):
        """Initialize available notifiers."""
        # Try platform-specific notifiers first
        system = platform.system()
        
        if system == "Linux":
            wall_notifier = LinuxWallNotifier()
            if wall_notifier.is_available():
                self.notifiers.append(wall_notifier)
                logger.info("Linux wall notifier initialized")
        
        elif system == "Windows":
            windows_notifier = WindowsNotifier()
            if windows_notifier.is_available():
                self.notifiers.append(windows_notifier)
                logger.info("Windows notifier initialized")
        
        # Always add console notifier as fallback
        console_notifier = ConsoleNotifier()
        self.notifiers.append(console_notifier)
        logger.info("Console notifier initialized")
        
        logger.info(f"Initialized {len(self.notifiers)} notifier(s)")
    
    def send(self, notification: Notification) -> bool:
        """Send a notification using available notifiers.
        
        Args:
            notification: Notification to send
            
        Returns:
            True if at least one notifier succeeded, False otherwise
        """
        if not self.notifiers:
            logger.warning("No notifiers available")
            return False
        
        success = False
        
        # Try each notifier until one succeeds
        for notifier in self.notifiers:
            try:
                if notifier.send(notification):
                    success = True
                    logger.debug(f"Notification sent successfully by {notifier.get_name()}")
                    break  # Stop after first successful notifier
                else:
                    logger.debug(f"Notification failed for {notifier.get_name()}")
            except Exception as e:
                logger.error(f"Notifier {notifier.get_name()} failed: {e}")
        
        if not success:
            logger.warning("All notifiers failed to send notification")
        
        return success
    
    def send_simple(
        self,
        title: str,
        message: str,
        notification_type: NotificationType = NotificationType.INFO,
        **kwargs
    ) -> bool:
        """Send a simple notification.
        
        Args:
            title: Notification title
            message: Notification message
            notification_type: Type of notification
            **kwargs: Additional notification parameters
            
        Returns:
            True if successful, False otherwise
        """
        notification = Notification(
            title=title,
            message=message,
            notification_type=notification_type,
            **kwargs
        )
        
        return self.send(notification)
    
    def send_info(self, title: str, message: str, **kwargs) -> bool:
        """Send an info notification.
        
        Args:
            title: Notification title
            message: Notification message
            **kwargs: Additional notification parameters
            
        Returns:
            True if successful, False otherwise
        """
        return self.send_simple(
            title=title,
            message=message,
            notification_type=NotificationType.INFO,
            **kwargs
        )
    
    def send_warning(self, title: str, message: str, **kwargs) -> bool:
        """Send a warning notification.
        
        Args:
            title: Notification title
            message: Notification message
            **kwargs: Additional notification parameters
            
        Returns:
            True if successful, False otherwise
        """
        return self.send_simple(
            title=title,
            message=message,
            notification_type=NotificationType.WARNING,
            **kwargs
        )
    
    def send_error(self, title: str, message: str, **kwargs) -> bool:
        """Send an error notification.
        
        Args:
            title: Notification title
            message: Notification message
            **kwargs: Additional notification parameters
            
        Returns:
            True if successful, False otherwise
        """
        return self.send_simple(
            title=title,
            message=message,
            notification_type=NotificationType.ERROR,
            **kwargs
        )
    
    def send_success(self, title: str, message: str, **kwargs) -> bool:
        """Send a success notification.
        
        Args:
            title: Notification title
            message: Notification message
            **kwargs: Additional notification parameters
            
        Returns:
            True if successful, False otherwise
        """
        return self.send_simple(
            title=title,
            message=message,
            notification_type=NotificationType.SUCCESS,
            **kwargs
        )
    
    def list_notifiers(self) -> List[Dict[str, Any]]:
        """List all available notifiers.
        
        Returns:
            List of notifier information dictionaries
        """
        return [
            {
                "name": notifier.get_name(),
                "available": notifier.is_available(),
            }
            for notifier in self.notifiers
        ]


# Global notification manager instance
_default_notification_manager: Optional[NotificationManager] = None


def get_notification_manager() -> NotificationManager:
    """Get the global notification manager instance.
    
    Returns:
        NotificationManager instance
    """
    global _default_notification_manager
    if _default_notification_manager is None:
        _default_notification_manager = NotificationManager()
    return _default_notification_manager


def send_notification(
    title: str,
    message: str,
    notification_type: NotificationType = NotificationType.INFO,
    **kwargs
) -> bool:
    """Send a notification using the global notification manager.
    
    Args:
        title: Notification title
        message: Notification message
        notification_type: Type of notification
        **kwargs: Additional notification parameters
        
    Returns:
        True if successful, False otherwise
    """
    manager = get_notification_manager()
    return manager.send_simple(title, message, notification_type, **kwargs)


def send_info_notification(title: str, message: str, **kwargs) -> bool:
    """Send an info notification.
    
    Args:
        title: Notification title
        message: Notification message
        **kwargs: Additional notification parameters
        
    Returns:
        True if successful, False otherwise
    """
    return send_notification(title, message, NotificationType.INFO, **kwargs)


def send_warning_notification(title: str, message: str, **kwargs) -> bool:
    """Send a warning notification.
    
    Args:
        title: Notification title
        message: Notification message
        **kwargs: Additional notification parameters
        
    Returns:
        True if successful, False otherwise
    """
    return send_notification(title, message, NotificationType.WARNING, **kwargs)


def send_error_notification(title: str, message: str, **kwargs) -> bool:
    """Send an error notification.
    
    Args:
        title: Notification title
        message: Notification message
        **kwargs: Additional notification parameters
        
    Returns:
        True if successful, False otherwise
    """
    return send_notification(title, message, NotificationType.ERROR, **kwargs)


def send_success_notification(title: str, message: str, **kwargs) -> bool:
    """Send a success notification.
    
    Args:
        title: Notification title
        message: Notification message
        **kwargs: Additional notification parameters
        
    Returns:
        True if successful, False otherwise
    """
    return send_notification(title, message, NotificationType.SUCCESS, **kwargs)