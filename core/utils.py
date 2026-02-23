"""
Utility functions for Digital Companion.

This module provides common utility functions used throughout the project.
"""

import hashlib
import json
import os
import random
import re
import string
import time
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, TypeVar, Union
from uuid import UUID, uuid4

import yaml
from pydantic import BaseModel

from .base_types import BaseModel as CompanionBaseModel
from .logging import get_logger_instance

T = TypeVar('T')
U = TypeVar('U', bound=BaseModel)


class FileFormat(str, Enum):
    """Supported file formats."""
    JSON = "json"
    YAML = "yaml"
    YML = "yml"
    TXT = "txt"


class ValidationError(Exception):
    """Custom validation error."""
    pass


def generate_id() -> str:
    """
    Generate a unique ID.
    
    Returns:
        Unique ID string
    """
    return str(uuid4())


def generate_short_id(length: int = 8) -> str:
    """
    Generate a short unique ID.
    
    Args:
        length: Length of ID (default: 8)
        
    Returns:
        Short unique ID string
    """
    chars = string.ascii_letters + string.digits
    return ''.join(random.choice(chars) for _ in range(length))


def hash_string(data: str, algorithm: str = "sha256") -> str:
    """
    Hash a string using specified algorithm.
    
    Args:
        data: String to hash
        algorithm: Hash algorithm (default: sha256)
        
    Returns:
        Hashed string
    """
    hash_obj = hashlib.new(algorithm)
    hash_obj.update(data.encode('utf-8'))
    return hash_obj.hexdigest()


def hash_file(file_path: Union[str, Path], algorithm: str = "sha256") -> str:
    """
    Hash a file using specified algorithm.
    
    Args:
        file_path: Path to file
        algorithm: Hash algorithm (default: sha256)
        
    Returns:
        Hashed file content
    """
    file_path = Path(file_path)
    hash_obj = hashlib.new(algorithm)
    
    with open(file_path, 'rb') as f:
        # Read file in chunks to handle large files
        for chunk in iter(lambda: f.read(4096), b''):
            hash_obj.update(chunk)
    
    return hash_obj.hexdigest()


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename by removing invalid characters.
    
    Args:
        filename: Original filename
        
    Returns:
        Sanitized filename
    """
    # Remove invalid characters
    sanitized = re.sub(r'[<>:"/\\|?*]', '_', filename)
    
    # Remove leading/trailing spaces and dots
    sanitized = sanitized.strip('. ')
    
    # Limit length
    if len(sanitized) > 255:
        name, ext = os.path.splitext(sanitized)
        sanitized = name[:255 - len(ext)] + ext
    
    return sanitized


def ensure_directory(directory: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if it doesn't.
    
    Args:
        directory: Directory path
        
    Returns:
        Path object for directory
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def read_file(file_path: Union[str, Path], encoding: str = 'utf-8') -> str:
    """
    Read text file.
    
    Args:
        file_path: Path to file
        encoding: File encoding (default: utf-8)
        
    Returns:
        File content
    """
    file_path = Path(file_path)
    with open(file_path, 'r', encoding=encoding) as f:
        return f.read()


def write_file(
    file_path: Union[str, Path],
    content: str,
    encoding: str = 'utf-8',
    ensure_dir: bool = True,
) -> None:
    """
    Write text file.
    
    Args:
        file_path: Path to file
        content: Content to write
        encoding: File encoding (default: utf-8)
        ensure_dir: Create directory if it doesn't exist (default: True)
    """
    file_path = Path(file_path)
    
    if ensure_dir:
        ensure_directory(file_path.parent)
    
    with open(file_path, 'w', encoding=encoding) as f:
        f.write(content)


def read_json(file_path: Union[str, Path]) -> Any:
    """
    Read JSON file.
    
    Args:
        file_path: Path to JSON file
        
    Returns:
        Parsed JSON data
    """
    content = read_file(file_path)
    return json.loads(content)


def write_json(
    file_path: Union[str, Path],
    data: Any,
    indent: int = 2,
    ensure_dir: bool = True,
) -> None:
    """
    Write JSON file.
    
    Args:
        file_path: Path to JSON file
        data: Data to write
        indent: JSON indentation (default: 2)
        ensure_dir: Create directory if it doesn't exist (default: True)
    """
    content = json.dumps(data, indent=indent, ensure_ascii=False)
    write_file(file_path, content, ensure_dir=ensure_dir)


def read_yaml(file_path: Union[str, Path]) -> Any:
    """
    Read YAML file.
    
    Args:
        file_path: Path to YAML file
        
    Returns:
        Parsed YAML data
    """
    file_path = Path(file_path)
    with open(file_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def write_yaml(
    file_path: Union[str, Path],
    data: Any,
    ensure_dir: bool = True,
) -> None:
    """
    Write YAML file.
    
    Args:
        file_path: Path to YAML file
        data: Data to write
        ensure_dir: Create directory if it doesn't exist (default: True)
    """
    file_path = Path(file_path)
    
    if ensure_dir:
        ensure_directory(file_path.parent)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)


def detect_file_format(file_path: Union[str, Path]) -> FileFormat:
    """
    Detect file format from extension.
    
    Args:
        file_path: Path to file
        
    Returns:
        Detected file format
    """
    file_path = Path(file_path)
    ext = file_path.suffix.lower()
    
    if ext in ['.json']:
        return FileFormat.JSON
    elif ext in ['.yaml', '.yml']:
        return FileFormat.YAML
    else:
        return FileFormat.TXT


def load_file(
    file_path: Union[str, Path],
    format: Optional[FileFormat] = None,
) -> Any:
    """
    Load file in appropriate format.
    
    Args:
        file_path: Path to file
        format: File format (auto-detected if None)
        
    Returns:
        Loaded data
    """
    file_path = Path(file_path)
    
    if format is None:
        format = detect_file_format(file_path)
    
    if format == FileFormat.JSON:
        return read_json(file_path)
    elif format in [FileFormat.YAML, FileFormat.YML]:
        return read_yaml(file_path)
    else:
        return read_file(file_path)


def save_file(
    file_path: Union[str, Path],
    data: Any,
    format: Optional[FileFormat] = None,
    ensure_dir: bool = True,
) -> None:
    """
    Save file in appropriate format.
    
    Args:
        file_path: Path to file
        data: Data to save
        format: File format (auto-detected if None)
        ensure_dir: Create directory if it doesn't exist (default: True)
    """
    file_path = Path(file_path)
    
    if format is None:
        format = detect_file_format(file_path)
    
    if format == FileFormat.JSON:
        write_json(file_path, data, ensure_dir=ensure_dir)
    elif format in [FileFormat.YAML, FileFormat.YML]:
        write_yaml(file_path, data, ensure_dir=ensure_dir)
    else:
        if not isinstance(data, str):
            data = str(data)
        write_file(file_path, data, ensure_dir=ensure_dir)


def parse_datetime(datetime_str: str) -> datetime:
    """
    Parse datetime string with multiple format support.
    
    Args:
        datetime_str: Datetime string
        
    Returns:
        Parsed datetime
        
    Raises:
        ValueError: If datetime cannot be parsed
    """
    formats = [
        "%Y-%m-%dT%H:%M:%S",  # ISO format without microseconds
        "%Y-%m-%dT%H:%M:%S.%f",  # ISO format with microseconds
        "%Y-%m-%d %H:%M:%S",  # SQL format
        "%Y-%m-%d",  # Date only
        "%H:%M:%S",  # Time only
    ]
    
    for fmt in formats:
        try:
            return datetime.strptime(datetime_str, fmt)
        except ValueError:
            continue
    
    raise ValueError(f"Cannot parse datetime: {datetime_str}")


def format_datetime(dt: datetime, format: str = "iso") -> str:
    """
    Format datetime.
    
    Args:
        dt: Datetime to format
        format: Format style: "iso", "human", or custom format string
        
    Returns:
        Formatted datetime string
    """
    if format == "iso":
        return dt.isoformat()
    elif format == "human":
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    else:
        return dt.strftime(format)


def timeit(func: Callable) -> Callable:
    """
    Decorator to measure function execution time.
    
    Args:
        func: Function to decorate
        
    Returns:
        Decorated function
    """
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        
        logger = get_logger_instance()
        logger.debug(
            f"Function {func.__name__} executed in {end_time - start_time:.4f} seconds",
            function=func.__name__,
            execution_time=end_time - start_time,
        )
        
        return result
    
    return wrapper


def retry(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: Tuple[Type[Exception], ...] = (Exception,),
) -> Callable:
    """
    Decorator to retry function on exception.
    
    Args:
        max_attempts: Maximum number of attempts (default: 3)
        delay: Initial delay between attempts in seconds (default: 1.0)
        backoff: Backoff multiplier (default: 2.0)
        exceptions: Exceptions to catch (default: all exceptions)
        
    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            current_delay = delay
            last_exception = None
            
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    
                    if attempt == max_attempts:
                        break
                    
                    logger = get_logger_instance()
                    logger.warning(
                        f"Attempt {attempt} failed for {func.__name__}, "
                        f"retrying in {current_delay:.2f} seconds",
                        function=func.__name__,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        delay=current_delay,
                        error=str(e),
                    )
                    
                    time.sleep(current_delay)
                    current_delay *= backoff
            
            # If we get here, all attempts failed
            raise last_exception
        
        return wrapper
    
    return decorator


def validate_email(email: str) -> bool:
    """
    Validate email address.
    
    Args:
        email: Email address to validate
        
    Returns:
        True if email is valid
    """
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))


def validate_url(url: str) -> bool:
    """
    Validate URL.
    
    Args:
        url: URL to validate
        
    Returns:
        True if URL is valid
    """
    pattern = r'^https?://[^\s/$.?#].[^\s]*$'
    return bool(re.match(pattern, url))


def truncate_text(text: str, max_length: int, ellipsis: str = "...") -> str:
    """
    Truncate text to maximum length.
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        ellipsis: Ellipsis string (default: "...")
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    
    return text[:max_length - len(ellipsis)] + ellipsis


def chunk_list(lst: List[T], chunk_size: int) -> List[List[T]]:
    """
    Split list into chunks.
    
    Args:
        lst: List to chunk
        chunk_size: Size of each chunk
        
    Returns:
        List of chunks
    """
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def flatten_list(lst: List[List[T]]) -> List[T]:
    """
    Flatten list of lists.
    
    Args:
        lst: List of lists
        
    Returns:
        Flattened list
    """
    return [item for sublist in lst for item in sublist]


def deep_merge(dict1: Dict, dict2: Dict) -> Dict:
    """
    Deep merge two dictionaries.
    
    Args:
        dict1: First dictionary
        dict2: Second dictionary (takes precedence)
        
    Returns:
        Merged dictionary
    """
    result = dict1.copy()
    
    for key, value in dict2.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    
    return result


def filter_dict(dict_obj: Dict, keys: List[str]) -> Dict:
    """
    Filter dictionary to include only specified keys.
    
    Args:
        dict_obj: Dictionary to filter
        keys: Keys to include
        
    Returns:
        Filtered dictionary
    """
    return {k: v for k, v in dict_obj.items() if k in keys}


def exclude_dict(dict_obj: Dict, keys: List[str]) -> Dict:
    """
    Filter dictionary to exclude specified keys.
    
    Args:
        dict_obj: Dictionary to filter
        keys: Keys to exclude
        
    Returns:
        Filtered dictionary
    """
    return {k: v for k, v in dict_obj.items() if k not in keys}


def model_to_dict(model: BaseModel, exclude_none: bool = False) -> Dict:
    """
    Convert Pydantic model to dictionary.
    
    Args:
        model: Pydantic model
        exclude_none: Exclude None values (default: False)
        
    Returns:
        Dictionary representation
    """
    return model.dict(exclude_none=exclude_none)


def dict_to_model(data: Dict, model_class: Type[U]) -> U:
    """
    Convert dictionary to Pydantic model.
    
    Args:
        data: Dictionary data
        model_class: Pydantic model class
        
    Returns:
        Pydantic model instance
    """
    return model_class(**data)


def validate_model(data: Dict, model_class: Type[U]) -> Tuple[bool, Optional[str]]:
    """
    Validate data against Pydantic model.
    
    Args:
        data: Data to validate
        model_class: Pydantic model class
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    try:
        model_class(**data)
        return True, None
    except Exception as e:
        return False, str(e)


def get_size(obj: Any) -> int:
    """
    Get approximate size of object in bytes.
    
    Args:
        obj: Object to measure
        
    Returns:
        Size in bytes
    """
    import sys
    return sys.getsizeof(obj)


def humanize_size(size_bytes: int) -> str:
    """
    Convert size in bytes to human-readable format.
    
    Args:
        size_bytes: Size in bytes
        
    Returns:
        Human-readable size string
    """
    if size_bytes == 0:
        return "0B"
    
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    i = 0
    
    while size_bytes >= 1024 and i < len(units) - 1:
        size_bytes /= 1024.0
        i += 1
    
    return f"{size_bytes:.2f} {units[i]}"


def humanize_time(seconds: float) -> str:
    """
    Convert time in seconds to human-readable format.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Human-readable time string
    """
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    
    intervals = [
        ("years", 31536000),
        ("months", 2592000),
        ("weeks", 604800),
        ("days", 86400),
        ("hours", 3600),
        ("minutes", 60),
        ("seconds", 1),
    ]
    
    result = []
    for name, count in intervals:
        value = seconds // count
        if value:
            seconds -= value * count
            result.append(f"{int(value)} {name}")
    
    return ", ".join(result[:2]) if result else "0 seconds"


def safe_get(dict_obj: Dict, *keys, default: Any = None) -> Any:
    """
    Safely get nested dictionary value.
    
    Args:
        dict_obj: Dictionary
        *keys: Keys to traverse
        default: Default value if key not found
        
    Returns:
        Value or default
    """
    current = dict_obj
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current


def safe_set(dict_obj: Dict, *keys, value: Any) -> None:
    """
    Safely set nested dictionary value.
    
    Args:
        dict_obj: Dictionary
        *keys: Keys to traverse
        value: Value to set
    """
    current = dict_obj
    for key in keys[:-1]:
        if key not in current or not isinstance(current[key], dict):
            current[key] = {}
        current = current[key]
    current[keys[-1]] = value


def is_valid_uuid(uuid_str: str) -> bool:
    """
    Check if string is valid UUID.
    
    Args:
        uuid_str: String to check
        
    Returns:
        True if valid UUID
    """
    try:
        UUID(uuid_str)
        return True
    except ValueError:
        return False


def get_timestamp() -> str:
    """
    Get current timestamp in ISO format.
    
    Returns:
        Current timestamp
    """
    return datetime.now().isoformat()


def get_timestamp_ms() -> int:
    """
    Get current timestamp in milliseconds.
    
    Returns:
        Current timestamp in milliseconds
    """
    return int(time.time() * 1000)


def create_backup(file_path: Union[str, Path], max_backups: int = 5) -> Optional[Path]:
    """
    Create backup of file.
    
    Args:
        file_path: Path to file
        max_backups: Maximum number of backups to keep
        
    Returns:
        Path to backup file or None if backup not created
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        return None
    
    # Create backup filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = file_path.parent / f"{file_path.stem}_{timestamp}{file_path.suffix}"
    
    # Copy file
    import shutil
    shutil.copy2(file_path, backup_path)
    
    # Clean up old backups
    backup_pattern = f"{file_path.stem}_*{file_path.suffix}"
    backups = sorted(file_path.parent.glob(backup_pattern))
    
    if len(backups) > max_backups:
        for old_backup in backups[:-max_backups]:
            old_backup.unlink()
    
    return backup_path