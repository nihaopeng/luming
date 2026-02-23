"""
Tests for core utility functions.
"""

import tempfile
import pytest
import time
from pathlib import Path
from datetime import datetime
from uuid import UUID, uuid4

from core.utils import (
    generate_id,
    generate_short_id,
    hash_string,
    hash_file,
    sanitize_filename,
    ensure_directory,
    read_file,
    write_file,
    read_json,
    write_json,
    read_yaml,
    write_yaml,
    detect_file_format,
    FileFormat,
    parse_datetime,
    format_datetime,
    timeit,
    retry,
    validate_email,
    validate_url,
    truncate_text,
    chunk_list,
    flatten_list,
    deep_merge,
    filter_dict,
    exclude_dict,
    model_to_dict,
    dict_to_model,
    validate_model,
    humanize_size,
    humanize_time,
    safe_get,
    safe_set,
    is_valid_uuid,
    get_timestamp,
    get_timestamp_ms,
    create_backup,
)
from core.base_types import Message, MessageRole


class TestIdGeneration:
    """Test ID generation functions."""
    
    def test_generate_id(self):
        """Test generate_id function."""
        id1 = generate_id()
        id2 = generate_id()
        
        # Should be unique
        assert id1 != id2
        
        # Should be valid UUID
        assert is_valid_uuid(id1)
        assert is_valid_uuid(id2)
    
    def test_generate_short_id(self):
        """Test generate_short_id function."""
        # Test default length
        id1 = generate_short_id()
        assert len(id1) == 8
        
        # Test custom length
        id2 = generate_short_id(12)
        assert len(id2) == 12
        
        # Should contain only alphanumeric characters
        assert id1.isalnum()
        assert id2.isalnum()


class TestHashing:
    """Test hashing functions."""
    
    def test_hash_string(self):
        """Test hash_string function."""
        data = "test data"
        
        # Test SHA256 (default)
        hash1 = hash_string(data)
        hash2 = hash_string(data)
        
        assert hash1 == hash2
        assert len(hash1) == 64  # SHA256 produces 64-character hex string
        
        # Test MD5
        hash_md5 = hash_string(data, "md5")
        assert len(hash_md5) == 32  # MD5 produces 32-character hex string
    
    def test_hash_file(self):
        """Test hash_file function."""
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
            f.write("test file content")
            temp_file = f.name
        
        try:
            # Test file hashing
            hash1 = hash_file(temp_file)
            hash2 = hash_file(temp_file)
            
            assert hash1 == hash2
            assert len(hash1) == 64  # SHA256 produces 64-character hex string
        finally:
            Path(temp_file).unlink()


class TestFileOperations:
    """Test file operation functions."""
    
    def test_sanitize_filename(self):
        """Test sanitize_filename function."""
        # Test invalid characters
        assert sanitize_filename('file<name>.txt') == 'file_name_.txt'
        assert sanitize_filename('file:name.txt') == 'file_name.txt'
        assert sanitize_filename('file/name\\txt') == 'file_name_txt'
        
        # Test leading/trailing spaces and dots
        assert sanitize_filename('  file.txt  ') == 'file.txt'
        assert sanitize_filename('..file.txt..') == 'file.txt'
        
        # Test length limit
        long_name = 'a' * 300 + '.txt'
        sanitized = sanitize_filename(long_name)
        assert len(sanitized) <= 255
    
    def test_ensure_directory(self):
        """Test ensure_directory function."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create nested directory
            nested_dir = Path(temp_dir) / "a" / "b" / "c"
            result = ensure_directory(nested_dir)
            
            assert result.exists()
            assert result.is_dir()
            assert result == nested_dir
    
    def test_read_write_file(self):
        """Test read_file and write_file functions."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "test.txt"
            content = "Hello, World!\nThis is a test."
            
            # Write file
            write_file(file_path, content)
            assert file_path.exists()
            
            # Read file
            read_content = read_file(file_path)
            assert read_content == content
    
    def test_read_write_json(self):
        """Test read_json and write_json functions."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "test.json"
            data = {"name": "test", "value": 42, "list": [1, 2, 3]}
            
            # Write JSON
            write_json(file_path, data)
            assert file_path.exists()
            
            # Read JSON
            read_data = read_json(file_path)
            assert read_data == data
    
    def test_read_write_yaml(self):
        """Test read_yaml and write_yaml functions."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "test.yaml"
            data = {"name": "test", "value": 42, "list": [1, 2, 3]}
            
            # Write YAML
            write_yaml(file_path, data)
            assert file_path.exists()
            
            # Read YAML
            read_data = read_yaml(file_path)
            assert read_data == data
    
    def test_detect_file_format(self):
        """Test detect_file_format function."""
        assert detect_file_format("file.json") == FileFormat.JSON
        assert detect_file_format("file.yaml") == FileFormat.YAML
        assert detect_file_format("file.yml") == FileFormat.YAML
        assert detect_file_format("file.txt") == FileFormat.TXT
        assert detect_file_format("file") == FileFormat.TXT


class TestDateTime:
    """Test datetime functions."""
    
    def test_parse_datetime(self):
        """Test parse_datetime function."""
        # Test ISO format
        dt1 = parse_datetime("2024-01-15T14:30:00")
        assert dt1.year == 2024
        assert dt1.month == 1
        assert dt1.day == 15
        assert dt1.hour == 14
        assert dt1.minute == 30
        
        # Test ISO format with microseconds
        dt2 = parse_datetime("2024-01-15T14:30:00.123456")
        assert dt2.microsecond == 123456
        
        # Test SQL format
        dt3 = parse_datetime("2024-01-15 14:30:00")
        assert dt3.year == 2024
        assert dt3.month == 1
        
        # Test date only
        dt4 = parse_datetime("2024-01-15")
        assert dt4.year == 2024
        assert dt4.month == 1
        assert dt4.day == 15
        assert dt4.hour == 0
        assert dt4.minute == 0
        
        # Test invalid format
        with pytest.raises(ValueError):
            parse_datetime("invalid date")
    
    def test_format_datetime(self):
        """Test format_datetime function."""
        dt = datetime(2024, 1, 15, 14, 30, 0)
        
        # Test ISO format
        assert format_datetime(dt, "iso") == "2024-01-15T14:30:00"
        
        # Test human format
        assert format_datetime(dt, "human") == "2024-01-15 14:30:00"
        
        # Test custom format
        assert format_datetime(dt, "%Y/%m/%d") == "2024/01/15"


class TestDecorators:
    """Test decorator functions."""
    
    def test_timeit(self):
        """Test timeit decorator."""
        @timeit
        def slow_function():
            time.sleep(0.1)
            return "done"
        
        result = slow_function()
        assert result == "done"
    
    def test_retry_success(self):
        """Test retry decorator with successful execution."""
        call_count = 0
        
        @retry(max_attempts=3)
        def successful_function():
            nonlocal call_count
            call_count += 1
            return "success"
        
        result = successful_function()
        assert result == "success"
        assert call_count == 1
    
    def test_retry_failure(self):
        """Test retry decorator with failing execution."""
        call_count = 0
        
        @retry(max_attempts=3, delay=0.01)
        def failing_function():
            nonlocal call_count
            call_count += 1
            raise ValueError("test error")
        
        with pytest.raises(ValueError):
            failing_function()
        
        assert call_count == 3
    
    def test_retry_success_after_retry(self):
        """Test retry decorator with success after retry."""
        call_count = 0
        
        @retry(max_attempts=3, delay=0.01)
        def eventually_successful_function():
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise ValueError("temporary error")
            return "success"
        
        result = eventually_successful_function()
        assert result == "success"
        assert call_count == 2


class TestValidation:
    """Test validation functions."""
    
    def test_validate_email(self):
        """Test validate_email function."""
        assert validate_email("test@example.com") is True
        assert validate_email("user.name@domain.co.uk") is True
        assert validate_email("invalid-email") is False
        assert validate_email("@domain.com") is False
        assert validate_email("test@.com") is False
    
    def test_validate_url(self):
        """Test validate_url function."""
        assert validate_url("https://example.com") is True
        assert validate_url("http://example.com/path") is True
        assert validate_url("ftp://example.com") is False  # Only http/https
        assert validate_url("not-a-url") is False
        assert validate_url("http://") is False


class TestTextManipulation:
    """Test text manipulation functions."""
    
    def test_truncate_text(self):
        """Test truncate_text function."""
        text = "This is a long text that needs to be truncated."
        
        # Test truncation
        truncated = truncate_text(text, 20)
        assert len(truncated) == 20
        assert truncated.endswith("...")
        
        # Test no truncation needed
        not_truncated = truncate_text(text, 100)
        assert not_truncated == text
        
        # Test custom ellipsis
        custom = truncate_text(text, 20, ellipsis="***")
        assert custom.endswith("***")
    
    def test_chunk_list(self):
        """Test chunk_list function."""
        lst = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        
        # Test chunk size 3
        chunks = chunk_list(lst, 3)
        assert chunks == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        
        # Test chunk size 4
        chunks = chunk_list(lst, 4)
        assert chunks == [[1, 2, 3, 4], [5, 6, 7, 8], [9]]
        
        # Test empty list
        assert chunk_list([], 3) == []
    
    def test_flatten_list(self):
        """Test flatten_list function."""
        # Test nested lists
        nested = [[1, 2], [3, 4], [5, 6]]
        flattened = flatten_list(nested)
        assert flattened == [1, 2, 3, 4, 5, 6]
        
        # Test empty list
        assert flatten_list([]) == []
        
        # Test list with empty sublists
        assert flatten_list([[], [1], []]) == [1]


class TestDictionaryOperations:
    """Test dictionary operation functions."""
    
    def test_deep_merge(self):
        """Test deep_merge function."""
        dict1 = {"a": 1, "b": {"x": 10, "y": 20}}
        dict2 = {"b": {"y": 30, "z": 40}, "c": 3}
        
        merged = deep_merge(dict1, dict2)
        assert merged == {"a": 1, "b": {"x": 10, "y": 30, "z": 40}, "c": 3}
        
        # Test that original dictionaries are not modified
        assert dict1 == {"a": 1, "b": {"x": 10, "y": 20}}
        assert dict2 == {"b": {"y": 30, "z": 40}, "c": 3}
    
    def test_filter_dict(self):
        """Test filter_dict function."""
        dict_obj = {"a": 1, "b": 2, "c": 3, "d": 4}
        
        filtered = filter_dict(dict_obj, ["a", "c", "e"])
        assert filtered == {"a": 1, "c": 3}
        
        # Test empty keys list
        assert filter_dict(dict_obj, []) == {}
    
    def test_exclude_dict(self):
        """Test exclude_dict function."""
        dict_obj = {"a": 1, "b": 2, "c": 3, "d": 4}
        
        excluded = exclude_dict(dict_obj, ["b", "d", "e"])
        assert excluded == {"a": 1, "c": 3}
        
        # Test empty keys list
        assert exclude_dict(dict_obj, []) == dict_obj
    
    def test_safe_get(self):
        """Test safe_get function."""
        dict_obj = {"a": {"b": {"c": 42}}}
        
        # Test existing nested key
        assert safe_get(dict_obj, "a", "b", "c") == 42
        
        # Test non-existent key
        assert safe_get(dict_obj, "a", "b", "d") is None
        assert safe_get(dict_obj, "a", "b", "d", default=99) == 99
        
        # Test non-dict intermediate value
        assert safe_get(dict_obj, "a", "b", "c", "d") is None
    
    def test_safe_set(self):
        """Test safe_set function."""
        dict_obj = {}
        
        # Set nested value
        safe_set(dict_obj, "a", "b", "c", value=42)
        assert dict_obj == {"a": {"b": {"c": 42}}}
        
        # Overwrite existing value
        safe_set(dict_obj, "a", "b", "c", value=99)
        assert dict_obj == {"a": {"b": {"c": 99}}}
        
        # Create new nested path
        safe_set(dict_obj, "x", "y", "z", value=100)
        assert dict_obj["x"]["y"]["z"] == 100


class TestModelOperations:
    """Test model operation functions."""
    
    def test_model_to_dict(self):
        """Test model_to_dict function."""
        message = Message(
            role=MessageRole.USER,
            content="Hello, world!"
        )
        
        # Convert to dict
        dict_repr = model_to_dict(message)
        
        assert "id" in dict_repr
        assert dict_repr["role"] == "user"
        assert dict_repr["content"] == "Hello, world!"
        assert "timestamp" in dict_repr
        
        # Test exclude_none - Message doesn't allow None for metadata, so use a different approach
        # Create a simple Pydantic model for testing
        from pydantic import BaseModel
        from typing import Optional
        
        class TestModel(BaseModel):
            name: str
            value: Optional[int] = None
            metadata: Optional[dict] = None
        
        test_model = TestModel(name="test", value=None, metadata=None)
        dict_exclude_none = model_to_dict(test_model, exclude_none=True)
        assert "value" not in dict_exclude_none
        assert "metadata" not in dict_exclude_none
    
    def test_dict_to_model(self):
        """Test dict_to_model function."""
        data = {
            "role": "user",
            "content": "Hello, world!"
        }
        
        # Convert to model
        message = dict_to_model(data, Message)
        
        assert message.role == MessageRole.USER
        assert message.content == "Hello, world!"
        assert isinstance(message.id, UUID)
        assert isinstance(message.timestamp, datetime)
    
    def test_validate_model(self):
        """Test validate_model function."""
        # Test valid data
        valid_data = {"role": "user", "content": "Hello"}
        is_valid, error = validate_model(valid_data, Message)
        assert is_valid is True
        assert error is None
        
        # Test invalid data
        invalid_data = {"role": "invalid_role", "content": "Hello"}
        is_valid, error = validate_model(invalid_data, Message)
        assert is_valid is False
        assert error is not None


class TestHumanization:
    """Test humanization functions."""
    
    def test_humanize_size(self):
        """Test humanize_size function."""
        assert humanize_size(0) == "0B"
        assert humanize_size(500) == "500.00 B"
        assert humanize_size(1024) == "1.00 KB"
        assert humanize_size(1024 * 1024) == "1.00 MB"
        assert humanize_size(1024 * 1024 * 1024) == "1.00 GB"
        assert humanize_size(1024 * 1024 * 1024 * 1024) == "1.00 TB"
    
    def test_humanize_time(self):
        """Test humanize_time function."""
        assert humanize_time(0.5) == "500ms"
        assert humanize_time(1) == "1 seconds"
        assert humanize_time(60) == "1 minutes"
        assert humanize_time(3600) == "1 hours"
        assert humanize_time(86400) == "1 days"
        assert humanize_time(3600 + 60 + 1) == "1 hours, 1 minutes"


class TestMiscellaneous:
    """Test miscellaneous functions."""
    
    def test_is_valid_uuid(self):
        """Test is_valid_uuid function."""
        assert is_valid_uuid(str(uuid4())) is True
        assert is_valid_uuid("not-a-uuid") is False
        assert is_valid_uuid("12345678-1234-1234-1234-123456789abc") is True
        assert is_valid_uuid("12345678-1234-1234-1234-123456789ab") is False  # Too short
    
    def test_get_timestamp(self):
        """Test get_timestamp function."""
        timestamp = get_timestamp()
        
        # Should be ISO format
        try:
            datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            assert True
        except ValueError:
            assert False, f"Invalid ISO timestamp: {timestamp}"
    
    def test_get_timestamp_ms(self):
        """Test get_timestamp_ms function."""
        timestamp1 = get_timestamp_ms()
        time.sleep(0.01)
        timestamp2 = get_timestamp_ms()
        
        # Should be increasing
        assert timestamp2 > timestamp1
        
        # Should be within reasonable range
        current_time = int(time.time() * 1000)
        assert abs(timestamp1 - current_time) < 1000  # Within 1 second
    
    def test_create_backup(self):
        """Test create_backup function."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "test.txt"
            
            # Create original file
            write_file(file_path, "original content")
            
            # Create backup
            backup_path = create_backup(file_path)
            
            assert backup_path is not None
            assert backup_path.exists()
            assert backup_path != file_path
            
            # Verify backup content
            backup_content = read_file(backup_path)
            assert backup_content == "original content"
            
            # Test with non-existent file
            non_existent = Path(temp_dir) / "nonexistent.txt"
            assert create_backup(non_existent) is None