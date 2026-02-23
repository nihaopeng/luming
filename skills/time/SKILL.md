---
name: time
description: Get current time and date information
version: 1.0.0
author: Digital Companion Team
category: utility
---

# Time Skill

Get current time and date information for different timezones.

## Usage

The time skill can:
- Show current local time
- Show current UTC time
- Convert between timezones
- Show date information
- Calculate time differences

## Examples

- "What time is it?"
- "What's the current date?"
- "What time is it in UTC?"
- "What time is it in New York?"
- "How many days until Christmas?"

## Parameters

- `timezone`: Optional timezone (e.g., "UTC", "America/New_York", "Europe/London")
- `format`: Optional time format (e.g., "12h", "24h", "iso", "human")

## Implementation

This skill uses Python's `datetime` and `pytz` libraries to handle timezone conversions.