---
name: weather
description: Get weather information for a location
version: 1.0.0
author: Digital Companion Team
category: information
---

# Weather Skill

Get current weather conditions and forecasts for any location.

## Usage

The weather skill can provide:
- Current temperature
- Weather conditions (sunny, rainy, cloudy, etc.)
- Humidity and wind information
- Daily and weekly forecasts
- Weather alerts

## Examples

- "What's the weather in Tokyo?"
- "Is it going to rain today?"
- "What's the temperature in New York?"
- "Get the weather forecast for London"
- "What's the humidity in Sydney?"

## Parameters

- `location`: The city or location to get weather for (required)
- `units`: Temperature units ("celsius" or "fahrenheit", default: "celsius")
- `forecast`: Forecast period ("current", "today", "week", default: "current")

## Implementation

This skill integrates with OpenWeatherMap API to fetch weather data.