---
name: calculator
description: A simple calculator that can perform basic arithmetic operations
version: 1.0.0
author: Digital Companion Team
category: utility
---

# Calculator Skill

A simple calculator skill that can perform basic arithmetic operations.

## Usage

The calculator can perform the following operations:
- Addition (`+`)
- Subtraction (`-`)
- Multiplication (`*`)
- Division (`/`)
- Exponentiation (`^` or `**`)
- Modulo (`%`)

## Examples

- "Calculate 2 + 2"
- "What is 10 * 5?"
- "Compute 100 / 25"
- "Calculate 2 to the power of 8"

## Implementation

This skill uses Python's `eval()` function with safety restrictions to prevent code injection.

## Parameters

- `expression`: The mathematical expression to evaluate (required)

## Safety Notes

The skill uses a restricted environment to evaluate expressions and only allows:
- Numbers (integers and floats)
- Basic arithmetic operators
- Parentheses for grouping
- Math constants (pi, e)
- Basic math functions (sin, cos, tan, sqrt, log, exp)

All other Python code is blocked for security.