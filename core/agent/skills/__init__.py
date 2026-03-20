#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Skills system for Minion

This module provides a skills system inspired by Claude Skills,
allowing users to define, load, and execute specialized AI skills.

This file is based on code from the Minion project (https://github.com/femto/minion)
Original source: https://github.com/femto/minion/blob/main/minion/skills/__init__.py

Copyright (c) 2024 Femto contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from.skill import Skill
from .skill_registry import (
    SkillRegistry,
    get_skill_registry,
    reset_skill_registry,
)
from .skill_loader import (
    SkillLoader,
    load_skills,
    get_available_skills,
)

__all__ = [
    "Skill",
    "SkillRegistry",
    "get_skill_registry",
    "reset_skill_registry",
    "SkillLoader",
    "load_skills",
    "get_available_skills",
]