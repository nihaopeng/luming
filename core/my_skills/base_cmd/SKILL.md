---
name: base_command_pro
description: Execute safe Windows CMD file, directory and controlled file editing commands
license: MIT
allowed-tools:
  - bash
  - file_read
---

## base command

- dir <path> List files and folders 
- cd <path> Change directory 
- type <file_path> Show file content 
- copy <source> <destination> Copy file 
- move <source> <destination> Move file 
- del <file_path> Delete file 
- mkdir <folder_name> Create directory 
- rmdir <folder_name> Remove directory

## File System

### 文件编辑

允许通过 python -c 操作文件，并支持按行编辑