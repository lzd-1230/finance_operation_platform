# 特性列表 JSON Schema

用于验证 `feature_list.json` 的结构和内容。

## Schema 定义

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "Feature List",
  "type": "object",
  "required": ["version", "created_at", "project_name", "description", "categories", "metadata"],
  "properties": {
    "version": {
      "type": "string",
      "description": "版本号",
      "pattern": "^\\d+\\.\\d+$"
    },
    "created_at": {
      "type": "string",
      "format": "date-time",
      "description": "创建时间 (ISO 8601格式)"
    },
    "project_name": {
      "type": "string",
      "minLength": 1,
      "description": "项目名称"
    },
    "description": {
      "type": "string",
      "minLength": 1,
      "description": "项目详细描述"
    },
    "categories": {
      "type": "array",
      "minItems": 1,
      "description": "特性分类列表",
      "items": {
        "type": "object",
        "required": ["name", "id", "features"],
        "properties": {
          "name": {
            "type": "string",
            "minLength": 1,
            "description": "分类名称"
          },
          "id": {
            "type": "string",
            "minLength": 1,
            "description": "分类ID"
          },
          "features": {
            "type": "array",
            "description": "特性列表",
            "items": {
              "type": "object",
              "required": ["id", "title", "description", "priority", "status"],
              "properties": {
                "id": {
                  "type": "string",
                  "minLength": 1,
                  "description": "特性唯一ID"
                },
                "title": {
                  "type": "string",
                  "minLength": 1,
                  "description": "特性简短标题"
                },
                "description": {
                  "type": "string",
                  "minLength": 1,
                  "description": "特性详细描述"
                },
                "priority": {
                  "type": "string",
                  "enum": ["critical", "high", "medium", "low"],
                  "description": "优先级"
                },
                "status": {
                  "type": "string",
                  "enum": ["pending", "in_progress", "completed", "blocked"],
                  "description": "当前状态"
                },
                "dependencies": {
                  "type": "array",
                  "items": {
                    "type": "string"
                  },
                  "description": "依赖的特性ID列表"
                },
                "estimated_sessions": {
                  "type": "integer",
                  "minimum": 1,
                  "description": "预计需要的会话数"
                },
                "acceptance_criteria": {
                  "type": "array",
                  "items": {
                    "type": "string"
                  },
                  "description": "验收标准列表"
                },
                "verification_steps": {
                  "type": "array",
                  "items": {
                    "type": "string"
                  },
                  "description": "验证步骤列表"
                },
                "files_to_modify": {
                  "type": "array",
                  "items": {
                    "type": "string"
                  },
                  "description": "预计修改的文件列表"
                }
              }
            }
          }
        }
      }
    },
    "metadata": {
      "type": "object",
      "required": ["total_features", "completed_features", "estimated_total_sessions"],
      "properties": {
        "total_features": {
          "type": "integer",
          "minimum": 0,
          "description": "总特性数"
        },
        "completed_features": {
          "type": "integer",
          "minimum": 0,
          "description": "已完成特性数"
        },
        "in_progress_features": {
          "type": "integer",
          "minimum": 0,
          "description": "进行中特性数"
        },
        "blocked_features": {
          "type": "integer",
          "minimum": 0,
          "description": "被阻塞特性数"
        },
        "estimated_total_sessions": {
          "type": "integer",
          "minimum": 0,
          "description": "预计总会话数"
        },
        "actual_sessions_used": {
          "type": "integer",
          "minimum": 0,
          "description": "实际使用会话数"
        },
        "current_focus": {
          "type": ["string", "null"],
          "description": "当前关注的特性ID"
        },
        "last_updated": {
          "type": "string",
          "format": "date-time",
          "description": "最后更新时间"
        }
      }
    }
  }
}
```

## 验证工具

使用 Python 验证 JSON 文件：

```python
import json
import jsonschema

# 加载 schema
with open('.claude/long-running/feature_list.schema.json', 'r') as f:
    schema = json.load(f)

# 加载并验证 feature_list.json
with open('.claude/long-running/feature_list.json', 'r') as f:
    feature_list = json.load(f)

# 验证
jsonschema.validate(instance=feature_list, schema=schema)
print("✅ feature_list.json 验证通过")
```

使用命令行工具验证：

```bash
# 安装 ajv (Another JSON Schema Validator)
npm install -g ajv-cli

# 验证
ajv validate \
  -s .claude/long-running/feature_list.schema.json \
  -d .claude/long-running/feature_list.json
```
