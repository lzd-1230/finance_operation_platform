# Chrome MCP 测试指南

使用 Chrome DevTools MCP 进行真实浏览器的自动化测试，确保前端功能的正确性。

## 📋 目录

1. [环境准备](#环境准备)
2. [基本命令](#基本命令)
3. [测试场景](#测试场景)
4. [调试技巧](#调试技巧)
5. [最佳实践](#最佳实践)

---

## 环境准备

### 1. 确保 Chrome MCP 已配置

在 Claude Code 中检查 Chrome DevTools MCP 是否可用：

```
可用工具应包括：
- mcp__chrome-devtools__navigate_page
- mcp__chrome-devtools__take_snapshot
- mcp__chrome-devtools__take_screenshot
- mcp__chrome-devtools__fill
- mcp__chrome-devtools__click
- mcp__chrome-devtools__wait_for
- mcp__chrome-devtools__evaluate_script
- mcp__chrome-devtools__list_console_messages
- mcp__chrome-devtools__list_network_requests
```

### 2. 启动服务

```bash
# 终端1: 启动后端
cd backend
uvicorn api.main:app --reload --port 8000

# 终端2: 启动前端
cd frontend
npm run dev
```

### 3. 验证服务可访问

- 后端: http://localhost:8000/api/docs
- 前端: http://localhost:5000

---

## 基本命令

### 页面导航

```javascript
// 导航到指定 URL
mcp__chrome-devtools__navigate_page({
  "type": "url",
  "url": "http://localhost:5000/training"
})

// 刷新页面
mcp__chrome-devtools__navigate_page({
  "type": "reload"
})

// 后退
mcp__chrome-devtools__navigate_page({
  "type": "back"
})
```

### 获取页面快照

```javascript
// 获取页面快照（查看元素和 UID）
mcp__chrome-devtools__take_snapshot({
  "verbose": false  // 是否显示详细信息
})
```

**快照输出示例**：

```
Page Snapshot:
├─ <div> (uid: div-1)
│  ├─ <h1> (uid: heading-title) "训练配置"
│  ├─ <form> (uid: training-form)
│  │  ├─ <input> (uid: stock-code) placeholder="股票代码"
│  │  ├─ <input> (uid: episodes) type="number"
│  │  └─ <button> (uid: start-button) "开始训练"
```

### 截图

```javascript
// 截取整个页面
mcp__chrome-devtools__take_screenshot({
  "filePath": "screenshots/training-page.png",
  "fullPage": true
})

// 截取特定元素
mcp__chrome-devtools__take_screenshot({
  "uid": "training-form",
  "filePath": "screenshots/form.png"
})
```

### 表单操作

```javascript
// 填写单个输入框
mcp__chrome-devtools__fill({
  "uid": "stock-code",
  "value": "000001"
})

// 批量填写多个表单元素
mcp__chrome-devtools__fill_form({
  "elements": [
    {
      "uid": "stock-code",
      "value": "000001"
    },
    {
      "uid": "episodes",
      "value": "100"
    },
    {
      "uid": "start-date",
      "value": "2024-01-01"
    }
  ],
  "includeSnapshot": true  // 操作后获取快照
})
```

### 点击操作

```javascript
// 单击
mcp__chrome-devtools__click({
  "uid": "start-button",
  "includeSnapshot": true
})

// 双击
mcp__chrome-devtools__click({
  "uid": "row-001",
  "dblClick": true
})
```

### 等待操作

```javascript
// 等待文本出现
mcp__chrome-devtools__wait_for({
  "text": "训练已启动",
  "timeout": 5000
})

// 等待特定时间（毫秒）
mcp__chrome-devtools__navigate_page({
  "type": "url",
  "url": "http://localhost:5000",
  "timeout": 10000
})
```

### 执行 JavaScript

```javascript
// 获取页面状态
mcp__chrome-devtools__evaluate_script({
  "function": "() => { return { url: window.location.href, title: document.title } }"
})

// 修改页面状态
mcp__chrome-devtools__evaluate_script({
  "function": "() => { window.sessionStorage.setItem('test', 'value') }"
})

// 获取元素属性
mcp__chrome-devtools__evaluate_script({
  "args": [{"uid": "start-button"}],
  "function": "(el) => { return { disabled: el.disabled, text: el.textContent } }"
})
```

### 检查控制台消息

```javascript
// 列出所有控制台消息
mcp__chrome-devtools__list_console_messages({
  "types": ["error", "warn"],  // 只看错误和警告
  "pageSize": 50
})

// 获取特定消息详情
mcp__chrome-devtools__get_console_message({
  "msgid": 123
})
```

### 检查网络请求

```javascript
// 列出所有网络请求
mcp__chrome-devtools__list_network_requests({
  "resourceTypes": ["xhr", "fetch"],  // 只看 API 请求
  "pageSize": 50
})

// 获取特定请求详情
mcp__chrome-devtools__get_network_request({
  "reqid": 456
})
```

---

## 测试场景

### 场景1: 训练页面完整流程

```javascript
// 步骤1: 导航到训练页面
mcp__chrome-devtools__navigate_page({
  "type": "url",
  "url": "http://localhost:5000/training"
})

// 步骤2: 获取初始快照
mcp__chrome-devtools__take_snapshot()

// 步骤3: 填写表单
mcp__chrome-devtools__fill_form({
  "elements": [
    { "uid": "stock-code", "value": "000001" },
    { "uid": "episodes", "value": "100" },
    { "uid": "learning-rate", "value": "0.0003" }
  ]
})

// 步骤4: 点击开始训练
mcp__chrome-devtools__click({ "uid": "start-button" })

// 步骤5: 等待 WebSocket 连接
mcp__chrome-devtools__wait_for({
  "text": "连接成功",
  "timeout": 5000
})

// 步骤6: 验证训练状态显示
mcp__chrome-devtools__take_snapshot({
  "filePath": "screenshots/training-started.png"
})

// 步骤7: 检查控制台无错误
mcp__chrome-devtools__list_console_messages({
  "types": ["error"]
})
// 期望: 空列表
```

### 场景2: LLM 回测页面

```javascript
// 1. 打开回测页面
mcp__chrome-devtools__navigate_page({
  "type": "url",
  "url": "http://localhost:5000/backtest"
})

// 2. 等待页面加载
mcp__chrome-devtools__wait_for({
  "text": "LLM 回测",
  "timeout": 3000
})

// 3. 获取快照确认元素
mcp__chrome-devtools__take_snapshot()

// 4. 配置回测参数
mcp__chrome-devtools__fill_form({
  "elements": [
    { "uid": "stock-code", "value": "000001" },
    { "uid": "start-date", "value": "2024-01-01" },
    { "uid": "end-date", "value": "2024-12-31" }
  ]
})

// 5. 选择 LLM Agent
mcp__chrome-devtools__click({ "uid": "agent-type-llm" })

// 6. 启动回测
mcp__chrome-devtools__click({ "uid": "start-backtest-button" })

// 7. 等待连接
mcp__chrome-devtools__wait_for({
  "text": "WebSocket 已连接",
  "timeout": 5000
})

// 8. 等待 LLM 推理开始
mcp__chrome-devtools__wait_for({
  "text": "市场分析",
  "timeout": 10000
})

// 9. 截图日志区域
mcp__chrome-devtools__take_screenshot({
  "uid": "llm-logs",
  "filePath": "screenshots/llm-logs.png"
})

// 10. 检查 API 请求
mcp__chrome-devtools__list_network_requests({
  "resourceTypes": ["xhr", "fetch"]
})
// 期望包含: POST /api/backtest/start
```

### 场景3: 数据管理功能

```javascript
// 1. 导航到数据页面
mcp__chrome-devtools__navigate_page({
  "type": "url",
  "url": "http://localhost:5000/data"
})

// 2. 搜索股票
mcp__chrome-devtools__fill({
  "uid": "search-input",
  "value": "平安银行"
})

// 3. 点击搜索
mcp__chrome-devtools__click({ "uid": "search-button" })

// 4. 等待结果
mcp__chrome-devtools__wait_for({
  "text": "000001",
  "timeout": 3000
})

// 5. 点击下载
mcp__chrome-devtools__click({ "uid": "download-000001" })

// 6. 等待下载完成
mcp__chrome-devtools__wait_for({
  "text": "下载完成",
  "timeout": 10000
})

// 7. 验证网络请求
mcp__chrome-devtools__get_network_request({
  "reqid": 789  // 使用实际请求 ID
})
// 期望: POST /api/data/download, 状态 200
```

### 场景4: WebSocket 实时更新测试

```javascript
// 1. 启动训练
mcp__chrome-devtools__navigate_page({
  "type": "url",
  "url": "http://localhost:5000/training"
})
mcp__chrome-devtools__fill({ "uid": "stock-code", "value": "000001" })
mcp__chrome-devtools__click({ "uid": "start-button" })

// 2. 初始截图
mcp__chrome-devtools__take_screenshot({
  "filePath": "screenshots/ws-1-initial.png"
})

// 3. 等待第一个进度更新
mcp__chrome-devtools__wait_for({
  "text": "Episode 1",
  "timeout": 30000
})
mcp__chrome-devtools__take_screenshot({
  "filePath": "screenshots/ws-2-episode1.png"
})

// 4. 等待更多进度
mcp__chrome-devtools__wait_for({
  "text": "Episode 10",
  "timeout": 60000
})
mcp__chrome-devtools__take_screenshot({
  "filePath": "screenshots/ws-3-episode10.png"
})

// 5. 检查 WebSocket 消息
mcp__chrome-devtools__evaluate_script({
  "function": "() => { return window.wsMessages?.length || 0 }"
})
```

---

## 调试技巧

### 1. 使用快照定位元素

当找不到元素时，先获取快照：

```javascript
// 获取详细快照
mcp__chrome-devtools__take_snapshot({
  "verbose": true
})

// 查看输出，找到正确的 uid
```

### 2. 检查控制台错误

```javascript
// 获取所有错误
mcp__chrome-devtools__list_console_messages({
  "types": ["error"]
})

// 如果有错误，获取详情
mcp__chrome-devtools__get_console_message({
  "msgid": 123
})
```

### 3. 验证 API 请求

```javascript
// 列出 XHR 请求
mcp__chrome-devtools__list_network_requests({
  "resourceTypes": ["xhr"]
})

// 检查特定请求的响应
mcp__chrome-devtools__get_network_request({
  "reqid": 456,
  "responseFilePath": "temp/response.json"
})
```

### 4. 使用 JavaScript 调试

```javascript
// 获取 Vue 组件状态
mcp__chrome-devtools__evaluate_script({
  "function": "() => { return window.__VUE_DEVTOOLS_GLOBAL_HOOK__?.apps?.[0]?.app?._instance }"
})

// 获取 WebSocket 状态
mcp__chrome-devtools__evaluate_script({
  "function": "() => { return { wsState: window.ws?.readyState, wsUrl: window.ws?.url } }"
})
```

---

## 最佳实践

### ✅ DO

1. **使用快照确认元素**
   - 操作前先获取快照，确认元素 UID
   - 操作后再次获取快照，确认状态变化

2. **等待异步操作**
   - 使用 `wait_for` 而不是固定延迟
   - 设置合理的超时时间

3. **检查控制台错误**
   - 每个测试结束时检查 `list_console_messages`
   - 确保没有未捕获的异常

4. **保存截图**
   - 关键步骤保存截图
   - 使用描述性文件名：`screenshots/step1-login.png`

5. **验证网络请求**
   - 检查 API 请求的发送和响应
   - 验证请求状态码和响应数据

### ❌ DON'T

1. **不要使用硬编码延迟**
   ```javascript
   // ❌ 错误
   await new Promise(r => setTimeout(r, 5000))

   // ✅ 正确
   mcp__chrome-devtools__wait_for({ "text": "完成" })
   ```

2. **不要假设页面已加载**
   ```javascript
   // ❌ 错误
   mcp__chrome-devtools__click({ "uid": "button" })

   // ✅ 正确
   mcp__chrome-devtools__wait_for({ "text": "按钮文本" })
   mcp__chrome-devtools__click({ "uid": "button" })
   ```

3. **不要忽略错误**
   - 始终检查控制台消息
   - 验证网络请求状态

---

## 测试模板

### 完整测试脚本模板

```javascript
// test_template.js
/**
 * 标准测试流程模板
 */

async function runTest() {
  const testResults = {
    name: "测试名称",
    steps: [],
    errors: []
  };

  try {
    // 步骤1: 导航
    await step("导航到页面", async () => {
      await mcp__chrome-devtools__navigate_page({
        "type": "url",
        "url": "http://localhost:5000/test"
      });
    });

    // 步骤2: 验证页面
    await step("验证页面加载", async () => {
      const snapshot = await mcp__chrome-devtools__take_snapshot();
      assert(snapshot.includes("预期文本"), "页面包含预期内容");
    });

    // 步骤3: 执行操作
    await step("执行操作", async () => {
      await mcp__chrome-devtools__fill({
        "uid": "input",
        "value": "test"
      });
      await mcp__chrome-devtools__click({ "uid": "button" });
    });

    // 步骤4: 验证结果
    await step("验证结果", async () => {
      await mcp__chrome-devtools__wait_for({
        "text": "成功",
        "timeout": 5000
      });
    });

    // 步骤5: 检查错误
    await step("检查控制台错误", async () => {
      const errors = await mcp__chrome-devtools__list_console_messages({
        "types": ["error"]
      });
      assert(errors.length === 0, "无控制台错误");
    });

  } catch (error) {
    testResults.errors.push(error);
  } finally {
    // 保存测试结果
    console.log(JSON.stringify(testResults, null, 2));
  }

  return testResults;
}

function step(name, fn) {
  console.log(`\n📍 步骤: ${name}`);
  return fn().then(
    () => console.log(`✅ ${name} - 通过`),
    (err) => console.log(`❌ ${name} - 失败: ${err.message}`)
  );
}
```

---

## 快速命令参考

| 工具 | 用途 |
|-----|------|
| `navigate_page` | 导航到 URL、刷新、后退 |
| `take_snapshot` | 获取页面结构和元素 UID |
| `take_screenshot` | 保存页面或元素截图 |
| `fill` | 填写单个表单元素 |
| `fill_form` | 批量填写多个表单元素 |
| `click` | 单击或双击元素 |
| `wait_for` | 等待文本出现 |
| `evaluate_script` | 执行 JavaScript 获取或修改页面状态 |
| `list_console_messages` | 查看控制台日志 |
| `list_network_requests` | 查看网络请求 |
| `get_console_message` | 获取特定控制台消息详情 |
| `get_network_request` | 获取特定网络请求详情 |

---

## 相关文档

- [长运行框架 README](./README.md)
- [快速参考](./QUICK_REFERENCE.md)
- [会话模板](./session_template.md)
