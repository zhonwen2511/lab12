# Smart-Return AI

这是一个基于 LangGraph 的智能退货助手示例，用来演示一个电商退货流程是如何组织起来的。

它是一个模拟案例，做了适度简化，重点放在这几件事上：
- 展示 LangGraph 如何把多个步骤串成一个完整流程
- 展示 LLM 和业务规则如何配合
- 展示多轮补充信息、订单校验、退货分类、审批和执行

## 功能概览

当前版本支持两类输入：
- 简单闲聊，例如“你好”“谢谢”
- 退货请求，例如“我要退订单123”“订单123，不喜欢了”

当输入像退货请求时，系统会进入退货流程：
1. 提取订单号和退货原因
2. 查询订单是否存在
3. 判断是否还在退货期内
4. 分类退货原因
5. 决定审批结果
6. 生成退货记录和退货码

## 项目结构

```text
smart_return_system/
├── data/
│   └── mock_db.json
├── src/
│   └── return_engine/
│       ├── main.py
│       ├── graph.py
│       ├── state.py
│       ├── llm.py
│       ├── nodes/
│       │   ├── parser.py
│       │   ├── validator.py
│       │   ├── classifier.py
│       │   └── executor.py
│       ├── edges/
│       │   └── router.py
│       └── tools/
│           ├── db_tools.py
│           └── policy_tools.py
├── requirements.txt
└── README.md
```

## 各文件作用

[`main.py`](D:\project\AI\AI_lab\lab12\smart_return_system\src\return_engine\main.py)
程序入口。负责命令行交互、闲聊分流、展示结果、导出流程图。

[`graph.py`](D:\project\AI\AI_lab\lab12\smart_return_system\src\return_engine\graph.py)
定义 LangGraph 的节点和边，也就是整个退货流程图。

[`state.py`](D:\project\AI\AI_lab\lab12\smart_return_system\src\return_engine\state.py)
定义流程里共享的状态字段。每个节点都从这里读取和写入数据。

[`llm.py`](D:\project\AI\AI_lab\lab12\smart_return_system\src\return_engine\llm.py)
封装本地 Ollama 模型调用，并提供 JSON 提取工具。

[`parser.py`](D:\project\AI\AI_lab\lab12\smart_return_system\src\return_engine\nodes\parser.py)
从用户输入中提取订单号和退货原因。

[`validator.py`](D:\project\AI\AI_lab\lab12\smart_return_system\src\return_engine\nodes\validator.py)
检查订单是否存在、是否还在退货期内。

[`classifier.py`](D:\project\AI\AI_lab\lab12\smart_return_system\src\return_engine\nodes\classifier.py)
把退货原因分成质量问题、普通退货、人工审核三类。

[`executor.py`](D:\project\AI\AI_lab\lab12\smart_return_system\src\return_engine\nodes\executor.py)
审批通过后写入退货记录，生成退货码。

[`router.py`](D:\project\AI\AI_lab\lab12\smart_return_system\src\return_engine\edges\router.py)
根据订单校验结果和原因分类结果决定审批路径。

[`db_tools.py`](D:\project\AI\AI_lab\lab12\smart_return_system\src\return_engine\tools\db_tools.py)
使用本地 JSON 文件模拟数据库。

[`policy_tools.py`](D:\project\AI\AI_lab\lab12\smart_return_system\src\return_engine\tools\policy_tools.py)
提供退货政策规则，例如不同品类支持多少天退货。

## 流程图说明

整体流程如下：

```text
START
  -> parse_request
  -> validate_order
  -> classify_reason
  -> approve_return
  -> execute_return
  -> END
```

其中有两个关键分支：
- 如果信息不全，就进入 `ask_for_missing_info`
- 如果订单无效、超出退货期或需要人工审核，就直接结束当前这一轮

程序退出时会自动生成 `smart_return.png`，用于展示这张流程图。

## 运行前准备

### 1. 安装依赖

在项目根目录执行：

```powershell
pip install -r requirements.txt
```

### 2. 安装并启动 Ollama

先确认本地已经安装 Ollama，然后拉取模型：

```powershell
ollama pull qwen3:0.6b
```

默认服务地址是：

```text
http://127.0.0.1:11434
```

本项目默认连接这个地址。

## 运行方式

在项目根目录执行：

```powershell
cd src/return_engine
python main.py
```

## 交互示例

### 示例 1：闲聊

```text
你：你好
助手：你好，我是 Smart-Return 退货助手。你可以直接告诉我订单号和退货原因，我来帮你处理。
```

### 示例 2：信息不全

```text
你：我要退货
助手：我还需要订单号和退货原因，请一起告诉我。
```

### 示例 3：正常退货

```text
你：订单123，不喜欢了
助手：
处理结果：
- 订单号：123
- 商品品类：电子产品
- 原因分类：standard_return
- 审批状态：已通过
- 退款金额：2999 元
- 退货码：RET-XXXXXXX
```