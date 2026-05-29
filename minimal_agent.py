"""
最小 Agent —— Stage 1: Build A Minimal Agent Loop
模型: 通义千问 Qwen (走 OpenAI 兼容接口)

运行前:
  pip install openai
  export DASHSCOPE_API_KEY=sk-你的key     # Windows: set DASHSCOPE_API_KEY=sk-...
  python minimal_agent.py

这份代码刻意写得"裸"一点,不藏任何魔法,方便你看清 agent loop 的每一步。
注释里的 [checklist N] 对应仓库 Stage 1 的 6 个勾选项。
"""

import os
import json
import math
from openai import OpenAI

# ---------- [checklist 1] 用一个 LLM API 完成普通对话 ----------
# Qwen 兼容 OpenAI 接口,所以直接用 openai 这个库,只换 base_url 和 key。
client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
MODEL = "qwen-plus"


# ---------- [checklist 3] 定义工具函数 ----------
# 这些就是普通 Python 函数。模型看不到函数体,只能看到下面 TOOLS_SCHEMA 里的"说明书"。
def calculator(expression: str) -> str:
    """安全地算一个数学表达式。"""
    try:
        # 只允许 math 模块里的东西,禁止内置函数,避免 eval 被滥用
        allowed = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result)
    except Exception as e:
        return f"计算出错: {e}"


def get_weather(city: str) -> str:
    """假的天气工具,真实场景这里会去调天气 API。"""
    fake = {"北京": "晴 12℃", "上海": "多云 18℃", "杭州": "小雨 16℃"}
    return fake.get(city, f"暂无 {city} 的天气数据")


# 把上面的函数名映射到函数对象,执行阶段靠这个查找
TOOL_FUNCS = {
    "calculator": calculator,
    "get_weather": get_weather,
}

# ---------- 工具的"说明书"(JSON Schema)----------
# 模型靠这个决定:有哪些工具、什么时候用、要传什么参数。
# 这就是 function calling 的核心:把工具描述喂给模型。
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算数学表达式,例如 (3+4)*2 或 sqrt(16)。需要算数时用它,不要自己心算。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "要计算的表达式"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询某个城市的当前天气。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名,如 北京"}
                },
                "required": ["city"],
            },
        },
    },
]


def run_agent(user_input: str, max_steps: int = 8) -> str:
    """Agent loop 本体。"""
    messages = [
        {
            "role": "system",
            "content": "你是一个会用工具的助手。需要算数或查天气时,调用对应工具,不要编造。",
        },
        {"role": "user", "content": user_input},
    ]

    # ---------- [checklist 6] 加最大步数,防止死循环 ----------
    for step in range(max_steps):
        print(f"\n--- 第 {step + 1} 步:问模型 ---")

        # [checklist 2 & 4] 把工具 schema 传进去,模型会用结构化的 tool_calls 字段回应,
        # 比让它输出自由文本再自己解析 JSON 可靠得多。
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS_SCHEMA,
            timeout=30,  # [checklist 6] 超时保护
        )
        msg = response.choices[0].message

        # 模型没要求调工具 → 它给出最终答案,循环结束
        if not msg.tool_calls:
            print("模型直接给出最终答案。")
            return msg.content

        # 把模型这条"我要调工具"的消息原样加回历史(必须,否则下一轮接不上)
        messages.append(msg)

        # ---------- [checklist 4 & 5] 解析 tool call,执行,把结果喂回 ----------
        """
        tool_calls是一个列表,每个元素长这样
        ToolCall(
            id="call_abc123",                    # 这次调用的唯一ID
            type="function",
            function=Function(
                name="get_weather",              # 工具名
                arguments='{"city": "北京"}'      # 参数,而且是 JSON 字符串
            )
        )
        """
        for call in msg.tool_calls:
            name = call.function.name  # 拿到工具名get_weather
            args = json.loads(call.function.arguments)  # 拿到参数{'city': '北京'}
            print(f"模型想调用: {name}({args})")

            # [checklist 6] 错误处理:工具崩了也不能让整个程序挂,把错误喂回给模型
            try:
                result = TOOL_FUNCS[name](**args)  # 晴 12℃ = get_weather(city="北京")
            except Exception as e:
                result = f"工具执行失败: {e}"
            print(f"工具返回: {result}")

            # 结果作为 role=tool 的消息加回去,带上 tool_call_id 让模型对得上号
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": str(result),
                }
            )
        # 回到 for 循环顶部,带着工具结果再问一次模型 —— 这就是 loop

    return "已达到最大步数,任务未完成。"


if __name__ == "__main__":
    # 试试这几个:第一个会触发 calculator,第二个会触发两次不同工具
    for q in [
        "帮我算一下 (123 + 877) * 2 的结果",
        "北京天气怎么样?顺便算一下 sqrt(144)",
    ]:
        print("=" * 50)
        print("用户:", q)
        answer = run_agent(q)
        print("\n>>> 最终回答:", answer)
