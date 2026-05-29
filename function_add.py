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
from datetime import datetime

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
MODEL = "qwen-plus"


def calculator(expression: str) -> str:
    """安全地算一个数学表达式。"""
    try:
        allowed = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result)
    except Exception as e:
        return f"计算出错: {e}"


def get_weather(city: str) -> str:
    """假的天气工具,真实场景这里会去调天气 API。"""
    fake = {"北京": "晴 12℃", "上海": "多云 18℃", "杭州": "小雨 16℃"}
    return fake.get(city, f"暂无 {city} 的天气数据")


def get_current_datetime() -> str:
    """返回当前的年月日和时间"""
    now = datetime.now()
    return json.dumps(
        {
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "weekday": now.strftime("%A"),
        },
        ensure_ascii=False,
    )


TOOL_FUNCS = {
    "calculator": calculator,
    "get_weather": get_weather,
    "get_current_datetime": get_current_datetime,
}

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
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "获取当前的真实日期和时间。当用户问及时间、日期、星期几,或任何需要参考'今天'、'现在'、'当前'的问题时使用。不要凭空猜测时间。",
            "parameters": {
                "type": "object",
                "properties": {},  # 空字典:没有任何参数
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

    for step in range(max_steps):
        print(f"\n--- 第 {step + 1} 步:问模型 ---")

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS_SCHEMA,
            timeout=30,
        )

        msg = response.choices[0].message
        """
        两种可能：
        msg.content = "你好,我是 Qwen,很高兴见到你。"
        msg.tool_calls = None
        
        or
        msg.content = None  # 或者是空字符串,也可能有简短说明
        msg.tool_calls = [ToolCall(...), ToolCall(...), ...]    
        """

        if not msg.tool_calls:
            print("模型直接给出最终答案。")
            return msg.content

        # 表示模型需要调用工具，将模型的回复ChatCompletionMessage追加到messages中
        messages.append(msg)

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
            # json.loads()：将json字符串解析为python对象
            args = json.loads(call.function.arguments)  # 拿到参数{'city': '北京'}
            print(f"模型想调用: {name}({args})")

            try:
                result = TOOL_FUNCS[name](**args)  # 晴 12℃ = get_weather(city="北京")
            except Exception as e:
                result = f"工具执行失败: {e}"
            print(f"工具返回: {result}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": str(result),
                }
            )

    return "已达到最大步数,任务未完成。"


if __name__ == "__main__":
    for q in ["当前的时间是什么？"]:
        print("=" * 50)
        print("用户:", q)
        answer = run_agent(q)
        print("\n>>> 最终回答:", answer)
