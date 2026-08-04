import os

from openai import OpenAI
from openai.types.responses import Response

API_KEY = os.getenv("API_KEY")
BASE_URL = "https://token.sensenova.cn/v1"
MODEL = "sensenova-6.7-flash-lite"
# print(API_KEY)


client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY
)

try:
    resp: Response = client.responses.create(
        model=MODEL,
        instructions="你是一个乐于助人的助理",
        input="你好,你是什么模型"
    )
    print(resp.output)
except Exception as e:
    print(e)

try:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "你是一个乐于助人的助理"},
            {"role": "user", "content": "你好,你是什么模型"},
        ],
        stream=False,
        reasoning_effort="high"
    )
    print(response.choices[0].message.content)
except Exception as e:
    print(e)