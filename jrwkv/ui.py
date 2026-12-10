# SPDX-License-Identifier: Apache-2.0
import json
import os

import gradio as gr
from openai import AsyncOpenAI

from jrwkv.sampling_params import SamplingParams

INPUTS = {
    "max_tokens": gr.Number(
        value=8192, minimum=1, precision=0, label="最大生成 token 数"
    ),
    "temperature": gr.Slider(0, 2, value=0.96, step=0.01, label="Temperature"),
    "top_p": gr.Slider(0.01, 1, value=0.9, step=0.01, label="Top-p"),
    "top_k": gr.Number(value=-1, precision=0, label="Top-k（-1 为不限）"),
    "presence_penalty": gr.Slider(-2, 2, value=1, step=0.01, label="Presence penalty"),
    "frequency_penalty": gr.Slider(
        -2, 2, value=0.09, step=0.01, label="Frequency penalty"
    ),
    "penalty_decay": gr.Slider(0, 1, value=0.994, step=0.001, label="Penalty decay"),
    "seed": gr.Textbox(value="", label="随机种子（留空为随机）"),
    "stop": gr.Textbox(value="", label="停止字符串 JSON 数组（留空默认；[] 禁用）"),
    "stop_token_ids": gr.Textbox(value="", label="停止 token ID JSON 数组（留空默认）"),
    "ignore_eos": gr.Checkbox(value=False, label="忽略 EOS"),
    "stop_on_repetition": gr.Checkbox(value=True, label="复读停止：20-gram 出现 3 次"),
}


async def respond(message, history, *values):
    params = dict(zip(INPUTS, values, strict=True))
    try:
        params["seed"] = int(params["seed"]) if params["seed"].strip() else None
        for name in ("stop", "stop_token_ids"):
            params[name] = json.loads(params[name]) if params[name].strip() else None
        SamplingParams.from_dict(params)
    except (ValueError, TypeError) as exc:
        raise gr.Error(f"参数格式错误：{exc}") from exc
    messages = [{"role": m["role"], "content": m["content"]} for m in history]
    messages.append({"role": "user", "content": message})
    async with AsyncOpenAI(
        base_url=os.getenv("JRWKV_API_URL", "http://127.0.0.1:8000/v1"),
        api_key=os.getenv("JRWKV_API_KEY") or "local",
    ) as client:
        stream = await client.chat.completions.create(
            model=os.getenv("JRWKV_MODEL", "rwkv7"),
            messages=messages,
            stream=True,
            extra_body=params,
        )
        text = ""
        async with stream:
            async for chunk in stream:
                if chunk.choices:
                    text += chunk.choices[0].delta.content or ""
                    yield text


def main():
    gr.ChatInterface(
        respond,
        title="jrwkv",
        save_history=True,
        analytics_enabled=False,
        additional_inputs=list(INPUTS.values()),
        additional_inputs_accordion="生成参数",
    ).launch(
        server_name=os.getenv("JRWKV_UI_HOST", "127.0.0.1"),
        server_port=int(os.getenv("JRWKV_UI_PORT", "7860")),
        show_error=True,
    )
