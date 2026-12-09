"""Run with: pip install gradio openai; python examples/gradio_chat.py"""

import json
import os

import gradio as gr
from openai import AsyncOpenAI


async def respond(
    message,
    history,
    max_tokens,
    temperature,
    top_p,
    top_k,
    presence_penalty,
    frequency_penalty,
    penalty_decay,
    seed,
    stop,
    stop_token_ids,
    ignore_eos,
    stop_on_repetition,
):
    extra = dict(
        top_k=int(top_k),
        penalty_decay=penalty_decay,
        ignore_eos=ignore_eos,
        stop_on_repetition=stop_on_repetition,
    )
    options = dict(
        max_tokens=int(max_tokens),
        temperature=temperature,
        top_p=top_p,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
    )
    try:
        if seed.strip():
            options["seed"] = int(seed)
        for name, value, target, kind in (
            ("stop", stop, options, str),
            ("stop_token_ids", stop_token_ids, extra, int),
        ):
            if value.strip():
                parsed = json.loads(value)
                if not isinstance(parsed, list) or any(
                    type(v) is not kind for v in parsed
                ):
                    raise ValueError(f"{name} 必须是 JSON 数组")
                target[name] = parsed
    except (ValueError, TypeError) as exc:
        raise gr.Error(f"参数格式错误：{exc}") from exc
    messages = []
    for item in history:
        content = item["content"]
        if isinstance(content, list):
            content = "".join(
                part["text"] for part in content if part.get("type") == "text"
            )
        messages.append({"role": item["role"], "content": content})
    messages.append({"role": "user", "content": message})
    async with AsyncOpenAI(
        base_url=os.environ.get("JRWKV_API_URL", "http://127.0.0.1:8000/v1"),
        api_key=os.environ.get("JRWKV_API_KEY") or "local",
    ) as client:
        stream = await client.chat.completions.create(
            model=os.environ.get("JRWKV_MODEL", "rwkv7"),
            messages=messages,
            stream=True,
            **options,
            extra_body=extra,
        )
        text = ""
        async with stream:
            async for chunk in stream:
                if chunk.choices:
                    text += chunk.choices[0].delta.content or ""
                    yield text


if __name__ == "__main__":
    gr.ChatInterface(
        respond,
        title="jrwkv",
        save_history=True,
        analytics_enabled=False,
        additional_inputs=[
            gr.Number(value=512, minimum=1, precision=0, label="最大生成 token 数"),
            gr.Slider(0, 2, value=0.96, step=0.01, label="Temperature（0 为贪心）"),
            gr.Slider(0.01, 1, value=0.9, step=0.01, label="Top-p"),
            gr.Number(value=-1, precision=0, label="Top-k（-1 表示不限）"),
            gr.Slider(-2, 2, value=1.0, step=0.01, label="Presence penalty"),
            gr.Slider(-2, 2, value=0.09, step=0.01, label="Frequency penalty"),
            gr.Slider(0, 1, value=0.994, step=0.001, label="Penalty decay"),
            gr.Textbox(label="随机种子（留空为随机）"),
            gr.Textbox(
                label="停止字符串（JSON 数组；留空沿用默认，[] 禁用）",
                placeholder='["\\nUser:", "<|endoftext|>"]',
            ),
            gr.Textbox(
                label="停止 token ID（JSON 数组；留空沿用默认）", placeholder="[0]"
            ),
            gr.Checkbox(label="忽略 EOS", value=False),
            gr.Checkbox(label="复读停止（20-gram 出现 3 次，含重叠）", value=False),
        ],
        additional_inputs_accordion="生成参数",
    ).launch(
        server_name=os.environ.get("JRWKV_UI_HOST", "127.0.0.1"),
        server_port=int(os.environ.get("JRWKV_UI_PORT", "7860")),
        show_error=True,
    )
