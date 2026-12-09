# SPDX-License-Identifier: Apache-2.0
import json
from urllib.request import Request, urlopen

request = Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps(
        {"model": "rwkv7", "messages": [{"role": "user", "content": "Hello"}]}
    ).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request, timeout=120) as response:
    print(json.load(response)["choices"][0]["message"])
