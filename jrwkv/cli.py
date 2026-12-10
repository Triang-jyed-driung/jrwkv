# SPDX-License-Identifier: Apache-2.0
import argparse
import logging
import os


def main():
    parser = argparse.ArgumentParser(prog="jrwkv")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Serve a local RWKV checkpoint")
    serve.add_argument("model", help="Official local RWKV-7 .pth checkpoint")
    serve.add_argument(
        "--tokenizer", help="Local chat template and generation profiles directory"
    )
    serve.add_argument("--served-model-name", default="rwkv7")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--api-key", default=os.environ.get("JRWKV_API_KEY"))
    serve.add_argument(
        "--device",
        default="cuda:0",
        help="CUDA device, or a two-stage pipeline: cuda:0,cuda:1",
    )
    serve.add_argument(
        "--consistency",
        choices=("strict", "none"),
        default="strict",
        help="strict: consistent native execution; none: inference acceleration",
    )
    serve.add_argument(
        "--max-num-seqs",
        default=64,
        type=lambda value: (
            [int(n) for n in value.split(",")] if "," in value else int(value)
        ),
        help="maximum concurrency, or graph sizes such as 1,2,4",
    )
    serve.add_argument("--max-num-batched-tokens", type=int, default=4096)
    serve.add_argument(
        "--pipeline-microbatch-size",
        type=int,
        help="two-GPU decode microbatch rows; default keeps the whole batch",
    )
    serve.add_argument("--prefill-chunk-size", type=int, default=4096)
    serve.add_argument("--max-model-len", type=int, default=16384)
    serve.add_argument("--max-queue-size", type=int, default=1024)
    serve.add_argument("--state-dtype", choices=("float32",), default="float32")
    serve.add_argument("--enforce-eager", action="store_true")
    serve.add_argument("--prefix-cache-slots", type=int, default=8)
    serve.add_argument("--prefix-cache-dir", default="/tmp/.jrwkv")
    args = vars(parser.parse_args())
    args.pop("command")
    host, port = args.pop("host"), args.pop("port")
    name, key = args.pop("served_model_name"), args.pop("api_key")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    from aiohttp import web

    from jrwkv.engine import AsyncLLM
    from jrwkv.server import create_app

    async def application():
        engine = AsyncLLM(**args)
        app = create_app(engine, name, key)

        async def lifespan(app):
            await engine.start()
            try:
                yield
            finally:
                await engine.close()

        app.cleanup_ctx.append(lifespan)
        return app

    web.run_app(application(), host=host, port=port, handler_cancellation=True)


if __name__ == "__main__":
    main()
