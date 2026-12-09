# SPDX-License-Identifier: Apache-2.0
import argparse

from jrwkv import LLM, SamplingParams

parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("--tokenizer", help="Local tokenizer artifacts directory")
parser.add_argument("prompt", nargs="+", default=["Hello"], help="One or more prompts")
args = parser.parse_args()
with LLM(args.model, tokenizer=args.tokenizer, max_num_seqs=4) as model:
    for output in model.generate(args.prompt, SamplingParams(max_tokens=64)):
        print(output.text)
