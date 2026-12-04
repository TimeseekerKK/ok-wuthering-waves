r"""从仓库根目录操作已启用的本机 ok-script MCP。

手动进入「向天空瞭望」无尽棋盘并保持游戏在前台。
可用 start 50000 指定目标分数，也可只用 start 再按提示输入。
    .venv\Scripts\python.exe -X utf8 scripts/mcp/rahai_endless.py start 50000

目标可填 1 到 100000 分，达到或超过目标后自动结算。
用 status 或 stop 加输出中的 run_id 查看进度或停止落块。
"""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from ok.core.mcp_server import discover_mcp_servers


MAX_TARGET_SCORE = 100_000


def parse_target_score(value):
    try:
        score = int(value)
    except ValueError:
        score = 0
    if not 1 <= score <= MAX_TARGET_SCORE:
        raise argparse.ArgumentTypeError(f"目标分数须为 1 到 {MAX_TARGET_SCORE} 的整数。")
    return score


async def start_challenge(target_score):
    task_file = Path(__file__).resolve().with_name("rahai_endless_task.py")
    source = task_file.read_text(encoding="utf-8")
    # run_task snapshots the file at submission. Each run receives its own goal.
    with TemporaryDirectory(prefix="rahai-endless-") as directory:
        submission = Path(directory) / task_file.name
        submission.write_text(f"{source}\nTask.target_score = {target_score:d}\n", encoding="utf-8")
        return await call_game_mcp("run_task", {"file_path": str(submission)})


async def call_game_mcp(tool, arguments):
    servers = discover_mcp_servers([Path.cwd()])
    if not servers:
        raise SystemExit("当前项目没有运行中的 ok-script MCP。")
    server = servers[0]
    headers = {"Authorization": f"Bearer {server['token']}"}
    async with httpx2.AsyncClient(headers=headers, trust_env=False) as http:
        async with streamable_http_client(server["url"], http_client=http) as streams:
            async with ClientSession(*streams[:2]) as session:
                await session.initialize()
                result = await session.call_tool(tool, arguments)
    if result.is_error:
        raise SystemExit(result.content[0].text)
    return result.structured_content or json.loads(result.content[0].text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="从当前棋盘开始，达到目标分数后结算")
    start.add_argument("target_score", nargs="?", type=parse_target_score, help="目标分数（1 到 100000）")
    commands.add_parser("status", help="查看运行状态与日志路径").add_argument("run_id")
    commands.add_parser("stop", help="停止落块，保留当前棋盘和分数").add_argument("run_id")
    commands.add_parser("screenshot", help="获取当前游戏截图")
    args = parser.parse_args()

    if args.command == "start":
        target_score = args.target_score
        if target_score is None:
            try:
                target_score = parse_target_score(input("请输入目标分数（1 到 100000）> "))
            except (argparse.ArgumentTypeError, EOFError):
                start.error("请提供 1 到 100000 的整数作为目标分数。")
        result = asyncio.run(start_challenge(target_score))
    elif args.command == "screenshot":
        result = asyncio.run(call_game_mcp("screenshot", {}))
    else:
        tool = {"status": "get_run_status", "stop": "stop_task"}[args.command]
        result = asyncio.run(call_game_mcp(tool, {"run_id": args.run_id}))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
