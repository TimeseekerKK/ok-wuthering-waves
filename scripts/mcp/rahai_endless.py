r"""从仓库根目录操作已启用的本机 ok-script MCP。

手动进入「向天空瞭望」无尽棋盘并保持游戏在前台，然后运行：
    .venv\Scripts\python.exe -X utf8 scripts/mcp/rahai_endless.py start

用 status 或 stop 加输出中的 run_id 查看进度或停止落块。
达到目标分数后，停止落块并在游戏里选择「确认结算」。
"""

import argparse
import asyncio
import json
from pathlib import Path

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from ok.core.mcp_server import discover_mcp_servers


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
    commands.add_parser("start", help="从当前无尽棋盘开始落块")
    commands.add_parser("status", help="查看运行状态与日志路径").add_argument("run_id")
    commands.add_parser("stop", help="停止落块，保留当前棋盘和分数").add_argument("run_id")
    commands.add_parser("screenshot", help="获取当前游戏截图")
    args = parser.parse_args()

    if args.command == "start":
        tool = "run_task"
        arguments = {"file_path": str(Path(__file__).resolve().with_name("rahai_endless_task.py"))}
    elif args.command == "screenshot":
        tool, arguments = "screenshot", {}
    else:
        tool = {"status": "get_run_status", "stop": "stop_task"}[args.command]
        arguments = {"run_id": args.run_id}
    result = asyncio.run(call_game_mcp(tool, arguments))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
