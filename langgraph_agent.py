#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import asyncio
import json
import os
import sys
from typing import Any, Dict, Optional

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
try:
    from langgraph.prebuilt import create_react_agent  # type: ignore
    _USE_LANGGRAPH = True
except Exception:  # pragma: no cover
    _USE_LANGGRAPH = False
    from langchain.agents import AgentType, initialize_agent  # type: ignore

from mcp import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters
from anyio import BrokenResourceError


def _log(msg: str) -> None:
    print(f"[agent] {msg}", file=sys.stderr)


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(text)
    except Exception:
        pass
    # Try to extract JSON inside code fences or braces.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except Exception:
            return None
    return None


def _load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="openai/gpt-4o-mini")
    parser.add_argument("--data", default=None)
    parser.add_argument("--dict", dest="dict_path", default=None)
    parser.add_argument("--out", default="out")
    args = parser.parse_args()

    _load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("OPENROUTER_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    llm = ChatOpenAI(
        model=args.model,
        temperature=0.2,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )

    os.environ.setdefault("KMP_DISABLE_SHM", "1")
    os.environ.setdefault("KMP_USE_SHM", "0")
    os.environ.setdefault("KMP_SHM_AVAILABLE", "0")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    env = os.environ.copy()
    env.setdefault("PYTHONWARNINGS", "ignore")

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["mcp_server.py"],
        cwd=os.getcwd(),
        env=env,
    )

    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_resp = await session.list_tools()
                tools_obj = getattr(tools_resp, "tools", tools_resp)
                if isinstance(tools_obj, tuple):
                    tools_obj = tools_obj[0]
                if isinstance(tools_obj, dict) and "tools" in tools_obj:
                    tools_obj = tools_obj["tools"]
                tool_list = []
                for t in tools_obj:
                    if isinstance(t, dict):
                        tool_list.append(
                            {
                                "name": t.get("name"),
                                "description": t.get("description"),
                                "input_schema": t.get("inputSchema") or t.get("input_schema"),
                            }
                        )
                    else:
                        tool_list.append(
                            {
                                "name": getattr(t, "name", None),
                                "description": getattr(t, "description", None),
                                "input_schema": getattr(t, "inputSchema", None),
                            }
                        )

                system = (
                    "你是量化研究的数据清洗 agent。你必须使用 mcp_call 调用工具。\n"
                    "可用工具列表与 JSON schema：\n"
                    f"{json.dumps(tool_list, ensure_ascii=False)}\n"
                    "目标：\n"
                    "1) 先用 eda_summary、read_dict_pdf 和 sample_rows 获取摘要与样本\n"
                    "2) 产出清洗计划 JSON（包含 value_counts 透视关注点）\n"
                    "3) 调用 apply_clean_plan 执行\n"
                    "4) 调用 clean_summary 与 validate_clean 做校验\n"
                    "5) 产出 cleaning_report.md 与 schema.md，并用 write_text_file 写入 out/\n"
                    "关键要求：\n"
                    "- 对账龄区间，尽量输出 min_aging/max_aging 为干净数值\n"
                    "- 按 s_info_windcode、report_period、ann_dt 分组后，每个账龄区间保留一条记录\n"
                    "- 高质量要求：分析分类是否并列，谨慎使用 MIN_AGING/MAX_AGING，必要时标记需澄清\n"
                    "- 不要丢弃可映射的分类（如“半年以内”应映射到区间）\n"
                    "- 强调量化因子构造视角：优先保留可用于因子挖掘的信息，说明潜在因子思路\n"
                    "- action 只能使用: keep, drop, transform, normalize, clean, map\n"
                    "注意：不要臆断，标记需澄清项。\n"
                )

                user = {
                    "data_path": args.data,
                    "dict_path": args.dict_path,
                    "out_dir": args.out,
                }

                llm_input_path = os.path.join(args.out, "llm_input.json")
                os.makedirs(args.out, exist_ok=True)
                tool_trace: Dict[str, Any] = {"calls": []}
                prompt = ""

                def _save_llm_context() -> None:
                    with open(llm_input_path, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "system": system,
                                "prompt": prompt,
                                "tool_list": tool_list,
                                "tool_outputs": tool_trace,
                            },
                            f,
                            ensure_ascii=False,
                            indent=2,
                        )

                async def _mcp_call_raw(
                    tool_name: str, tool_args: Optional[Dict[str, Any]] = None
                ) -> str:
                    if tool_args is None:
                        tool_args = {}
                    if tool_name == "apply_clean_plan" and "plan_json" in tool_args:
                        plan_path = os.path.join(args.out, "clean_plan.json")
                        os.makedirs(args.out, exist_ok=True)
                        with open(plan_path, "w", encoding="utf-8") as f:
                            f.write(tool_args["plan_json"])
                        _log(f"clean plan saved: {plan_path}")
                        _log(f"clean plan json: {tool_args['plan_json']}")
                    result = await session.call_tool(tool_name, tool_args)
                    # Normalize MCP return to JSON-serializable dict
                    if hasattr(result, "content"):
                        content = result.content
                        if isinstance(content, list):
                            texts = []
                            for item in content:
                                text = getattr(item, "text", None)
                                texts.append(text if text is not None else str(item))
                            content = "\n".join(texts)
                        if isinstance(content, str):
                            try:
                                payload = json.loads(content)
                            except Exception:
                                payload = {"content": content}
                        else:
                            payload = {"content": content}
                    elif isinstance(result, dict):
                        payload = result
                    else:
                        payload = {"result": str(result)}
                    tool_trace["calls"].append(
                        {"tool": tool_name, "args": tool_args, "output": payload}
                    )
                    _save_llm_context()
                    return json.dumps(payload, ensure_ascii=False)

                @tool("mcp_call")
                async def mcp_call(tool_name: str, tool_args: Optional[Dict[str, Any]] = None) -> str:
                    """Call MCP tools by name with JSON args. tool_args must be a dict."""
                    return await _mcp_call_raw(tool_name, tool_args)

                # Preload tool outputs so the LLM must see the data.
                eda_payload = await _mcp_call_raw("eda_summary", {"data_path": args.data})
                dict_payload = await _mcp_call_raw("read_dict_pdf", {"dict_path": args.dict_path})
                sample_payload = await _mcp_call_raw("sample_rows", {"data_path": args.data, "n": 100})

                prompt = (
                    "请按流程完成任务。\n"
                    f"参数：{json.dumps(user, ensure_ascii=False)}\n"
                    "若 data_path 或 dict_path 为空，工具会自动发现当前目录中的文件。\n"
                    "\n【必须阅读的输入】\n"
                    f"EDA摘要：{eda_payload}\n"
                    f"字典摘要：{dict_payload}\n"
                    f"随机样本100行：{sample_payload}\n"
                    "\n【输出格式要求】\n"
                    "A. 先输出“分析”段：基于样本/EDA/字典判断哪些字段最有因子价值，\n"
                    "   哪些分类可能非并列、哪些字段口径/质量需谨慎（尤其 MIN_AGING/MAX_AGING）。\n"
                    "B. 再输出“清洗计划JSON”：按既定 schema 给出字段处理、映射、保留策略。\n"
                )
                _save_llm_context()
                _log(f"llm input saved: {llm_input_path}")

                if _USE_LANGGRAPH:
                    agent = create_react_agent(llm, tools=[mcp_call])
                else:
                    agent = initialize_agent(
                        tools=[mcp_call],
                        llm=llm,
                        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
                        verbose=False,
                    )

                _log("agent invoke start")
                try:
                    if _USE_LANGGRAPH:
                        result = await agent.ainvoke(
                            {"messages": [("system", system), ("user", prompt)]}
                        )
                        messages = result.get("messages", [])
                        final = messages[-1].content if messages else ""
                    else:
                        combined = system + "\n" + prompt
                        if hasattr(agent, "ainvoke"):
                            result = await agent.ainvoke({"input": combined})
                        else:
                            result = await asyncio.to_thread(agent.invoke, {"input": combined})
                        if isinstance(result, dict) and "output" in result:
                            final = result["output"]
                        else:
                            final = str(result)
                except Exception as invoke_exc:
                    _log(f"agent invoke failed: {invoke_exc}")
                    raise
                _log("agent invoke done")
                if not final:
                    _log("agent returned empty output")
                    print(json.dumps(result, ensure_ascii=False))
                else:
                    print(final)
                # Fallback: if agent didn't call apply_clean_plan, apply it here.
                plan_obj = _extract_json_block(final)
                plan_json = None
                if isinstance(plan_obj, dict):
                    if "plan_json" in plan_obj and isinstance(plan_obj["plan_json"], dict):
                        plan_json = json.dumps(plan_obj["plan_json"], ensure_ascii=False)
                    elif "columns" in plan_obj:
                        plan_json = json.dumps(plan_obj, ensure_ascii=False)
                if plan_json:
                    _log("applying plan_json fallback")
                    await _mcp_call_raw(
                        "apply_clean_plan",
                        {"plan_json": plan_json, "data_path": args.data, "out_dir": args.out},
                    )
                    clean_sum = await _mcp_call_raw(
                        "clean_summary", {"clean_path": os.path.join(args.out, "clean.csv")}
                    )
                    val_sum = await _mcp_call_raw(
                        "validate_clean", {"clean_path": os.path.join(args.out, "clean.csv")}
                    )
                    # Ask LLM to write reports based on summaries.
                    report_prompt = (
                        "请输出两个文档：\n"
                        "1) cleaning_report.md：清洗动作与理由，强调保留价值信息\n"
                        "2) schema.md：字段含义、口径、示例值、可用于因子构造的提示\n\n"
                        f"清洗计划：{plan_json}\n"
                        f"清洗后摘要：{clean_sum}\n"
                        f"校验结果：{val_sum}\n"
                    )
                    report_messages = [
                        ("system", "你是量化研究的数据清洗说明撰写者。输出 Markdown。"),
                        ("user", report_prompt),
                    ]
                    report_resp = await llm.ainvoke(report_messages)
                    report_text = report_resp.content if hasattr(report_resp, "content") else str(report_resp)
                    await _mcp_call_raw(
                        "write_text_file",
                        {"path": os.path.join(args.out, "cleaning_report.md"), "content": report_text},
                    )
                    await _mcp_call_raw(
                        "write_text_file",
                        {"path": os.path.join(args.out, "schema.md"), "content": report_text},
                    )
    except Exception as exc:
        # Suppress BrokenResourceError on shutdown if nothing else went wrong.
        if isinstance(exc, BrokenResourceError) or "BrokenResourceError" in repr(exc):
            _log("suppressed BrokenResourceError during shutdown")
            return
        _log(f"agent failed: {exc}")
        raise


if __name__ == "__main__":
    asyncio.run(main())
