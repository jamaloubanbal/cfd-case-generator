"""
Smoke test of the MCP server through a real MCP client (stdio): schema, prepare, generate
(with the path and overwrite guards), run, poll, review.  Needs OpenFOAM sourced and
pip install -e ".[mcp]".

    python scripts/mcp_smoke.py /tmp/cfdgen_mcp_ws
"""
import asyncio, json, os, sys, time
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

REPO = str(__import__("pathlib").Path(__file__).resolve().parent.parent)
ex = json.load(open(f"{REPO}/examples/backward_facing_step.json"))

def data(res):
    if res.is_error:
        return {"ERROR": res.content[0].text}
    return res.structured_content if res.structured_content is not None else json.loads(res.content[0].text)

async def main():
    env = dict(os.environ, CFDGEN_MCP_WORKSPACE=sys.argv[1])
    params = StdioServerParameters(command=f"{REPO}/.venv/bin/python", args=["-m", "app.mcp_server"], cwd=REPO, env=env)
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        tools = await s.list_tools(); print("tools:", [t.name for t in tools.tools])
        sc = data(await s.call_tool("analysis_schema", {})); print("schema keys:", list(sc))
        p = data(await s.call_tool("prepare_setup", {"analysis": ex["analysis"], "description": ex["description"]}))
        print("prepare: corrections", len(p["corrections"]), "not_rep", p["not_represented"], "checks", [c["level"] for c in p["checks"]])
        bad = data(await s.call_tool("generate_case", {"name": "../escape", "analysis": ex["analysis"]})); print("path guard:", bad)
        g = data(await s.call_tool("generate_case", {"name": "bfs", "analysis": ex["analysis"], "description": ex["description"]}))
        print("generate:", g.get("solver"), g.get("geometry"), len(g.get("files", [])), "files")
        again = data(await s.call_tool("generate_case", {"name": "bfs", "analysis": ex["analysis"]})); print("no overwrite:", again)
        st = data(await s.call_tool("start_run", {"name": "bfs"})); print("start:", st); rid = st["run_id"]
        t0 = time.time()
        while True:
            await asyncio.sleep(15)
            rs = data(await s.call_tool("run_status", {"run_id": rid}))
            print(f"  {time.time()-t0:4.0f}s", rs["status"], rs["phase"], rs["time"], rs["trend"], rs["residuals"].get("p"))
            if rs["status"] != "running" or time.time() - t0 > 480: break
        if rs["status"] == "running":
            print("stop:", data(await s.call_tool("stop_run", {"run_id": rid}))); await asyncio.sleep(5)
        rv = data(await s.call_tool("review_case", {"name": "bfs"}))
        print("review:", rv.get("verdict", rv), [ (c["name"], c["status"]) for c in rv.get("checks", [])])
        print("list:", data(await s.call_tool("list_cases", {})))
asyncio.run(main())
