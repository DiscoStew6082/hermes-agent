"""Wire-order contracts at progressive disclosure's production assembly boundary."""

from copy import deepcopy

from tools.tool_search import ToolSearchConfig, assemble_tool_defs


def _tool(name):
    return {"type": "function", "function": {
        "name": name, "description": f"Use {name}",
        "parameters": {"type": "object", "properties": {}},
    }}


def test_early_named_additions_leave_the_eager_working_set_in_place():
    """An early alphabetic addition must not displace the existing eager schemas.

    No registration/availability probes are needed: these are request-ready schemas,
    the input to the same assembly invoked last by get_tool_definitions().
    """
    cfg = ToolSearchConfig.from_raw({"enabled": "on", "defer": ["late_deferred"]})
    eager = [_tool(n) for n in ("browser_back", "read_file", "terminal", "write_file")]
    before = assemble_tool_defs(eager + [_tool("late_deferred")], config=cfg).tool_defs
    after = assemble_tool_defs(
        sorted(eager + [_tool("aaa_new_tool"), _tool("late_deferred")],
               key=lambda t: t["function"]["name"]), config=cfg,
    ).tool_defs
    assert after[:len(eager)] == before[:len(eager)] == eager
    assert after[len(eager)]["function"]["name"] == "aaa_new_tool"
    assert {t["function"]["name"] for t in after} == {
        *(t["function"]["name"] for t in before), "aaa_new_tool",
    }
    # Schema content must survive ordering unchanged; caller-owned inputs stay untouched.
    assert next(t for t in after if t["function"]["name"] == "aaa_new_tool") == _tool("aaa_new_tool")


def test_rebuild_order_is_independent_of_inventory_iteration_order():
    cfg = ToolSearchConfig.from_raw({"enabled": "off"})
    incoming = [_tool(n) for n in ("zzz_extension", "terminal", "aaa_extension", "read_file")]
    snapshot = deepcopy(incoming)
    first = assemble_tool_defs(incoming, config=cfg).tool_defs
    restarted = assemble_tool_defs(list(reversed(incoming)), config=cfg).tool_defs
    assert first == restarted
    assert [t["function"]["name"] for t in first] == [
        "read_file", "terminal", "aaa_extension", "zzz_extension",
    ]
    assert incoming == snapshot
