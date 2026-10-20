"""Fresh builder -> real chat-completions payload, including disclosure bypasses."""

import pytest


@pytest.mark.parametrize("enabled,skip", [("on", False), ("off", False), ("on", True)])
def test_fresh_tool_order_reaches_the_chat_completions_wire(monkeypatch, enabled, skip):
    import model_tools
    from agent.transports.chat_completions import ChatCompletionsTransport
    from tools.tool_search import ToolSearchConfig

    def schema(name):
        return {"type": "function", "function": {"name": name,
                "description": name, "parameters": {"type": "object", "properties": {}}}}

    inventory = [schema(n) for n in ("aaa_new_tool", "read_file", "terminal")]
    # Replace only the external inventory/selection inputs. All ordering, dynamic
    # schema processing, disclosure assembly and wire conversion are production code.
    monkeypatch.setattr(model_tools, "_select_tool_names", lambda *a, **kw: set())
    monkeypatch.setattr(model_tools.registry, "get_definitions", lambda *a, **kw: inventory)
    monkeypatch.setattr("tools.tool_search.load_config", lambda: ToolSearchConfig.from_raw({"enabled": enabled}))
    monkeypatch.setattr(model_tools, "_resolve_active_context_length", lambda: 262144)
    tools = model_tools.get_tool_definitions(skip_tool_search_assembly=skip)
    transport = ChatCompletionsTransport()
    payload = transport.build_kwargs(
        model="GLM-5.3-Flash-MLX-6bit-MTP",
        messages=[{"role": "user", "content": "Offline order check"}],
        tools=transport.convert_tools(tools),
    )
    assert [t["function"]["name"] for t in payload["tools"]] == [
        "read_file", "terminal", "aaa_new_tool",
    ]
    assert {t["function"]["name"] for t in inventory} == {
        t["function"]["name"] for t in payload["tools"]
    }
