"""Cross-session request order: a frozen eager working set, then deterministic additions.

This is a wire-prefix compatibility ledger, not an availability or deferral policy.
Never insert/re-sort entries: extend the tuple at its tail for new built-in anchors.
Unlisted names sort AFTER all anchors; adding one cannot displace the eager prefix.
"""

from typing import Any


# Initial working-set order matches the retained October 2026 eager wire array.
# Keep absent/removed entries as tombstones so re-enabling one recovers its slot.
EAGER_TOOL_ORDER = (
    "browser_back", "browser_click", "browser_dialog", "browser_navigate",
    "browser_press", "browser_scroll", "browser_snapshot", "browser_type",
    "clarify", "delegate_task", "execute_code", "memory", "patch", "read_file",
    "search_files", "skill_manage", "skill_view", "skills_list", "terminal",
    "web_extract", "web_search", "write_file",
)
_TOOL_RANK = {name: rank for rank, name in enumerate(EAGER_TOOL_ORDER)}


def order_tool_definitions(tool_defs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order schemas without copying/changing their content or the input array.

    Unknown tools form a name-ordered extension suffix (not an append-only ledger).
    Progressive disclosure appends its bridges AFTER this eager array; session pins
    remain authoritative and must not be run through this fresh-build ordering.
    """
    def key(tool):
        name = (tool.get("function") or tool).get("name", "")
        return _TOOL_RANK.get(name, len(_TOOL_RANK)), name

    return sorted(tool_defs, key=key)
