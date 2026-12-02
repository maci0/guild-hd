"""Convert a ComfyUI UI workflow (the JSON the editor saves) to the HTTP API prompt format.

The UI stores each node's widget values as a positional list; the API wants named inputs.
Names and order come from the server's /object_info for the same ComfyUI build, so the
mapping is exact for that build:

  - widget inputs are consumed in `input_order` (required, then optional);
  - an input fed by a link still consumes its widget slot (converted widgets keep a value);
  - an INT whose options carry `control_after_generate`, or an input with an upload button
    (`image_upload` etc.), is followed by one extra UI value;
  - a COMFY_DYNAMICCOMBO_V3 value is followed by the chosen option's own widgets, sent as
    "<combo>.<sub>".

Note and MarkdownNote nodes are dropped; every other node, preview nodes included (they pass
images through in this build), is kept. Muted or bypassed nodes (mode != 0) are rejected.
"""

from typing import Any

UI_ONLY = {"Note", "MarkdownNote"}
UPLOAD_FLAGS = ("image_upload", "audio_upload", "video_upload", "file_upload")
WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COLOR", "COMFY_DYNAMICCOMBO_V3", "LOAD_3D"}

Json = dict[str, Any]


def _is_widget(spec: list[Any]) -> bool:
    kind = spec[0]
    return isinstance(kind, list) or kind in WIDGET_TYPES or kind == "COMBO"


def _spec(info: Json, name: str) -> list[Any]:
    for group in ("required", "optional"):
        if name in info["input"].get(group, {}):
            return list(info["input"][group][name])
    raise KeyError(name)


def _take_widgets(names: list[str], info_inputs: Json, values: list[Any], linked: set[str], out: Json) -> None:
    """Consume `values` for widget `names` (in order) into out[name]."""
    for name in names:
        spec = list(info_inputs[name])
        if not _is_widget(spec):
            continue
        if not values:
            raise ValueError(f"widget values ran out at {name!r}")
        value = values.pop(0)
        if name not in linked:
            out[name] = value
        opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
        if spec[0] == "INT" and opts.get("control_after_generate"):
            values.pop(0)  # "fixed"/"randomize" UI control value
        if any(opts.get(flag) for flag in UPLOAD_FLAGS) and values:
            values.pop(0)  # the upload button's placeholder value ("image", ...)
        if spec[0] == "COMFY_DYNAMICCOMBO_V3":
            option = next(o for o in opts["options"] if o["key"] == value)
            sub_inputs = option["inputs"].get("required", {}) | option["inputs"].get("optional", {})
            sub: Json = {}
            _take_widgets(list(sub_inputs), sub_inputs, values, set(), sub)
            for k, v in sub.items():
                out[f"{name}.{k}"] = v


def ui_to_api(workflow: Json, object_info: Json) -> Json:
    links = {link[0]: (str(link[1]), link[2]) for link in workflow["links"]}
    prompt: Json = {}
    for node in workflow["nodes"]:
        kind = node["type"]
        if kind in UI_ONLY:
            continue
        if node.get("mode", 0) != 0:
            raise ValueError(f"node {node['id']} ({kind}) is muted or bypassed; resolve it in the editor")
        if kind not in object_info:
            raise KeyError(f"node type {kind!r} unknown to this ComfyUI build")
        info = object_info[kind]
        inputs: Json = {}
        linked = set()
        for slot in node.get("inputs", []):
            if slot.get("link") is not None:
                inputs[slot["name"]] = list(links[slot["link"]])
                linked.add(slot["name"])
        order = info.get("input_order", {})
        names = list(order.get("required", [])) + list(order.get("optional", []))
        all_inputs = info["input"].get("required", {}) | info["input"].get("optional", {})
        if isinstance(node.get("widgets_values"), dict):
            raise TypeError(f"node {node['id']} ({kind}) stores widgets by name; not supported")
        values = list(node.get("widgets_values") or [])
        _take_widgets(names, all_inputs, values, linked, inputs)
        if values:
            raise ValueError(f"node {node['id']} ({kind}): {len(values)} widget values left over: {values}")
        prompt[str(node["id"])] = {"class_type": kind, "inputs": inputs}
    return prompt
