import pytest

from comfy_workflow import ui_to_api

INFO = {
    "LoadImage": {
        "input": {"required": {"image": [["a.png"], {"image_upload": True}]}},
        "input_order": {"required": ["image"]},
    },
    "KSampler": {
        "input": {
            "required": {
                "model": ["MODEL"],
                "seed": ["INT", {"control_after_generate": True}],
                "steps": ["INT", {}],
                "sampler_name": [["euler", "dpm"]],
            }
        },
        "input_order": {"required": ["model", "seed", "steps", "sampler_name"]},
    },
    "Remesh": {
        "input": {
            "required": {
                "mesh": ["MESH"],
                "mode": [
                    "COMFY_DYNAMICCOMBO_V3",
                    {
                        "options": [
                            {"key": "solid", "inputs": {"required": {"fill": ["INT"], "qef": ["BOOLEAN"]}}},
                            {"key": "udf", "inputs": {"required": {}}},
                        ]
                    },
                ],
                "band": ["FLOAT"],
                "size": ["INT", {}],
            }
        },
        "input_order": {"required": ["mesh", "mode", "band", "size"]},
    },
}


def node(
    nid: int, kind: str, widgets: list[object], inputs: list[dict[str, object]] | None = None
) -> dict[str, object]:
    return {"id": nid, "type": kind, "mode": 0, "widgets_values": widgets, "inputs": inputs or []}


def test_widgets_links_and_extra_ui_values() -> None:
    wf = {
        "nodes": [
            node(1, "LoadImage", ["x.png", "image"]),
            node(2, "KSampler", [7, "fixed", 12, "euler"], [{"name": "model", "link": 10}]),
            node(
                3,
                "Remesh",
                ["solid", 20, False, 1.0, 512],
                [{"name": "mesh", "link": 11}, {"name": "size", "link": 12}],
            ),
            node(4, "Note", ["ignored"]),
        ],
        "links": [[10, 9, 0, 2, 0, "MODEL"], [11, 8, 0, 3, 0, "MESH"], [12, 1, 1, 3, 3, "INT"]],
    }
    api = ui_to_api(wf, INFO)
    assert api["1"]["inputs"] == {"image": "x.png"}
    assert api["2"]["inputs"] == {"model": ["9", 0], "seed": 7, "steps": 12, "sampler_name": "euler"}
    # linked "size" consumes its widget value but is sent as the link
    assert api["3"]["inputs"] == {
        "mesh": ["8", 0],
        "mode": "solid",
        "mode.fill": 20,
        "mode.qef": False,
        "band": 1.0,
        "size": ["1", 1],
    }
    assert "4" not in api


def test_leftover_values_and_bypassed_nodes_fail_loud() -> None:
    with pytest.raises(ValueError, match="left over"):
        ui_to_api({"nodes": [node(1, "KSampler", [1, "fixed", 2, "euler", "extra"])], "links": []}, INFO)
    muted = node(1, "LoadImage", ["x.png", "image"]) | {"mode": 4}
    with pytest.raises(ValueError, match="bypassed"):
        ui_to_api({"nodes": [muted], "links": []}, INFO)
    with pytest.raises(KeyError):
        ui_to_api({"nodes": [node(1, "Unknown", [])], "links": []}, INFO)
