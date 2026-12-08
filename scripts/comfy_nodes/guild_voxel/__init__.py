"""ComfyUI custom node: a structure voxel grid from an image of its slices (scripts/refine3d.py).

Install: copy this directory into the server's custom_nodes/ and restart it.

The image holds R slices of R x R pixels, TILE_COLS per row; slice i is grid x = i, pixel
(row, col) is grid (y, z), a pixel brighter than half is an occupied voxel. The output is the
dense VOXEL that VaeDecodeStructureTrellis2 produces and Trellis2ShapeStage takes
(comfy_extras/nodes_trellis2.py: data [batch, x, y, z], float 0/1).
"""

import torch
from comfy_api.latest import IO, ComfyExtension, Types
from typing_extensions import override

TILE_COLS = 8  # scripts/refine3d.py writes the same layout


class ImageToVoxel(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="GuildImageToVoxel",
            display_name="Image Slices To Voxel",
            category="model/trellis",
            inputs=[
                IO.Image.Input("image", tooltip=f"R slices of R x R, {TILE_COLS} per row, slice i = grid x."),
                IO.Combo.Input("resolution", options=["32", "64"], default="32"),
            ],
            outputs=[IO.Voxel.Output("voxel")],
        )

    @classmethod
    def execute(cls, image: torch.Tensor, resolution: str) -> IO.NodeOutput:
        r = int(resolution)
        rows = -(-r // TILE_COLS)
        if tuple(image.shape[1:3]) != (rows * r, TILE_COLS * r):
            raise ValueError(f"expected a {TILE_COLS * r}x{rows * r} slice image for R={r}, got {tuple(image.shape)}")
        occ = image[0, ..., 0] > 0.5
        tiles = occ.reshape(rows, r, TILE_COLS, r).permute(0, 2, 1, 3).reshape(rows * TILE_COLS, r, r)[:r]
        return IO.NodeOutput(Types.VOXEL(tiles.unsqueeze(0).float()))


class GuildVoxelExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [ImageToVoxel]


async def comfy_entrypoint() -> GuildVoxelExtension:
    return GuildVoxelExtension()
