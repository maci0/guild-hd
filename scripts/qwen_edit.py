"""Qwen-Image-Edit-2511 (Apache-2.0) instruction edit graph for a ComfyUI server.

Graph follows Comfy-Org's blueprints/image_edit_qwen_2511.json, with Comfy-Org's fp8mixed
weights and the Lightning 8-step LoRA from lightx2v/Qwen-Image-Edit-2511-Lightning (8 steps,
CFG 1.0, per the blueprint's settings table for that LoRA). FluxKontextImageScale scales the
input to the model's ~1 MP working size.
"""

from pathlib import Path

from comfy import Comfy

UNET = "qwen_image_edit_2511_fp8mixed.safetensors"  # Comfy-Org packaging; lightx2v "scaled" fp8 loads unscaled
LORA = "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
CLIP = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
VAE = "qwen_image_vae.safetensors"
STEPS = 8
CFG = 1.0
SHIFT = 3.1  # ModelSamplingAuraFlow, blueprint value
SEED = 42

# Shape-preserving remaster prompt for model renders (image-to-3D input).
PROP_PROMPT = (
    "Re-render this low-poly video game object as a high-detail, physically realistic 3D asset render. "
    "Keep exactly the same object, silhouette, proportions, parts, materials, colours and camera angle. "
    "Add fine, realistic surface detail that fits each material; add no new parts or decorations. "
    "Plain neutral grey background, soft even studio light, no shadows on the ground, no text."
)

# Layout-locked repaint of 2D art and textures (repaint.py); its gate rejects drift.
REPAINT_PROMPT = (
    "Repaint this image at high resolution with fine, sharp, realistic detail in the same painting style. "
    "Keep exactly the same composition, shapes, edges, colours, lighting and any text. "
    "Do not add, remove, move or rename anything."
)


def graph(image_name: str, prompt: str, seed: int = SEED, denoise: float = 1.0) -> dict[str, dict[str, object]]:
    enc = {"clip": ["clip", 0], "vae": ["vae", 0], "image1": ["scale", 0]}
    return {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
        "lora": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["unet", 0], "lora_name": LORA, "strength_model": 1.0},
        },
        "shift": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["lora", 0], "shift": SHIFT}},
        "norm": {"class_type": "CFGNorm", "inputs": {"model": ["shift", 0], "strength": 1.0}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP, "type": "qwen_image", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "img": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "scale": {"class_type": "FluxKontextImageScale", "inputs": {"image": ["img", 0]}},
        "pos": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": enc | {"prompt": prompt}},
        "neg": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": enc | {"prompt": ""}},
        "posr": {
            "class_type": "FluxKontextMultiReferenceLatentMethod",
            "inputs": {"conditioning": ["pos", 0], "reference_latents_method": "index_timestep_zero"},
        },
        "negr": {
            "class_type": "FluxKontextMultiReferenceLatentMethod",
            "inputs": {"conditioning": ["neg", 0], "reference_latents_method": "index_timestep_zero"},
        },
        "lat": {"class_type": "VAEEncode", "inputs": {"pixels": ["scale", 0], "vae": ["vae", 0]}},
        "ks": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["norm", 0],
                "positive": ["posr", 0],
                "negative": ["negr", 0],
                "latent_image": ["lat", 0],
                "seed": seed,
                "steps": STEPS,
                "cfg": CFG,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": denoise,
            },
        },
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["vae", 0]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": "qwen_edit"}},
    }


def edit(comfy: Comfy, src: Path, prompt: str, seed: int = SEED, denoise: float = 1.0) -> bytes:
    return comfy.run(graph(comfy.upload(src), prompt, seed, denoise), "save")
