"""Match flattened image patches to placeholders in a complete teacher row."""

import hashlib
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ImageCut:
    """One image and its token span in the combined prompt and response."""

    offset: int
    length: int
    pixel_values: torch.Tensor
    image_grid_thw: torch.Tensor
    content_hash: str


def cut_row_images(
    ids: list[int],
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor,
    *,
    image_token_id: int,
    spatial_merge_size: int,
) -> list[ImageCut]:
    """Split patches in grid order and require an exact, contiguous span per image."""
    if spatial_merge_size <= 0:
        raise ValueError("spatial_merge_size must be positive")
    area = spatial_merge_size**2
    sizes = []
    for t, h, w in image_grid_thw.tolist():
        if min(t, h, w) <= 0 or t * h * w % area:
            raise ValueError("image grid must yield a non-empty integral token span")
        sizes.append(t * h * w)
    if len(pixel_values) != sum(sizes):
        raise ValueError("pixel_values length does not match image_grid_thw")
    at = [i for i, token in enumerate(ids) if token == image_token_id]
    if len(at) != sum(sizes) // area:
        raise ValueError("image token count does not match image_grid_thw")

    cuts = []
    patch = token = 0
    for i, size in enumerate(sizes):
        length = size // area
        offset = at[token]
        if at[token + length - 1] != offset + length - 1:
            raise ValueError("image token span must be contiguous")
        pixels = pixel_values[patch : patch + size]
        grid = image_grid_thw[i : i + 1]
        # Include geometry and dtype so identical bytes with different interpretations cannot collide.
        digest = hashlib.sha256(f"{grid.tolist()}:{pixels.dtype}:{tuple(pixels.shape)}".encode())
        digest.update(pixels.detach().cpu().contiguous().view(torch.uint8).numpy())
        cuts.append(ImageCut(offset, length, pixels, grid, digest.hexdigest()))
        token += length
        patch += size
    return cuts
