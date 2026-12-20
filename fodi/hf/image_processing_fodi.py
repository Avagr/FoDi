"""Image processor of FoDi

An image becomes a low-resolution overview crop and a grid of overlapping high-resolution
crops, cut into ViT patches, plus, for every image token of the prompt, the patches that the
model pools into it. The crops stay uint8; the model normalizes them.
"""
from typing import Optional, Union

import numpy as np
import PIL.Image
import torch
import torchvision.transforms
from PIL import ImageOps
from torchvision.transforms import InterpolationMode
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_processing_utils import BaseImageProcessor
from transformers.image_utils import ImageInput, make_flat_list_of_images


def to_rgb_array(image) -> np.ndarray:
    """`(H, W, 3)` uint8 pixels of a PIL image or of an array that already has that form"""
    if isinstance(image, PIL.Image.Image):
        image = image.convert("RGB")
        try:
            image = ImageOps.exif_transpose(image)
        except Exception:
            # A corrupt EXIF block: the training code left such images as they are
            pass
        return np.array(image)
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(f"Expected a PIL image or a (H, W, 3) uint8 array, got {image.dtype} {image.shape}")
    return image


def resize(image: np.ndarray, size: list[int]) -> np.ndarray:
    """Bilinear resize of `(H, W, 3)` uint8 pixels, without antialiasing"""
    pixels = torch.permute(torch.from_numpy(image), [2, 0, 1])
    resized = torchvision.transforms.Resize(size, InterpolationMode.BILINEAR, antialias=False)(pixels)
    resized = torch.clip(resized, 0, 255).to(torch.uint8)
    return torch.permute(resized, [1, 2, 0]).numpy()


def select_tiling(h: int, w: int, patch_size: int, max_num_crops: int) -> np.ndarray:
    """Rows and columns of the grid of at most `max_num_crops` crops of side `patch_size` that
    fits an image of `h` by `w` pixels best"""
    tilings = []
    for i in range(1, max_num_crops + 1):
        for j in range(1, max_num_crops + 1):
            if i * j <= max_num_crops:
                tilings.append((i, j))
    # sort so argmin and argmax favour smaller tilings in the event of a tie
    tilings.sort(key=lambda x: (x[0] * x[1], x[0]))
    candidate_tilings = np.array(tilings, dtype=np.int32)
    candidate_resolutions = candidate_tilings * patch_size

    # How much the image has to be scaled to fit each tiling exactly
    original_size = np.stack([h, w], dtype=np.float32)
    required_scale = np.min(candidate_resolutions.astype(np.float32) / original_size, axis=-1, keepdims=True)
    if np.all(required_scale < 1):
        # Every tiling downscales the image: take the one that downscales it the least
        ix = np.argmax(required_scale)
    else:
        # Take the tiling that upscales the image the least
        required_scale = np.where(required_scale < 1.0, 10e9, required_scale)
        ix = np.argmin(required_scale)
    return candidate_tilings[ix]


def build_overlapping_crops(
    image: np.ndarray, max_crops: int, overlap_margins: list[int], crop_size: int, patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut an image into a grid of overlapping crops

    :return: `(num_crops, crop_size, crop_size, 3)` crops, and for every patch of the resized
        image the crops were cut from, `(patches high, patches wide)`, the index of the patch
        of the crops that shows it (the one outside the overlap margins)
    """
    left_margin, right_margin = overlap_margins
    total_margin_pixels = patch_size * (right_margin + left_margin)
    crop_patches = crop_size // patch_size
    crop_window_size = (crop_patches - (right_margin + left_margin)) * patch_size

    # The tiling is chosen as if the image and the crops had no margins
    tiling = select_tiling(
        max(image.shape[0] - total_margin_pixels, 1),
        max(image.shape[1] - total_margin_pixels, 1),
        crop_window_size,
        max_crops,
    )
    src = resize(image, [
        tiling[0] * crop_window_size + total_margin_pixels,
        tiling[1] * crop_window_size + total_margin_pixels,
    ])

    num_crops = tiling[0] * tiling[1]
    crop_arr = np.zeros([num_crops, crop_size, crop_size, 3], dtype=src.dtype)
    patch_idx_arr = np.zeros([num_crops, crop_patches, crop_patches], dtype=np.int32)
    on_crop = 0
    for i in range(tiling[0]):
        y0 = i * crop_window_size
        for j in range(tiling[1]):
            x0 = j * crop_window_size
            crop_arr[on_crop] = src[y0:y0 + crop_size, x0:x0 + crop_size]
            patch_idx = np.arange(crop_patches * crop_patches).reshape(crop_patches, crop_patches)
            patch_idx += on_crop * crop_patches * crop_patches
            # Mask the patches in the overlap with a neighbouring crop
            if i != 0:
                patch_idx[:left_margin, :] = -1
            if j != 0:
                patch_idx[:, :left_margin] = -1
            if i != tiling[0] - 1:
                patch_idx[-right_margin:, :] = -1
            if j != tiling[1] - 1:
                patch_idx[:, -right_margin:] = -1
            patch_idx_arr[on_crop] = patch_idx
            on_crop += 1

    # From crop by crop to the reading order of the resized image, without the masked patches
    patch_idx_arr = np.reshape(patch_idx_arr, [tiling[0], tiling[1], crop_patches, crop_patches])
    patch_idx_arr = np.transpose(patch_idx_arr, [0, 2, 1, 3])
    patch_idx_arr = np.reshape(patch_idx_arr, [-1])
    patch_idx_arr = patch_idx_arr[patch_idx_arr >= 0].reshape(
        src.shape[0] // patch_size,
        src.shape[1] // patch_size,
    )
    return crop_arr, patch_idx_arr


def pixels_to_patches(crops: np.ndarray, patch_size: int) -> np.ndarray:
    """`(num_crops, h, w, 3)` -> `(num_crops, num_patches, pixels_per_patch)`"""
    num_crops, h, w, c = crops.shape
    h_patches = h // patch_size
    w_patches = w // patch_size
    crops = np.reshape(crops, [num_crops, h_patches, patch_size, w_patches, patch_size, c])
    crops = np.transpose(crops, [0, 1, 3, 2, 4, 5])
    return np.reshape(crops, [num_crops, h_patches * w_patches, patch_size * patch_size * c])


def arrange_for_pooling(idx_arr: np.ndarray, pool_h: int, pool_w: int) -> np.ndarray:
    """Group a `(h, w)` grid of patch indices into `pool_h` by `pool_w` cells, `(h', w', cell)`,
    padding the border with -1"""
    h_pad = pool_h * ((idx_arr.shape[0] + pool_h - 1) // pool_h) - idx_arr.shape[0]
    w_pad = pool_w * ((idx_arr.shape[1] + pool_w - 1) // pool_w) - idx_arr.shape[1]
    idx_arr = np.pad(idx_arr, [[h_pad // 2, (h_pad + 1) // 2], [w_pad // 2, (w_pad + 1) // 2]],
                     mode="constant", constant_values=-1)
    h, w = idx_arr.shape[0] // pool_h, idx_arr.shape[1] // pool_w
    return idx_arr.reshape(h, pool_h, w, pool_w).transpose(0, 2, 1, 3).reshape(h, w, pool_h * pool_w)


class FoDiImageProcessor(BaseImageProcessor):
    """Cuts images into the crops and the pooling indices of the FoDi model

    :param image_size: side of a crop, the input size of the ViT
    :param patch_size: side of a ViT patch
    :param max_crops: most high-resolution crops of an image that is alone in its prompt
    :param max_multi_image_crops: the same for an image of a prompt with several images
    :param overlap_margins: patches at the two sides of a crop that overlap its neighbours
    :param pooling_size: patches (high, wide) pooled into one image token
    """
    model_input_names = ["pixel_values", "image_token_pooling"]

    def __init__(
        self,
        image_size: int = 378,
        patch_size: int = 14,
        max_crops: int = 24,
        max_multi_image_crops: int = 8,
        overlap_margins: list[int] = (4, 4),
        pooling_size: list[int] = (2, 2),
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.image_size = image_size
        self.patch_size = patch_size
        self.max_crops = max_crops
        self.max_multi_image_crops = max_multi_image_crops
        self.overlap_margins = list(overlap_margins)
        self.pooling_size = list(pooling_size)

    def preprocess(self, images: ImageInput, max_crops: Optional[Union[int, list[int]]] = None, **kwargs) -> BatchFeature:
        """
        :param max_crops: most high-resolution crops of every image, or one number for all.
            Default: `self.max_crops`
        :return: per image, in lists: `pixel_values`, the `(num_crops, num_patches,
            pixels_per_patch)` uint8 patches of the overview crop and of the high-resolution
            crops; `image_token_pooling`, `(num_image_tokens, cell)` patch indices of every
            image token, -1 for none; `image_grids`, the tokens high and wide of the overview
            and of the high-resolution part, `(4,)`
        """
        if kwargs:
            raise TypeError(f"Unexpected arguments: {sorted(kwargs)}")
        images = make_flat_list_of_images(images)
        if max_crops is None:
            max_crops = self.max_crops
        if isinstance(max_crops, int):
            max_crops = [max_crops] * len(images)
        if len(max_crops) != len(images):
            raise ValueError(f"{len(max_crops)} values of max_crops for {len(images)} images")

        pool_h, pool_w = self.pooling_size
        patches_per_crop = (self.image_size // self.patch_size) ** 2
        pixel_values, token_pooling, grids = [], [], []
        for image, image_max_crops in zip(images, max_crops):
            image = to_rgb_array(image)
            crops, patch_idx = build_overlapping_crops(
                image, image_max_crops, self.overlap_margins, self.image_size, self.patch_size)
            pooling_idx = arrange_for_pooling(patch_idx, pool_h, pool_w)
            h, w = pooling_idx.shape[:2]
            pooling_idx = pooling_idx.reshape([-1, pool_h * pool_w])

            # The overview crop goes first, so the patches of the other crops come after its own
            overview = resize(image, [self.image_size, self.image_size])
            crops = np.concatenate([overview[None], crops], 0)
            overview_idx = np.arange(patches_per_crop).reshape(
                self.image_size // self.patch_size, self.image_size // self.patch_size)
            overview_idx = arrange_for_pooling(overview_idx, pool_h, pool_w)
            overview_h, overview_w = overview_idx.shape[:2]
            overview_idx = overview_idx.reshape([-1, pool_h * pool_w])
            pooling_idx = np.where(pooling_idx >= 0, pooling_idx + patches_per_crop, -1)

            pixel_values.append(pixels_to_patches(crops, self.patch_size))
            token_pooling.append(np.concatenate([overview_idx, pooling_idx]).astype(np.int64))
            grids.append(np.array([overview_h, overview_w, h, w]))
        return BatchFeature({"pixel_values": pixel_values, "image_token_pooling": token_pooling, "image_grids": grids})


FoDiImageProcessor.register_for_auto_class()
