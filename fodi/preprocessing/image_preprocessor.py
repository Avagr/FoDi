import dataclasses
import warnings
from typing import Tuple, Optional

import PIL
from PIL import ImageFile, ImageOps

import numpy as np
import torch
import torchvision.transforms
from torchvision.transforms import InterpolationMode


def setup_pil():
    PIL.Image.MAX_IMAGE_PIXELS = None
    ImageFile.LOAD_TRUNCATED_IMAGES = True


def load_image(image_path):
    setup_pil()  # Call here so the setting is applied in multi-processing contexts
    if isinstance(image_path, PIL.Image.Image):
        # Avoid annoying palette transparency warnings filling up the logs
        with warnings.catch_warnings(record=True):
            image = image_path.convert("RGB")
        try:
            image = ImageOps.exif_transpose(image)
        except Exception:
            pass
        return np.array(image)
    elif isinstance(image_path, np.ndarray):
        assert len(image_path.shape) == 3, "Image should have 3 dimensions"
        assert image_path.shape[2] == 3, "Image should have 3 channels"
        assert image_path.dtype == np.uint8, "Image should have uint8 type"
        return image_path
    else:
        # Ignore image loading warning
        with warnings.catch_warnings(record=True):
            with open_image_file(image_path) as image:
                return load_image(image)


def open_image_file(image_path: str) -> PIL.Image.Image:
    """Open (but do not decode) an image file"""
    return PIL.Image.open(image_path)


# EXIF orientations that `ImageOps.exif_transpose` resolves with a 90 degree rotation
_TRANSPOSED_EXIF_ORIENTATIONS = (5, 6, 7, 8)


def _exif_orientation(image: PIL.Image.Image) -> Optional[int]:
    """The EXIF orientation tag, None when there is no EXIF block or it is corrupt (PIL
    raises e.g. `SyntaxError: not a TIFF file`), matching `load_image`, whose
    `exif_transpose` is best-effort and leaves such images untransposed"""
    try:
        return image.getexif().get(0x0112)
    except Exception:
        return None


def image_size(image_path) -> Tuple[int, int]:
    """(height, width) of the image as `load_image` would return it, reading only the header"""
    if isinstance(image_path, np.ndarray):
        return image_path.shape[0], image_path.shape[1]
    if isinstance(image_path, PIL.Image.Image):
        image = image_path
        w, h = image.size
        orientation = _exif_orientation(image)
    else:
        setup_pil()
        with warnings.catch_warnings(record=True):
            with open_image_file(image_path) as image:
                w, h = image.size
                orientation = _exif_orientation(image)
    if orientation in _TRANSPOSED_EXIF_ORIENTATIONS:
        w, h = h, w
    return h, w


def dummy_image_like(image_path) -> np.ndarray:
    """A zero-copy all-black uint8 array with the shape `load_image` would produce

    For code that only needs the image size (e.g. replaying the `DataFormatter` without
    decoding pixels); already-decoded arrays are returned as-is.
    """
    if isinstance(image_path, np.ndarray):
        return image_path
    h, w = image_size(image_path)
    return np.broadcast_to(np.zeros(3, dtype=np.uint8), (h, w, 3))


def siglip_resize_and_pad(
    image: np.ndarray,
    desired_output_size: Tuple[int, int],
    float32=True
) -> Tuple[np.ndarray, np.ndarray]:
    in_min = 0.0
    in_max = 255.0

    image = torch.permute(torch.from_numpy(image), [2, 0, 1])
    dtype = image.dtype
    if torch.is_floating_point(image):
        resized = torchvision.transforms.Resize(
            desired_output_size,
            InterpolationMode.BILINEAR,
            antialias=False,
        )(image)
        resized = torch.clip(resized, 0.0, 1.0).to(dtype)
    else:
        assert image.dtype == torch.uint8, "SigLIP expects float images or uint8 images, but got {}".format(image.dtype)
        resized = torchvision.transforms.Resize(
            desired_output_size,
            InterpolationMode.BILINEAR,
            antialias=False,
        )(image)
        resized = torch.clip(resized, 0, 255).to(dtype)

    if float32:
        resized = resized.to(torch.float32)
        resized = (resized - in_min) / (in_max - in_min)

    resized = torch.permute(resized, [1, 2, 0]).numpy()
    image_mask = np.ones_like(resized[:, :, 0], dtype=np.bool_)

    return resized, image_mask


def select_tiling(h, w, patch_size, max_num_crops):
    """Divide in image of size [w, h] in up to max_num_patches of size patch_size"""
    original_size = np.stack([h, w])  # [1, 2]
    tilings = []
    for i in range(1, max_num_crops + 1):
        for j in range(1, max_num_crops + 1):
            if i*j <= max_num_crops:
                tilings.append((i, j))
    # sort so argmin and argmax favour smaller tilings in the event of a tie
    tilings.sort(key=lambda x: (x[0]*x[1], x[0]))
    candidate_tilings = np.array(tilings, dtype=np.int32)  # [n_resolutions, 2]
    candidate_resolutions = candidate_tilings * patch_size  # [n_resolutions, 2]

    # How much we would need to scale the image to fit exactly in each tiling
    original_size = np.stack([h, w], dtype=np.float32)  # [1, 2]

    # The original size can be zero in rare cases if the image is smaller than the margin
    # In those cases letting the scale become infinite means the tiling is based on the
    # other side, or falls back to the smallest tiling
    with np.errstate(divide='ignore'):
        required_scale_d = candidate_resolutions.astype(np.float32) / original_size,
    required_scale = np.min(required_scale_d, axis=-1, keepdims=True)  # [n_resolutions, 1]
    if np.all(required_scale < 1):
        # We are forced to downscale, so try to minimize the amount of downscaling
        ix = np.argmax(required_scale)
    else:
        # Pick the resolution that required the least upscaling so that it most closely fits the image
        required_scale = np.where(required_scale < 1.0, 10e9, required_scale)
        ix = np.argmin(required_scale)
    return candidate_tilings[ix]


@dataclasses.dataclass
class ImagePreprocessor:
    """Preprocesses an image with the resizing and normalization of the SigLIP ViT"""
    image_patch_size: int = 14
    base_image_input_size: Tuple[int, int] = (336, 336)
    use_image_mask: bool = False
    normalize_on_gpu: bool = False


    def normalize_image_tensor(self, image: torch.FloatTensor):
        if image.dtype == torch.uint8:
            image = image.float() / 255.0
        return image * 2 - 1

    def normalize_image(self, image: np.ndarray):
        if self.normalize_on_gpu:
            return image
        return np.asarray(-1.0, dtype=np.float32) + image * np.asarray(2.0, dtype=np.float32)

    def resize_image(self, image, output_size, is_training, rng):
        return siglip_resize_and_pad(image, output_size, float32=not self.normalize_on_gpu)

    def build_single_crop(self, image, is_training, rng, image_size=None):
        image_size = image_size or self.base_image_input_size
        resized, resized_mask = self.resize_image(image, image_size, is_training, rng)
        resized = self.normalize_image(resized)
        if len(resized.shape) == 3:
            resized = np.expand_dims(resized, 0)
        resized_mask = np.expand_dims(resized_mask, 0)
        crop_patch_w = image_size[1] // self.image_patch_size
        crop_patch_h = image_size[0] // self.image_patch_size
        resize_idx = np.arange(crop_patch_w*crop_patch_h).reshape([crop_patch_h, crop_patch_w])
        if not self.use_image_mask:
            resized_mask = None
        return resized, resized_mask, resize_idx


    def build_overlapping_crops(self, image, is_training, rng, max_crops, overlap_margins):
        """Decompose an image into a set of overlapping crops

        :return crop_arr: [n_crops, h, w, 3] The crops
        :return mask_arr: [n_crops, h, w] The padding masks
        :return patch_idx: [overlap_patch_h, overlap_patch_w] For each patch in the resized image
                           the crops were extracted from, what patch in `crop_arr` it corresponds to
        """
        original_image_h, original_image_w = image.shape[:2]
        base_image_input_size = self.base_image_input_size
        image_patch_size = self.image_patch_size
        crop_size = base_image_input_size[0]
        assert base_image_input_size[0] == base_image_input_size[1]

        left_margin, right_margin = overlap_margins
        total_margin_pixels = image_patch_size*(right_margin + left_margin)  # pixels removed per dim
        crop_patches = base_image_input_size[0] // image_patch_size  # patches per crop dim
        crop_window_patches = crop_patches - (right_margin + left_margin)  # usable patches
        crop_window_size = crop_window_patches * image_patch_size
        crop_patch_w = base_image_input_size[1] // image_patch_size
        crop_patch_h = base_image_input_size[0] // image_patch_size
        original_image_h, original_image_w = image.shape[:2]
        crop_size = base_image_input_size[0]

        # Decide how to tile the image, to account for the overlap margins we compute the tiling
        # as if we had an image without the margins and were using a crop size without the margins
        tiling = select_tiling(
            max(original_image_h - total_margin_pixels, 1),
            max(original_image_w - total_margin_pixels, 1),
            crop_window_size,
            max_crops
        )
        src, img_mask = self.resize_image(
            image,
            [tiling[0]*crop_window_size+total_margin_pixels, tiling[1]*crop_window_size+total_margin_pixels],
            is_training,
            rng
        )
        src = self.normalize_image(src)

        # Now we have to split the image into crops, and track what patches came from
        # where in `patch_idx_arr`
        n_crops = tiling[0] * tiling[1]
        crop_arr = np.zeros([n_crops, crop_size, crop_size, 3], dtype=src.dtype)
        mask_arr = np.zeros([n_crops, crop_size, crop_size], dtype=img_mask.dtype)
        patch_idx_arr = np.zeros([n_crops, crop_patch_h, crop_patch_w], dtype=np.int32)
        on_crop = 0
        for i in range(tiling[0]):
            # Slide over `src` by `crop_window_size` steps, but extract crops of size `crops_size`
            # which results in overlapping crop windows
            y0 = i*crop_window_size
            for j in range(tiling[1]):
                x0 = j*crop_window_size
                crop_arr[on_crop] = src[y0:y0+crop_size, x0:x0+crop_size]
                mask_arr[on_crop] = img_mask[y0:y0+crop_size, x0:x0+crop_size]
                patch_idx = np.arange(crop_patch_w*crop_patch_h).reshape(crop_patch_h, crop_patch_w)
                patch_idx += on_crop * crop_patch_h * crop_patch_w

                # Mask out idx that are in the overlap region
                if i != 0:
                    patch_idx[:left_margin, :] = -1
                if j != 0:
                    patch_idx[:, :left_margin] = -1
                if i != tiling[0]-1:
                    patch_idx[-right_margin:, :] = -1
                if j != tiling[1]-1:
                    patch_idx[:, -right_margin:] = -1
                patch_idx_arr[on_crop] = patch_idx
                on_crop += 1

        # `patch_idx_arr` is ordered crop-by-crop, here we transpose `patch_idx_arr`
        # so it is ordered left-to-right order
        patch_idx_arr = np.reshape(
            patch_idx_arr,
            [tiling[0], tiling[1], crop_patch_h, crop_patch_w]
        )
        patch_idx_arr = np.transpose(patch_idx_arr, [0, 2, 1, 3])
        patch_idx_arr = np.reshape(patch_idx_arr, [-1])

        # Now get the parts not in the overlap region, so it should map each patch in `src`
        # to the correct patch it should come from in `crop_arr`
        patch_idx_arr = patch_idx_arr[patch_idx_arr >= 0].reshape(
            src.shape[0]//image_patch_size,
            src.shape[1]//image_patch_size,
            )
        if not self.use_image_mask:
            mask_arr = None
        return crop_arr, mask_arr, patch_idx_arr
