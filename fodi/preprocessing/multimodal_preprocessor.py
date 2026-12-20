import dataclasses
from typing import Any, Optional, Dict, List
import numpy as np

from fodi.preprocessing.image_preprocessor import load_image, dummy_image_like
from fodi.preprocessing.text_preprocessor import InterleavedTextPreprocessor
from fodi.preprocessing.data_formatter import DataFormatter
from fodi.preprocessing.preprocessor_utils import TokenizedVisionData

from fodi.preprocessing.preprocessor_utils import TensorSpec


@dataclasses.dataclass
class MultimodalPreprocessor:
    """Preprocessor that combines text with various types of visual input """
    text_preprocessor: InterleavedTextPreprocessor
    image_preprocessor: Any = None
    multi_image_preprocessor: Any  = None
    _output_shapes: Optional[Dict[str, TensorSpec]] = None


    def __call__(
        self,
        messages,
        is_training=False,
        rng=None,
        image=None,
        image_group=None,
        weight=None,
        stored_labels=None,
    ):
        if sum([
            image is not None,
            image_group is not None
        ]) > 1:
            raise NotImplementedError("Multiple kinds of visual input")

        tokenized_data: Optional[TokenizedVisionData]
        if image is not None:
            if self.image_preprocessor is None:
                raise ValueError("This preprocessor does not support images")
            tokenized_data = self.image_preprocessor(image, is_training=is_training, rng=rng)
        elif image_group is not None:
            if self.multi_image_preprocessor is None:
                raise ValueError("This preprocessor does not support multi-image")
            tokenized_data = self.multi_image_preprocessor(
                image_group, is_training=is_training, rng=rng)
        else:
            tokenized_data = None

        if tokenized_data is None:
            example = self.text_preprocessor.tokenize_and_interleave(
                messages, [], weight=weight, stored_labels=stored_labels)
        elif isinstance(tokenized_data, (list, tuple)):
            assert image_group is not None
            multi_modal_pos_ids = (
                None if tokenized_data[0].position_ids is None
                else [tokenized_data[i].position_ids for i in range(len(tokenized_data))]
            )
            example = self.text_preprocessor.tokenize_and_interleave(
                messages,
                [tokenized_data[i].tokens for i in range(len(tokenized_data))],
                multi_modal_pos_ids,
                weight=weight,
                stored_labels=stored_labels,
            )
            if tokenized_data[0].image_masks is not None:
                example["image_masks"] = np.concatenate(
                    [tokenized_data[i].image_masks for i in range(len(tokenized_data))]
                )
            if tokenized_data[0].images is not None:
                all_crops = []
                pooled_patches_idx = []
                for i in range(len(tokenized_data)):
                    offset = sum(np.prod(x.shape[:2]) for x in all_crops)
                    pooled_idx_with_offset = np.where(
                        tokenized_data[i].token_pooling >= 0,
                        tokenized_data[i].token_pooling + offset,
                        tokenized_data[i].token_pooling,
                    )
                    pooled_patches_idx.append(pooled_idx_with_offset)
                    all_crops.append(tokenized_data[i].images)
                example["images"] = np.concatenate(all_crops)
                example["token_pooling"] = np.concatenate(pooled_patches_idx)
        else:
            example = self.text_preprocessor.tokenize_and_interleave(
                messages,
                [tokenized_data.tokens],
                None if tokenized_data.position_ids is None else [tokenized_data.position_ids],
                weight,
                stored_labels=stored_labels,
            )
            if tokenized_data.images is not None:
                example["images"] = tokenized_data.images
                # example["num_images"] = np.array([tokenized_data.images.shape[0]], dtype=np.int64)
            if tokenized_data.image_masks is not None:
                example["image_masks"] = tokenized_data.image_masks
            if tokenized_data.token_pooling is not None:
                example["token_pooling"] = tokenized_data.token_pooling
            if tokenized_data.low_res_token_pooling is not None:
                example["low_res_token_pooling"] = tokenized_data.low_res_token_pooling
            if tokenized_data.other_data is not None:
                example.update(tokenized_data.other_data)
        return example

    def get_output_shapes(self) -> Dict[str, TensorSpec]:
        if self._output_shapes is not None:
            return self._output_shapes
        specs = [
            x.get_output_shapes() for x in
            [self.image_preprocessor, self.multi_image_preprocessor]
            if x is not None
        ]
        spec = TensorSpec.max_dictionaries(*specs)
        max_seq_len = self.text_preprocessor.max_sequence_length
        if max_seq_len:
            if spec["tokens"].shape[0] > max_seq_len:
                raise ValueError(f"Max sequence length {spec['tokens'].shape[0]} is greater than preprocessor max token length {max_seq_len}")
            spec["tokens"] = TensorSpec([max_seq_len], np.int64)
        else:
            # Unknown since we don't have a bound on the number of tokens
            spec["tokens"] = TensorSpec([None], np.int64)
        self._output_shapes = spec
        return spec


@dataclasses.dataclass
class ExamplePreprocessor:
    """Preprocesses examples dictionaries as returned by our data loaders

    Includes loading the multi-modal data and formatting the text for the LLM
    """
    formatter: DataFormatter
    preprocessor: MultimodalPreprocessor
    for_inference: bool = False
    is_training: bool = False
    include_image: bool = False

    def get_output_shapes(self) -> Dict[str, TensorSpec]:
        return self.preprocessor.get_output_shapes()

    @property
    def tokenizer(self):
        return self.preprocessor.text_preprocessor.tokenizer

    def format_text(self, example, rng=np.random):
        """The formatter's messages for `example`, without decoding any pixels

        Reproduces exactly the text `__call__` tokenizes for the same `example` and `rng`
        (the formatter is the first rng consumer after the dataset, pixel augmentation draws
        come later), for tools that only need the answer text such as label store builders.
        Images are stood in for by zero-copy dummies of the right size (the formatter only
        reads `shape[:2]`, for point scaling).
        """
        example = dict(example)
        example.pop("token_label_store", None)
        if "image" in example and not isinstance(example["image"], (list, tuple)):
            example["image"] = dummy_image_like(example["image"])
        messages, _ = self.formatter(example, self.is_training, self.for_inference, rng)
        return messages

    def __call__(self, example, rng=np.random):
        example = dict(example)
        # Precomputed per-token labels of this example (see `fodi/data/label_store.py`),
        # attached by `DeterministicDataset`; popped so the formatter never sees it
        stored_labels = example.pop("token_label_store", None)
        image: Optional[np.ndarray] = None
        image_group: Optional[List[np.ndarray]] = None
        if "image" in example:
            is_image_group = isinstance(example["image"], (list, tuple))
            try:
                if is_image_group:
                    image_group = [load_image(x) for x in example["image"]]
                else:
                    image = load_image(example["image"])
            except Exception as e:
                e.add_note(f"Could not load image: {example['image']}")
                raise e
            if not is_image_group:
                # So the formatter can know the height/weight of the video
                example["image"] = image

        try:
            messages, formatter_metadata = self.formatter(example, self.is_training, self.for_inference, rng)
        except Exception as e:
            e.add_note(f"Error formatting example: {example}")
            raise e

        if isinstance(messages[0], list):
            # If there are multiple conversations for this example, shuffle their order
            # This might matter if we truncate the tokens to a max sequence length
            rng.shuffle(messages)

        try:
            out = self.preprocessor(
                messages, image=image,
                image_group=image_group, weight=example.get("weight"),
                rng=rng,
                is_training=self.is_training,
                stored_labels=stored_labels,
            )
        except Exception as e:
            e.add_note(f"Error preprocessing example: {example}")
            raise e

        if formatter_metadata is None:
            formatter_metadata = {}
        if image_group is not None:
            image_sizes = [(x.shape[1], x.shape[0]) for x in image_group]
            formatter_metadata["image_group_size"] = image_sizes
        elif image is not None:
            h, w = image.shape[:2]
            formatter_metadata["image_size"] = (w, h)

        if self.include_image:
            if image_group is not None:
                formatter_metadata["images"] = example["image"]
            elif image is not None:
                formatter_metadata["image"] = example["image"]
        if "metadata" in example or formatter_metadata:
            metadata = example.get("metadata", {})
            if formatter_metadata:
                metadata.update(formatter_metadata)
            out["metadata"] = metadata
        return out
