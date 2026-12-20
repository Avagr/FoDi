import dataclasses
import math
from typing import Optional, Any, List, Union, Dict

import numpy as np

from fodi.config import BaseConfig, D, DiffusionConfig, drop_removed_settings

ATTEND_ALL_SUBSEGMENT_ID = 10000

REMOVED_TEXT_PREPROCESSOR_SETTINGS = {"token_labeller_type": None}
"""`TextPreprocessorConfig` settings of the research code that saved configs still hold
(`drop_removed_settings`): the part-of-speech labeller of its structure-aware noisers"""


# Prompt section types

SEC_BOS = 0
SEC_PROMPT = 1
SEC_CLEAN_RESPONSE = 2
SEC_MULTIMODAL = 3
SEC_NOISE_RESPONSE = 100


def noised_runs(section_types: np.ndarray, in_subsegment: np.ndarray):
    """`(start, end)` of every maximal run of one noised section type inside the subsegment,
    i.e. of every copy of every response, in order"""
    noised = np.flatnonzero(in_subsegment & (section_types >= SEC_NOISE_RESPONSE))
    if len(noised) == 0:
        return []
    breaks = np.flatnonzero((np.diff(noised) != 1) | (np.diff(section_types[noised]) != 0))
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks + 1, [len(noised)]])
    return [(int(noised[s]), int(noised[e - 1]) + 1) for s, e in zip(starts, ends)]


def build_subsegment_pos_ids(subsegments: np.ndarray, text_section_types: np.ndarray):
    """Position ids of text: the clean text of every subsegment is numbered consecutively and
    every noised copy mirrors the positions of the clean tokens it duplicates, the last
    `len(copy)` clean tokens of its subsegment in front of it (the response it copies, with
    its EOS padding and the prompt tail that shares its first block). The copies take no
    positions of their own, so the clean text of a later turn continues the count."""
    position_ids = np.zeros_like(subsegments, dtype=np.int32)
    clean = text_section_types < SEC_NOISE_RESPONSE
    for subsegment_id in np.unique(subsegments):
        in_subsegment = subsegments == subsegment_id
        clean_indices = np.flatnonzero(in_subsegment & clean)
        position_ids[clean_indices] = np.arange(len(clean_indices), dtype=np.int32)
        for start, end in noised_runs(text_section_types, in_subsegment):
            mirrored = clean_indices[clean_indices < start][-(end - start):]
            if len(mirrored) != end - start:
                raise ValueError(
                    f"A noised copy of {end - start} tokens follows only {len(mirrored)} clean "
                    f"tokens of its subsegment: a copy mirrors the response in front of it")
            position_ids[start:end] = position_ids[mirrored]
    return position_ids


@dataclasses.dataclass
class MessageWeight(BaseConfig):
    """How to weight a message"""

    weight: Optional[float] = None
    """Scale by weights by this much"""

    root_subsegments: Optional[bool] = None
    """Divide by 1/sqrt(n_subsegments)"""

    root_length: Optional[bool] = None
    """Divide by 2/sqrt(n_loss_tokens)"""

    def with_overrides(self, other: Union[None, float, 'MessageWeight']) -> 'MessageWeight':
        if other is None:
            return self
        if isinstance(other, (int, float)):
            return MessageWeight(
                weight=other, root_subsegments=self.root_subsegments, root_length=self.root_length)
        return MessageWeight(
            weight=self.weight if other.weight is None else other.weight,
            root_subsegments=self.root_subsegments if other.root_subsegments is None else other.root_subsegments,
            root_length=self.root_length if other.root_length is None else other.root_length,
        )


@dataclasses.dataclass
class TextPreprocessorConfig(BaseConfig):


    max_answer_len: Optional[int] = None
    last_message_loss_only: bool = False
    max_text_tokens: Optional[str] = None
    loss_token_weighting: Optional[str] = None
    diffusion_config: Optional[DiffusionConfig] = None

    @classmethod
    def update_legacy_settings(cls, config: D) -> D:
        if config.get("diffusion_config") is not None:
            config.diffusion_config = DiffusionConfig.update_legacy_settings(config.diffusion_config)
        return drop_removed_settings(config, REMOVED_TEXT_PREPROCESSOR_SETTINGS, "mm_preprocessor")

    def build_text_preprocessor(self, tokenizer, max_seq_len):
        ignore_message_weights = False
        if self.loss_token_weighting == "root_subsegments":
            weighting = MessageWeight(root_subsegments=True)
        elif self.loss_token_weighting == "root_subsegments_root_tokens":
            weighting = MessageWeight(root_subsegments=True, root_length=True)
        elif self.loss_token_weighting == "uniform":
            # Every loss token gets weight 1: per-example/per-dataset message weights
            # are ignored too, unlike `None` which only drops the default scheme
            weighting = MessageWeight()
            ignore_message_weights = True
        elif self.loss_token_weighting is None:
            weighting = MessageWeight()
        else:
            raise NotImplementedError(self.loss_token_weighting)

        return InterleavedTextPreprocessor(
            tokenizer,
            self.max_text_tokens,
            max_seq_len,
            self.last_message_loss_only,
            self.max_answer_len,
            default_message_weight=weighting,
            ignore_message_weights=ignore_message_weights,
            diffusion_config=self.diffusion_config,
        )


@dataclasses.dataclass
class InterleavedTextPreprocessor:
    """
    Build tensor inputs from text that is interleaved with tokens from other modalities

    Supports multi-annotation data where we have many annotations for one multi-modal input.
    """
    tokenizer: Any = None
    max_text_tokens: Optional[int] = None
    max_sequence_length: Optional[int] = None
    last_message_loss_only: bool = False
    max_answer_len: int = None
    default_message_weight: Optional[MessageWeight] = dataclasses.field(default_factory=MessageWeight)
    ignore_message_weights: bool = False
    """Ignore per-example/per-dataset message weights so every loss token keeps weight 1"""
    diffusion_config: Optional[DiffusionConfig] = None

    def _num_alignment_excluded_tokens(self, text_token_ids: List[int], add_bos: bool) -> int:
        """Number of tokens accumulated so far that will not occupy text block positions
        under diffusion (BOS is excluded from the block layout; subclasses may also exclude
        e.g. vision placeholder markers that get replaced by multimodal tokens)."""
        return int(add_bos)

    def _label_fills(self, stored_labels) -> Dict[str, Any]:
        """Per-token "no label" value of every token label key (scalar, or a nested list
        for stored columns with a trailing shape)"""
        fills = {}
        if stored_labels is not None:
            fills.update({c.name: c.fill_row() for c in stored_labels.columns})
        return fills

    @staticmethod
    def _label_fill_block(n: int, fill, template: np.ndarray) -> np.ndarray:
        """`n` fill entries shaped and typed like the tokens of `template`"""
        return np.full((n,) + template.shape[1:], fill, dtype=template.dtype)

    def tokenize_message(self, message_list: List[str], weight, add_bos=True, add_last_eos=True,
                         stored_labels=None, reserved_tokens: int = 0):
        """Tokenize one conversation

        `stored_labels` (an `ExampleLabels`, see `fodi/data/label_store.py`) adds one
        `token_label_<column>` channel per stored column, looked up per assistant message
        by its text; prompt tokens, EOS/padding and unmatched answers get the column fill.

        With a `diffusion_config` every assistant message is padded with EOS to the block
        grid and, when it has loss, followed by its noised copies, which have the loss, the
        labels and the `SEC_CLEAN_RESPONSE` type: every assistant message of a training
        conversation unless `last_message_loss_only`, none of a conversation that ends on a
        user turn (a prompt for inference, whose earlier answers are context). A turn whose
        copies would not fit `max_sequence_length` next to the `reserved_tokens` of the
        example outside this text (its image tokens, earlier annotations) is dropped with
        the turns after it, unless it is the first turn with loss.
        """

        do_diffusion = self.diffusion_config is not None
        loss_mask = []
        section_types = []
        text_token_ids = []
        fills = self._label_fills(stored_labels)
        token_labels = {k: [] for k in fills}
        label_dtypes = {}
        if stored_labels is not None:
            label_dtypes = {c.name: c.np_dtype for c in stored_labels.columns}

        if add_bos:
            bos = self.tokenizer.bos_token_id or self.tokenizer.eos_token_id
            text_token_ids = [bos]
            loss_mask = [0.0]
            section_types = [SEC_BOS]
            for k, v in token_labels.items():
                v.append(fills[k])
        # A conversation that ends on a user turn is a prompt for inference: under diffusion
        # its earlier answers are context without noised copies or loss
        for_inference = len(message_list) % 2 == 1
        token_budget = None
        if do_diffusion and self.max_sequence_length:
            token_budget = self.max_sequence_length - reserved_tokens
        turn_start = 0
        for msg_ix, message in enumerate(message_list):
            if msg_ix % 2 == 0:
                turn_start = len(text_token_ids)
            message_ids = self.tokenizer.encode(message)
            is_model_response = msg_ix % 2 == 1
            is_last = msg_ix == len(message_list) - 1
            has_loss = is_model_response and (not self.last_message_loss_only or is_last)
            if do_diffusion and for_inference:
                has_loss = False
            is_response = has_loss if do_diffusion else is_model_response
            # Under diffusion every response ends on the block grid, in training and in the
            # prompts the trained model is decoded from; with `last_message_loss_only` only
            # the trained one does and the earlier ones are plain context like the prompts
            pads_to_grid = do_diffusion and is_model_response and (
                has_loss or not self.last_message_loss_only)

            if stored_labels is not None:
                if is_response:
                    values = stored_labels.lookup(message, message_ids)
                    for col in stored_labels.columns:
                        # `.tolist()`: `list + ndarray` would broadcast instead of concatenating
                        token_labels[col.name].extend(values[col.name].tolist())
                else:
                    for col in stored_labels.columns:
                        token_labels[col.name].extend([fills[col.name]] * len(message_ids))

            if is_model_response and (add_last_eos or msg_ix != len(message_list) - 1):
                message_ids.append(self.tokenizer.eos_token_id)
                for k, v in token_labels.items():
                    v.append(fills[k])

            if is_model_response and self.max_answer_len:
                # The labels of this message are the tail of every channel, so drop only
                # as many entries as tokens are truncated
                n_drop = len(message_ids) - self.max_answer_len
                message_ids = message_ids[:self.max_answer_len]
                if n_drop > 0:
                    for k, v in token_labels.items():
                        token_labels[k] = v[:-n_drop]

            message_section_type = [SEC_CLEAN_RESPONSE if is_response else SEC_PROMPT] * len(message_ids)
            message_loss_mask = [has_loss] * len(message_ids)

            text_token_ids += message_ids

            if pads_to_grid:
                # Pad to block size with EoS. Tokens that don't take part in the text block
                # layout (BoS, vision markers) are excluded from the alignment computation.
                pad_tokens_num = self.diffusion_config.block_size - len(
                    text_token_ids) % self.diffusion_config.block_size \
                    + self._num_alignment_excluded_tokens(text_token_ids, add_bos)
                pad_tokens_num = pad_tokens_num % self.diffusion_config.block_size
                text_token_ids += [self.tokenizer.eos_token_id] * pad_tokens_num
                for k, v in token_labels.items():
                    v.extend([fills[k]] * pad_tokens_num)

                message_loss_mask += [1.0 if has_loss else 0.0] * pad_tokens_num
                message_section_type += [SEC_CLEAN_RESPONSE if is_response else SEC_PROMPT] * pad_tokens_num

            if do_diffusion and has_loss:
                response_blocks_num = (len(message_ids) + pad_tokens_num + self.diffusion_config.block_size - 1
                                       ) // self.diffusion_config.block_size
                response_length = response_blocks_num * self.diffusion_config.block_size
                # These zeros cover the clean response (its tokens, then the padding) and the
                # prompt tail the first copy starts with. The clean response carries no loss
                clean_loss_mask = [0.0] * response_length
                # Repeat for noising
                message_loss_mask = clean_loss_mask + message_loss_mask
                response_tokens = text_token_ids[-response_length:].copy()
                for i in range(self.diffusion_config.num_noised_repetitions):
                    text_token_ids += response_tokens
                    for k, v in token_labels.items():
                        token_labels[k] += v[-response_length:]
                    if i > 0:
                        message_loss_mask += message_loss_mask[-response_length:]
                    message_section_type += [SEC_NOISE_RESPONSE + i] * response_length

            section_types += message_section_type
            loss_mask += message_loss_mask

            assert len(loss_mask) == len(text_token_ids) == len(section_types)
            assert all(len(v) == len(text_token_ids) for v in token_labels.values())

            if token_budget is not None and has_loss and len(text_token_ids) > token_budget \
                    and any(loss_mask[:turn_start]):
                # The collator would cut this turn's copies (and with them the complementary
                # noising of the whole row): drop the turn, its user message included, and
                # the turns after it. The conversation keeps its earlier turns with loss
                del text_token_ids[turn_start:], loss_mask[turn_start:], section_types[turn_start:]
                for v in token_labels.values():
                    del v[turn_start:]
                break

        # if self.diffusion_config is not None: # Commented out because it's only valid when training
        #     assert len(text_token_ids) % self.diffusion_config.block_size == int(add_bos), f"Text token ids length {len(text_token_ids)} is not divisible by block size {self.diffusion_config.block_size} with add_bos {add_bos}"

        text_token_ids = np.array(text_token_ids)

        loss_mask = np.array(loss_mask, dtype=np.float32)
        section_types = np.array(section_types, dtype=np.int32)
        token_labels = {k: np.array(v, dtype=label_dtypes.get(k)) for k, v in token_labels.items()}
        if weight.root_length:
            # Only the noised copies count: under ar_diffusion the next-token weights of the
            # clean response then leave the copies' weights those of the plain diffusion layout
            counted = loss_mask
            if do_diffusion:
                counted = loss_mask * (section_types >= SEC_NOISE_RESPONSE)
            if counted.sum() > 0:
                loss_mask *= 2 / np.sqrt(counted.sum())
        if weight.weight is not None:
            loss_mask *= weight.weight
        return text_token_ids, loss_mask, section_types, token_labels

    def tokenize_message_list(
            self,
            message_list: Union[List[str], List[List[str]]],
            n_mm_tokens: int,
            num_images: int = 1,
            weights: List[MessageWeight] = None,
            stored_labels=None,
    ):
        """Handle multi-annotation data where we have many annotations for one multi-modal input"""
        assert len(message_list) > 0, "Given empty messages"
        fills = self._label_fills(stored_labels)
        # Multi-annotation data where we have many annotations for one multi-modal input
        before_ids = []
        after_ids = []
        before_losses = []
        after_losses = []
        before_subsegments = []
        after_subsegments = []
        before_section_types = []
        after_section_types = []
        before_token_labels = {}
        after_token_labels = {}
        n_tokens = 0
        for message_set_ix, message_tuple in enumerate(message_list):
            add_bos = message_set_ix == 0
            weight = weights[message_set_ix]
            text_ids, text_loss, section_types, token_labels = self.tokenize_message(
                message_tuple, weight, add_bos=add_bos,
                # add_last_eos=False TODO May break multi-turn dialogue
                stored_labels=stored_labels,
                reserved_tokens=n_mm_tokens + n_tokens,
            )
            is_prompt = text_ids == self.tokenizer.image_prompt_token_id
            n_prompts = is_prompt.sum()
            if n_prompts == 1:
                image_idx = np.argmax(is_prompt)
                s, e = image_idx, image_idx + 1
            elif n_prompts == 0 and add_bos:
                s, e = 1, 1
            elif n_prompts == 0:
                s, e = 0, 0
            else:
                raise NotImplementedError("Multi-message with multi images")

            if text_loss[e] != 0:
                raise ValueError("Must have a non-loss token after MM data")
            if self.max_sequence_length and message_set_ix != 0:
                loss_tokens = text_loss != 0
                if self.diffusion_config is not None:
                    # Under ar_diffusion the clean response carries weights too; without a
                    # noised copy token the annotation is no use to the diffusion loss
                    loss_tokens &= section_types >= SEC_NOISE_RESPONSE
                if (n_mm_tokens + n_tokens + np.argmax(loss_tokens)) >= self.max_sequence_length:
                    # This example would get no loss tokens anyway
                    break
            n_tokens += len(text_ids)
            before_ids.append(text_ids[:s])
            after_ids.append(text_ids[e:])
            before_losses.append(text_loss[:s])
            after_losses.append(text_loss[e:])
            before_subsegments.append(np.full(s, ATTEND_ALL_SUBSEGMENT_ID, dtype=np.int32))
            after_subsegments.append(np.full(len(text_ids[e:]), message_set_ix, dtype=np.int32))
            before_section_types.append(section_types[:s])
            after_section_types.append(section_types[e:])
            for k, v in token_labels.items():
                if k not in before_token_labels:
                    before_token_labels[k] = []
                    after_token_labels[k] = []
                before_token_labels[k].append(v[:s])
                after_token_labels[k].append(v[e:])
            if self.max_text_tokens and (n_tokens >= self.max_text_tokens):
                break

        # Account for root_subsegments, we do this here so it does not account for
        # messages that were truncated
        for ix, weight in enumerate(weights[:len(before_ids)]):
            if weight.root_subsegments:
                before_losses[ix] /= math.sqrt(len(before_ids))
                after_losses[ix] /= math.sqrt(len(before_ids))

        # The image slots are typed arrays: a plain list would be float64 when empty
        # (text-only multi-annotation examples) and turn every channel to float
        text_token_ids = np.concatenate([
            np.concatenate(before_ids),
            np.full(num_images, self.tokenizer.image_prompt_token_id, dtype=before_ids[0].dtype),
            np.concatenate(after_ids),
            # [self.tokenizer.eos_token_id],
        ])
        text_subsegments = np.concatenate([
            np.concatenate(before_subsegments),
            np.full(num_images, ATTEND_ALL_SUBSEGMENT_ID, dtype=np.int32),
            np.concatenate(after_subsegments),
            # after_subsegments[-1][-1:]  # for EOS
        ])
        text_loss_masks = np.concatenate([
            np.concatenate(before_losses),
            np.zeros(num_images, dtype=np.float32),
            np.concatenate(after_losses),
            # [0]  # for EOS
        ])
        text_section_types = np.concatenate([
            np.concatenate(before_section_types),
            np.full(num_images, SEC_MULTIMODAL, dtype=np.int32),
            np.concatenate(after_section_types),
            # after_section_types[-1][-1:]  # for EOS
        ])

        text_token_labels = {}
        for k in before_token_labels.keys():
            before = np.concatenate(before_token_labels[k])
            text_token_labels[k] = np.concatenate([
                before,
                self._label_fill_block(num_images, fills.get(k, -1), before),
                np.concatenate(after_token_labels[k]),
                # after_token_labels[k][-1:]  # for EOS
            ])
        return text_token_ids, text_loss_masks, text_subsegments, text_section_types, text_token_labels

    def tokenize_and_interleave(
            self,
            message_list: Union[List[str], List[List[str]]],
            multi_modal_tokens: List[np.ndarray],
            multi_modal_pos_ids: Optional[List[np.ndarray]] = None,
            weight: Optional[float] = None,
            stored_labels=None,
    ) -> Dict[str, np.ndarray]:
        """
        Build a batch by interleaving the text tokens from tokenizing `message_list` and the
        multi-modal tokens from `multi_modal_tokens`

        `tokenizer.IMAGE_PROMPT` is used to show where the MM tokens should be inserted, if it is
        not present the MM tokens are inserted right after BOS

        If `message_list` is a list of lists, the batch is assumed to contain multiply-annotated
        MM data. The batch will include tokens from all messages but the MM tokens only once, and
        `subsegment_id` will indicate how to cross-attend between the tokens. Attending between
        tokens before the MM tokens will be allowed, but attending between tokens after the MM
        tokens will not.
        """
        if self.ignore_message_weights:
            weight = None
        fills = self._label_fills(stored_labels)
        n_mm_tokens = sum(len(x) for x in multi_modal_tokens)
        if isinstance(message_list[0], str):
            weight = self.default_message_weight.with_overrides(weight)
            text_token_ids, text_loss_masks, text_section_types, text_token_labels = self.tokenize_message(
                message_list, weight, stored_labels=stored_labels, reserved_tokens=n_mm_tokens)
            text_subsegments = None
            for_inference = len(message_list) % 2 == 1
        else:
            if not isinstance(weight, (list, tuple)):
                weight = [self.default_message_weight.with_overrides(weight)] * len(message_list)
            else:
                weight = [self.default_message_weight.with_overrides(x) for x in weight]
            if len(message_list) == 1:
                text_token_ids, text_loss_masks, text_section_types, text_token_labels = self.tokenize_message(
                    message_list[0], weight[0], stored_labels=stored_labels, reserved_tokens=n_mm_tokens)
                text_subsegments = None
                for_inference = len(message_list[0]) % 2 == 1
            else:
                text_token_ids, text_loss_masks, text_subsegments, text_section_types, text_token_labels = self.tokenize_message_list(
                    message_list, n_mm_tokens,
                    0 if multi_modal_tokens is None else len(multi_modal_tokens),
                    weight, stored_labels=stored_labels,
                )
                for_inference = False

        if len(multi_modal_tokens) > 0:
            mm_idx = np.argwhere(text_token_ids == self.tokenizer.image_prompt_token_id)
            if len(mm_idx) == 0:
                if multi_modal_tokens is not None:
                    # Assume mm data should go right after BOS
                    mm_idx = [1] * len(multi_modal_tokens)
            else:
                mm_idx = mm_idx[:, 0]
                if self.diffusion_config is not None and \
                        np.any(text_section_types[:mm_idx[-1]] >= SEC_NOISE_RESPONSE):
                    raise ValueError(
                        "An image comes after a noised copy: the copies in front of it would "
                        "not mirror the positions of their response (`build_subsegment_pos_ids` "
                        "numbers the text after the last image), images belong to the first turn")
        else:
            mm_idx = []

        is_multi_annotated = text_subsegments is not None
        if text_subsegments is None and self.diffusion_config is not None:
            # The diffusion layout numbers positions per subsegment so that the noised copies
            # mirror their responses (`build_subsegment_pos_ids`). Without diffusion a single
            # conversation keeps consecutive positions, the ones AR `generate` uses: as a
            # subsegment of its own, BOS would share position 0 with the first text token of
            # a row without images
            text_subsegments = np.array([ATTEND_ALL_SUBSEGMENT_ID] + [0] * len(text_token_ids[1:]))

        mm_tokens = []
        mm_loss_masks = []
        mm_subsegments = None if text_subsegments is None else []
        mm_section_types = []
        mm_position_ids = []
        mm_token_labels = {k: [] for k in text_token_labels.keys()}
        on = 0
        on_pos = 0
        for i, token_ix in enumerate(mm_idx):
            mm_tokens.append(text_token_ids[on:token_ix])
            mm_loss_masks.append(text_loss_masks[on:token_ix])
            mm_section_types.append(text_section_types[on:token_ix])
            for k in text_token_labels.keys():
                mm_token_labels[k].append(text_token_labels[k][on:token_ix])
            if text_subsegments is not None:
                mm_subsegments.append(text_subsegments[on:token_ix])
            if multi_modal_pos_ids is not None:
                assert len(multi_modal_tokens[-1]) == len(multi_modal_pos_ids[-1])
                mm_position_ids.append(np.arange(on_pos, on_pos + len(mm_tokens[-1])))
                on_pos += len(mm_tokens[-1])

            vision_tokens = multi_modal_tokens[i]
            mm_tokens.append(vision_tokens)
            mm_loss_masks.append(np.zeros_like(vision_tokens))
            mm_section_types.append(np.full([len(vision_tokens)], SEC_MULTIMODAL))
            for k in text_token_labels.keys():
                mm_token_labels[k].append(self._label_fill_block(
                    len(vision_tokens), fills.get(k, -1), text_token_labels[k]))
            if text_subsegments is not None:
                mm_subsegments.append(np.full([len(vision_tokens)], text_subsegments[token_ix]))
            if multi_modal_pos_ids is not None:
                if self.diffusion_config is not None:
                    raise RuntimeError("Not supported for diffusion")
                mm_position_ids.append(multi_modal_pos_ids[i] + on_pos)
                on_pos += multi_modal_pos_ids[i].max() + 1
            if text_token_ids[token_ix] == self.tokenizer.image_prompt_token_id:
                on = token_ix + 1  # Skip over the image prompt token
            else:
                on = token_ix

        mm_tokens.append(text_token_ids[on:])
        mm_loss_masks.append(text_loss_masks[on:])
        mm_section_types.append(text_section_types[on:])

        for k in text_token_labels.keys():
            mm_token_labels[k].append(text_token_labels[k][on:])

        if text_subsegments is not None:
            mm_subsegments.append(text_subsegments[on:])
            n_pre_mm_tokens = sum(len(x) for x in mm_tokens[:-1])
            if not mm_position_ids:
                mm_position_ids = [np.arange(n_pre_mm_tokens)]
                on_pos = n_pre_mm_tokens
            mm_position_ids.append(on_pos + build_subsegment_pos_ids(text_subsegments[on:], text_section_types[on:]))
        elif mm_position_ids:
            if self.diffusion_config is not None:
                raise RuntimeError("Not supported for diffusion")
            mm_position_ids.append(np.arange(on_pos, on_pos + len(mm_tokens[-1])))
        else:  # Single dialogue turn, no special multimodal pos given
            total_nonmasked_tokens = 0
            total_tokens = 0
            for x in mm_section_types:
                total_nonmasked_tokens += (x < SEC_NOISE_RESPONSE).sum()
                total_tokens += len(x)
            mm_position_ids = [np.arange(total_nonmasked_tokens)]
            if total_nonmasked_tokens < total_tokens:
                mm_position_ids.append(mm_position_ids[-1][total_nonmasked_tokens - total_tokens:])

        mm_tokens = np.concatenate(mm_tokens)
        mm_loss_masks = np.concatenate(mm_loss_masks)
        mm_position_ids = np.concatenate(mm_position_ids)
        mm_section_types = np.concatenate(mm_section_types)
        mm_token_labels = {k: np.concatenate(v) for k, v in mm_token_labels.items()}
        if mm_subsegments is not None:
            mm_subsegments = np.concatenate(mm_subsegments)

        target_tokens = mm_tokens
        input_tokens = mm_tokens
        if self.diffusion_config is None:
            if not for_inference:
                target_tokens = mm_tokens[1:]
                input_tokens = mm_tokens[:-1]
                mm_loss_masks = mm_loss_masks[1:]
                mm_section_types = mm_section_types[:-1]
                mm_token_labels = {k: v[:-1] for k, v in mm_token_labels.items()}
                if mm_subsegments is not None:
                    mm_subsegments = mm_subsegments[:-1]
                if is_multi_annotated:
                    # The targets for subsegments in the middle need to end with EOS,
                    # currently they end with whatever starts the next segment
                    target_tokens = np.copy(target_tokens)
                    for i in range(len(message_list)):
                        subsegment_mask = mm_subsegments == i
                        if not np.any(mm_subsegments == i):
                            assert (self.max_text_tokens or self.max_sequence_length) and i != 0
                            # Message skipped due hitting `self.max_text_tokens`
                            break
                        segment_end = np.argwhere(mm_subsegments == i)[-1, 0]
                        target_tokens[segment_end] = self.tokenizer.eos_token_id
                        assert mm_subsegments[segment_end - 1] == i
                        assert mm_loss_masks[segment_end - 1] != 0
                        mm_loss_masks[segment_end] = mm_loss_masks[segment_end - 1]

                if mm_loss_masks[-1] == 0:
                    raise RuntimeError("EOS should not be masked")
                mm_position_ids = mm_position_ids[:-1]
            else:
                # Presumably doing inference, but give a dummy target anyway for consistency
                assert mm_tokens[-1] != self.tokenizer.eos_token_id
                target_tokens = np.pad(mm_tokens[1:], [0, 1], constant_values=0)

        out = {
            "input_tokens": input_tokens,
            "target_tokens": target_tokens,
            "loss_masks": mm_loss_masks,
            "position_ids": mm_position_ids,
            "section_types": mm_section_types,
        }
        if mm_subsegments is not None:
            out["subsegment_ids"] = mm_subsegments

        for k, v in mm_token_labels.items():
            out[f"token_label_{k}"] = v

        # Some sanity checks
        if not all(len(v) == len(input_tokens) for v in out.values()):
            raise RuntimeError("Length mismatch")
        special_tokens = np.array([
            self.tokenizer.image_end_token_id,
            self.tokenizer.image_start_token_id,
            self.tokenizer.image_col_token_id,
            self.tokenizer.image_patch_token_id,
            self.tokenizer.image_low_res_token_id,
        ])[None, :]
        if np.any(target_tokens[mm_loss_masks != 0][:, None] == special_tokens):
            raise RuntimeError("A special token had a loss")
        return out
