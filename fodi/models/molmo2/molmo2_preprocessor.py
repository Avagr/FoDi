import dataclasses
from omegaconf import OmegaConf

from fodi.config import ANY_VALUE, D, drop_removed_settings
from fodi.preprocessing.multicrop_preprocessor import MultiCropConfig
from fodi.preprocessing.multimodal_preprocessor import MultimodalPreprocessor
from fodi.preprocessing.text_preprocessor import TextPreprocessorConfig

REMOVED_PREPROCESSOR_SETTINGS = {"video": ANY_VALUE}
"""`Molmo2PreprocessorConfig` settings of the research code that saved configs still hold
(`drop_removed_settings`): this release has no video preprocessing"""

OLD_LAYOUT_SETTINGS = ("image", "max_answer_len", "last_message_loss_only", "max_text_tokens",
                       "loss_token_weighting")
"""What this release reads of a config from before the video settings got a block of their
own, where they sit next to these"""


@dataclasses.dataclass
class Molmo2PreprocessorConfig(TextPreprocessorConfig):
    """Molmo2 preprocessor configuration"""

    image: MultiCropConfig = dataclasses.field(default_factory=MultiCropConfig)

    @classmethod
    def update_legacy_settings(cls, config: D) -> D:
        if "max_frames" in config:
            config = OmegaConf.create({key: config[key] for key in OLD_LAYOUT_SETTINGS})
        config = drop_removed_settings(config, REMOVED_PREPROCESSOR_SETTINGS, "mm_preprocessor")
        if config.get("image") is not None:
            config.image = MultiCropConfig.update_legacy_settings(config.image)
        return TextPreprocessorConfig.update_legacy_settings(config)

    def build(self, tokenizer, image_preprocessor, max_sequence_length=None) -> MultimodalPreprocessor:
        if self.image is not None:
            image, multi_image = self.image.build_image_preprocessor(
                tokenizer, image_preprocessor)
        else:
            image, multi_image = None, None
        return MultimodalPreprocessor(
            text_preprocessor=self.build_text_preprocessor(tokenizer, max_sequence_length),
            image_preprocessor=image,
            multi_image_preprocessor=multi_image,
        )
