import logging
from dataclasses import dataclass, field, replace
from typing import Tuple, Optional

import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.fsdp import fully_shard

from fodi.config import ANY_VALUE, BaseConfig, D, drop_removed_settings
from fodi.nn.image_vit import VitConfig, SiglipVisionTransformer
from fodi.nn.llm import LlamaSwiGLU
from fodi.preprocessing.image_preprocessor import ImagePreprocessor
from fodi.torch_util import freeze_module

log = logging.getLogger(__name__)

REMOVED_VISION_BACKBONE_SETTINGS = {
    "image_pooling_2d": "attention_meanq",
    "image_projector": "mlp",
    "image_padding_embed": None,
    "use_deepstack": False,
    # Only read with `use_deepstack`
    "share_connector": ANY_VALUE,
}
"""`MolmoVisionBackboneConfig` settings of the research code that saved configs still hold
(`drop_removed_settings`): the connector pools with attention from the mean patch and
projects with an MLP"""


@dataclass
class MolmoVisionBackboneConfig(BaseConfig):
    """Vision ViT and the Image/Language Connector"""

    vit: VitConfig = field(default_factory=VitConfig)
    """The vision ViT"""

    pooling_attention_mask: bool = False
    """Use an attention mask when pooling instead setting masked embeddings to 0"""

    vit_layers: Tuple = (-1,)
    """What layers to use from the VIT"""

    skip_unused_layers: bool = True
    """Don't load layers we don't need from the ViT"""

    image_feature_dropout: float = 0.0
    """Dropout for image patch features"""

    connector_activation_checkpointing: bool = True
    """Allow activation checkpoint on the connector components"""

    compile_vit: Optional[str] = "blocks"
    """How to compile the ViT"""

    compile_connector: Optional[str] = "dynamic"

    normalize_on_gpu: bool = False
    """Run image normalization on the GPU
    
    Does this will allow image loading to keep the images in uint8 which will reduce 
    RAM/shared memory usage significantly
    """

    def __post_init__(self):
        self.vit_layers = tuple(self.vit_layers)  # type: ignore[assignment]

    def build_preprocessor(self):
        return ImagePreprocessor(
            image_patch_size=self.vit.image_patch_size,
            base_image_input_size=self.vit.image_default_input_size,
            normalize_on_gpu=self.normalize_on_gpu,
        )

    def build(self, llm_config, device):
        return MolmoVisionBackbone(self, llm_config, device)

    @classmethod
    def update_legacy_settings(cls, config: D) -> D:
        if "fix_image_padding" in config:
            assert config.image_padding_embed is None or config.fix_image_padding
            del config["fix_image_padding"]
        for k in ["residual_patch_features", "patch_residual", "patch_residual_thresh", "debug", "frame_embedding", "pool_size_embeds"]:
            if k in config:
                assert not config[k]
                del config[k]
        for k in ["image_pooling_h", "image_pooling_w"]:
            if k in config:
                assert config.pop(k) == 2
        config.vit = VitConfig.update_legacy_settings(config.vit)
        return drop_removed_settings(config, REMOVED_VISION_BACKBONE_SETTINGS, "vision_backbone")


class ImageProjectorMLP(nn.Module):
    """MLP used for the image projector"""

    def __init__(self, config, input_dim: int, dropout: float = 0.0, device=None):
        super().__init__()
        self.hidden_size = config.mlp_hidden_size if config.mlp_hidden_size is not None else config.mlp_ratio * config.d_model
        self.initializer_range = config.initializer_range

        self.w1 = nn.Linear(
            input_dim,
            self.hidden_size // 2,
            bias=False,
            device=device,
        )
        self.w2 = nn.Linear(
            self.hidden_size // 2,
            config.d_model,
            bias=False,
            device=device,
            )
        self.w3 = nn.Linear(
            input_dim,
            self.hidden_size // 2,
            bias=False,
            device=device,
        )
        # Activation function.
        self.act = LlamaSwiGLU()
        self.dropout = nn.Dropout(dropout)

    def reset_parameters(self):
        nn.init.normal_(self.w1.weight, std=self.initializer_range)
        nn.init.normal_(self.w2.weight, std=self.initializer_range)
        nn.init.normal_(self.w3.weight, std=self.initializer_range)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.w2(self.act(self.w1(x), self.w3(x)))
        x = self.dropout(x)
        return x


class MolmoVisionBackbone(nn.Module):
    def __init__(self, config: MolmoVisionBackboneConfig, llm_config, device=None):
        super().__init__()
        self.config = config
        self.image_preprocessor = config.build_preprocessor()

        self.image_pooling_2d, self.image_projector = self.build_connector(llm_config, device)
        self.image_feature_dropout = nn.Dropout(config.image_feature_dropout)

        self.vit_layers = []
        for layer in config.vit_layers:
            if layer >= 0:
                self.vit_layers.append(layer)
            else:
                self.vit_layers.append(config.vit.image_num_layers + layer)
        last_layer_needed = (max(self.vit_layers)+1)

        vit_cfg = self.config.vit
        if last_layer_needed < config.vit.image_num_layers:
            if self.config.skip_unused_layers:
                vit_cfg = replace(vit_cfg, image_num_layers=last_layer_needed)
                self.image_vit: SiglipVisionTransformer = vit_cfg.build(device)
            else:
                # We might need to keep the layers for checkpoint compatibility, but we
                # freeze them since unfrozen layers with no gradient confuses torch's distributed
                # optimizer checkpointer
                self.image_vit: SiglipVisionTransformer = vit_cfg.build(device)
                for block in self.image_vit.transformer.resblocks[last_layer_needed-1:]:
                    freeze_module(block)
        else:
            self.image_vit: SiglipVisionTransformer = vit_cfg.build(device)

        self.num_prefix_tokens = self.image_vit.num_prefix_tokens
        assert self.num_prefix_tokens in {0, 1}, "Only 0 or 1 prefix tokens are supported"

    def build_connector(self, llm_config, device):
        config = self.config
        vit_cfg = config.vit
        pool_dim = vit_cfg.image_emb_dim * len(config.vit_layers)

        from fodi.nn.image_vit import ViTMultiHeadDotProductAttention

        image_pooling_2d = ViTMultiHeadDotProductAttention(config.vit, input_dim=pool_dim)
        image_projector = ImageProjectorMLP(llm_config, vit_cfg.image_emb_dim, device=device)
        return image_pooling_2d, image_projector

    @classmethod
    def build(cls, config: MolmoVisionBackboneConfig, outut_dim, device=None) -> 'MolmoVisionBackbone':
        return MolmoVisionBackbone(config, outut_dim, device)

    def reset_connector_parameters(self):
        if self.image_pooling_2d is not None:
            self.image_pooling_2d.reset_parameters()
        self.image_projector.reset_parameters()

    def reset_parameters(self):
        self.reset_connector_parameters()
        self.image_vit.reset_parameters()

    def apply_fsdp2(self, **kwargs):
        self.image_vit.apply_fsdp2(**kwargs)
        if self.image_pooling_2d is not None:
            fully_shard(self.image_pooling_2d, **kwargs)
        fully_shard(self.image_projector, **kwargs)
        # For any remaining parameters in `self`
        fully_shard(self, **kwargs)

    def apply_activation_checkpointing(self):
        self.image_vit.apply_activation_checkpointing()
        if self.config.connector_activation_checkpointing:
            self.image_projector = checkpoint_wrapper(self.image_projector)
            if self.image_pooling_2d is not None:
                self.image_pooling_2d = checkpoint_wrapper(self.image_pooling_2d)

    def apply_compile(self, **kwargs):
        if self.config.compile_connector:
            if self.config.compile_connector == "dynamic":
                connect_kwargs = dict(kwargs, dynamic=True)
            elif self.config.compile_connector == "default":
                connect_kwargs = kwargs
            else:
                raise NotImplementedError(self.config.compile_connector)
            if self.image_pooling_2d is not None:
                self.image_pooling_2d.compile(**connect_kwargs)
            self.image_projector.compile(**connect_kwargs)
        if self.config.compile_vit == "blocks":
            for block in self.image_vit.transformer.resblocks:
                block.compile(**kwargs)
        elif self.config.compile_vit is not None:
            raise NotImplementedError(self.config.compile_vit)

    def get_connector_parameters(self):
        vit_params = set(self.image_vit.parameters())
        return (p for p in self.parameters() if p not in vit_params)

    def encode_image(self, images: torch.Tensor, crop_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        : param images: (batch_size, num_crops, num_patch, n_pixels)
        : param crop_mask: (batch_size, num_crops) bool, the crops to run through the ViT;
            the others (collator padding, which the token pooling never references) get
            zero features. Default: all crops.
        """
        B, T, N, D = images.shape
        images = images.view(B * T, N, D)
        flat_mask = None
        if crop_mask is not None:
            flat_mask = crop_mask.reshape(B * T)
            images = images[flat_mask]
        if self.config.normalize_on_gpu:
            images = self.image_preprocessor.normalize_image_tensor(images)
        image_features = self.image_vit(images)

        def scatter(features):
            # [n_selected, ...] -> [B*T, ...] with zeros for the skipped crops
            if flat_mask is None:
                return features
            full = features.new_zeros((B * T,) + tuple(features.shape[1:]))
            full[flat_mask] = features
            return full

        features = []
        for layer in self.vit_layers:
            features.append(image_features[layer])
        image_features = torch.cat(features, dim=-1)

        if self.num_prefix_tokens > 0:
            image_features = image_features[:, 1:]
        image_features = scatter(image_features).view(B, T, N, -1)
        return image_features

    def apply_connector(
        self,
        pooling_fn: nn.Module,
        projector_fn: nn.Module,
        image_features: torch.Tensor,
        pooled_patches_idx: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = image_features.shape[0]
        dim = image_features.shape[-1]
        valid = pooled_patches_idx >= 0

        # Use `pooled_patches_idx` to arange the features for image pooling
        batch_idx = torch.arange(pooled_patches_idx.shape[0], dtype=torch.long, device=pooled_patches_idx.device)
        batch_idx = torch.tile(batch_idx.view(batch_size, 1, 1), [1, pooled_patches_idx.shape[1], pooled_patches_idx.shape[2]])

        # Now [batch, num_high_res_features, pool_dim, dim]
        to_pool = image_features.reshape(batch_size, -1, dim)[batch_idx, torch.clip(pooled_patches_idx, 0)]
        to_pool = to_pool * valid.float()[:, :, :, None]
        to_pool = to_pool.reshape([-1, pooled_patches_idx.shape[-1], dim])
        if self.config.pooling_attention_mask:
            attn_mask = valid.reshape([-1, 1, 1, valid.shape[-1]])
        else:
            attn_mask = None

        if self.config.pooling_attention_mask:
            denom = valid.view(-1, to_pool.shape[-2]).float().sum(-1)
            denom = torch.where(denom == 0, 1, denom)
            query = to_pool.sum(-2, keepdim=True) / denom[:, None, None]
        else:
            query = to_pool.mean(-2, keepdim=True)
        pooled_features = pooling_fn(query, to_pool, attn_mask=attn_mask)

        pooled_features = pooled_features.reshape([batch_size, -1, pooled_features.shape[-1]])

        # MLP layer to map the feature.
        pooled_features = projector_fn(pooled_features)

        return pooled_features

    def forward(self, 
                images: torch.Tensor, 
                image_masks: torch.Tensor,
                pooled_patches_idx: torch.Tensor,
                crop_mask: Optional[torch.Tensor] = None,
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # image_features: (batch_size, num_crops(=num_image), num_patch, nximage_emb_dim)
        batch_size, num_image = images.shape[:2]
        image_features = self.encode_image(images, crop_mask)

        multiple_pooling = isinstance(pooled_patches_idx, (tuple, list))
        if not multiple_pooling:
            pooled_patches_idxs = [pooled_patches_idx]
        else:
            pooled_patches_idxs = pooled_patches_idx

        all_pooled_features = []
        for pooled_patches_idx in pooled_patches_idxs:
            valid_token = torch.any(pooled_patches_idx >= 0, -1)
            features = self.apply_connector(
                self.image_pooling_2d,
                self.image_projector,
                self.image_feature_dropout(image_features),
                pooled_patches_idx,
            )
            all_pooled_features.append((features, valid_token))

        if multiple_pooling:
            return all_pooled_features
        else:
            image_features_list, valid_token = all_pooled_features[0]
            return image_features_list.view(-1, image_features_list.shape[-1])[valid_token.flatten()]
