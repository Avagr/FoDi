"""Configuration of the FoDi block-diffusion vision-language model"""
from transformers import PretrainedConfig


class FoDiConfig(PretrainedConfig):
    """Architecture and decoding constants of a FoDi model

    The language model is a Qwen3-style decoder (pre-norm RMSNorm, per-head QK norm, SwiGLU,
    RoPE, grouped-query attention). The vision tower is a SigLIP 2 ViT; the patch features of
    `vit_layers` are concatenated, pooled by attention and projected into the language model.
    The defaults are those of the 4B model.
    """
    model_type = "fodi"

    def __init__(
        self,
        hidden_size: int = 2560,
        num_hidden_layers: int = 36,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        intermediate_size: int = 9728,
        vocab_size: int = 151936,
        additional_vocab_size: int = 128,
        weight_tying: bool = True,
        rope_theta: float = 5_000_000.0,
        layer_norm_eps: float = 1e-6,
        vit_hidden_size: int = 1152,
        vit_intermediate_size: int = 4304,
        vit_num_hidden_layers: int = 25,
        vit_num_attention_heads: int = 16,
        vit_head_dim: int = 72,
        vit_layer_norm_eps: float = 1e-6,
        vit_layers: tuple = (24, 18),
        image_size: int = 378,
        image_patch_size: int = 14,
        image_patch_token_id: int = 151938,
        image_end_token_id: int = 151937,
        mask_token_id: int = 151669,
        block_size: int = 8,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        """
        :param intermediate_size: width of the SwiGLU MLP of a decoder layer and of the image
            projector (the input projection of the MLP is twice as wide)
        :param vocab_size: rows of the output head and of the main embedding table
        :param additional_vocab_size: rows of the second embedding table, the tokens added to
            the language model's vocabulary (the image tokens), which are never predicted
        :param weight_tying: the output head is the main embedding table
        :param vit_num_hidden_layers: ViT layers that are built, up to the last one in use
        :param vit_layers: the ViT layers whose patch features are used, in this order
        :param image_patch_token_id: the token whose embedding the image features are added to
        :param image_end_token_id: the token that closes a crop; the last one of a prompt ends
            its image part
        :param mask_token_id: the token of a position that is still to be decoded
        :param block_size: tokens decoded together, and the unit of the attention rule
        """
        # The standard `tie_word_embeddings` would have Transformers tie modules; the head
        # reads the embedding table directly instead (`weight_tying`)
        kwargs["tie_word_embeddings"] = False
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.vocab_size = vocab_size
        self.additional_vocab_size = additional_vocab_size
        self.weight_tying = weight_tying
        self.rope_theta = rope_theta
        self.layer_norm_eps = layer_norm_eps
        self.vit_hidden_size = vit_hidden_size
        self.vit_intermediate_size = vit_intermediate_size
        self.vit_num_hidden_layers = vit_num_hidden_layers
        self.vit_num_attention_heads = vit_num_attention_heads
        self.vit_head_dim = vit_head_dim
        self.vit_layer_norm_eps = vit_layer_norm_eps
        self.vit_layers = tuple(vit_layers)
        self.image_size = image_size
        self.image_patch_size = image_patch_size
        self.image_patch_token_id = image_patch_token_id
        self.image_end_token_id = image_end_token_id
        self.mask_token_id = mask_token_id
        self.block_size = block_size
        self.initializer_range = initializer_range


FoDiConfig.register_for_auto_class()
