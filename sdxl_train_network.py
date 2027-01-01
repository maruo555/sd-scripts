import argparse
from contextlib import nullcontext
import sys
from typing import List, Optional, Union

import torch
from accelerate import Accelerator
from library.device_utils import init_ipex, clean_memory_on_device

init_ipex()

from library import sdxl_model_util, sdxl_train_util, strategy_base, strategy_sd, strategy_sdxl
import library.args as args_util
import library.model_io as model_io
from library import maruo_training_config as maruo_config
from library.dataset import DatasetGroup, MinimalDataset
from library.sdxl_lora_training import ForwardInputs, SdxlLoraTraining
from library.training_run_weights import sample_args
import train_network
from library.utils import setup_logging

setup_logging()
import logging

logger = logging.getLogger(__name__)


class SdxlNetworkTrainer(train_network.NetworkTrainer):
    def __init__(self):
        super().__init__()
        self.vae_scale_factor = sdxl_model_util.VAE_SCALE_FACTOR
        self.is_sdxl = True

    def train(self, args):
        self.maruo_config = maruo_config.resolve_training_config(args)
        maruo_config.require_wired_features(self.maruo_config)
        session = SdxlLoraTraining(args, self.maruo_config) if self.maruo_config is not None else None
        self.training_session = session
        try:
            return super().train(args)
        except BaseException:
            if session is not None and session.output is not None and not session.output.finished:
                try:
                    session.finish("failed")
                except Exception:
                    logger.exception("Could not finalize failed run %s", session.run.directory)
            raise
        finally:
            self.training_session = None
            if session is not None and session.fast_paths is not None:
                session.fast_paths.close()

    def create_network(self, args, network_module, vae, text_encoder, unet, net_kwargs):
        config = getattr(self, "maruo_config", None)
        self._initial_lora_weights = None
        if config is None or not config.changes_training or not (config.values["te_mlp_fc_only"] or args.network_weights):
            return super().create_network(args, network_module, vae, text_encoder, unet, net_kwargs)
        network, self._initial_lora_weights = network_module.create_sdxl_training_network(
            args, text_encoder, unet, net_kwargs, te_mlp_fc_only=config.values["te_mlp_fc_only"]
        )
        return network

    def load_initial_network_weights(self, args, network):
        weights = self._initial_lora_weights
        if weights is None:
            return super().load_initial_network_weights(args, network)
        from library.te_training import load_initial_weights

        self._initial_lora_weights = None
        return load_initial_weights(network, weights, args)

    def prepare_network_optimizer_params(self, args, network, text_encoder_lr):
        config = getattr(self, "maruo_config", None)
        if config is not None and config.text_encoder_lrs is not None:
            return network.prepare_sdxl_optimizer_params(config.text_encoder_lrs, args.unet_lr, args.learning_rate)
        return super().prepare_network_optimizer_params(args, network, text_encoder_lr)

    def forward_backward(self, *args, **kwargs):
        session = self.training_session
        if session is None or session.bank is None or not session.bank.wants_item():
            return super().forward_backward(*args, **kwargs)
        session.capture = ForwardInputs()
        try:
            return super().forward_backward(*args, **kwargs)
        finally:
            session.capture = None

    @torch.no_grad()
    def score_promote_bank(
        self, items, args, accelerator, unet, text_encoders, noise_scheduler, weight_dtype,
        text_encoding_strategy, tokenize_strategy,
    ):
        total = 0.0
        count = 0
        for item in items:
            batch, noisy, target, timesteps, huber_c, weighting, tokens = item.materialize(accelerator.device, weight_dtype)
            conditions = self._batch_text_conditions(
                args, accelerator, batch, text_encoders, text_encoding_strategy, tokenize_strategy, weight_dtype,
                is_train=False, train_text_encoder=True, weighted_tokens=tokens,
            )
            with accelerator.autocast():
                prediction = self.call_unet(args, accelerator, unet, noisy, timesteps, conditions, batch, weight_dtype)
            loss = self._prediction_loss(args, batch, prediction, target, timesteps, weighting, huber_c, noise_scheduler, record=False)
            size = batch["loss_weights"].shape[0]
            total += loss.item() * size
            count += size
        return total / count

    def assert_extra_args(
        self,
        args,
        train_dataset_group: Union[DatasetGroup, MinimalDataset],
        val_dataset_group: Optional[DatasetGroup],
    ):
        sdxl_train_util.verify_sdxl_training_args(args)

        if args.cache_text_encoder_outputs:
            assert (
                train_dataset_group.is_text_encoder_output_cacheable()
            ), "when caching Text Encoder output, either caption_dropout_rate, shuffle_caption, token_warmup_step or caption_tag_dropout_rate cannot be used / Text Encoderの出力をキャッシュするときはcaption_dropout_rate, shuffle_caption, token_warmup_step, caption_tag_dropout_rateは使えません"

        assert (
            args.network_train_unet_only or not args.cache_text_encoder_outputs
        ), "network for Text Encoder cannot be trained with caching Text Encoder outputs / Text Encoderの出力をキャッシュしながらText Encoderのネットワークを学習することはできません"

        train_dataset_group.verify_bucket_reso_steps(32)
        if val_dataset_group is not None:
            val_dataset_group.verify_bucket_reso_steps(32)

    def load_target_model(self, args, weight_dtype, accelerator):
        (
            load_stable_diffusion_format,
            text_encoder1,
            text_encoder2,
            vae,
            unet,
            logit_scale,
            ckpt_info,
        ) = sdxl_train_util.load_target_model(args, accelerator, sdxl_model_util.MODEL_VERSION_SDXL_BASE_V1_0, weight_dtype)

        self.load_stable_diffusion_format = load_stable_diffusion_format
        self.logit_scale = logit_scale
        self.ckpt_info = ckpt_info

        # モデルに xformers とか memory efficient attention を組み込む
        model_io.replace_unet_modules(unet, args.mem_eff_attn, args.xformers, args.sdpa)
        if torch.__version__ >= "2.0.0":  # PyTorch 2.0.0 以上対応のxformersなら以下が使える
            vae.set_use_memory_efficient_attention_xformers(args.xformers)

        config = getattr(self, "maruo_config", None)
        if config is not None:
            unet.timestep_freq_shift = int(config.values["downscale_freq_shift"])
            unet.set_strict_fp16_norms(config.values["fp16_safe_norms_mode"] == "strict")

        return sdxl_model_util.MODEL_VERSION_SDXL_BASE_V1_0, [text_encoder1, text_encoder2], vae, unet

    def update_metadata(self, metadata, args):
        super().update_metadata(metadata, args)
        config = getattr(self, "maruo_config", None)
        if config is not None:
            metadata["ss_fp16_safe_norms_mode"] = config.values["fp16_safe_norms_mode"]
            if config.values.get("image_shuffle_seed") is not None:
                metadata["ss_image_shuffle_seed"] = str(config.values["image_shuffle_seed"])
            if config.values.get("noise_before_text_encoder"):
                metadata["ss_noise_before_text_encoder"] = "True"
            if config.values.get("adam_update_bound") == "te":
                metadata["ss_adam_update_bound"] = "te"
            if config.values.get("adam_unet_state_fp32") == "kv_up":
                metadata["ss_adam_unet_state_fp32"] = "kv_up"
            for key in ("unet_cuda_graph", "adam_unet_pack"):
                if config.values.get(key):
                    metadata[f"ss_{key}"] = "True"
            preset = config.values.get("adam_te_preset", "off")
            if preset != "off":
                metadata["ss_adam_te_preset"] = preset
            support = config.values.get("adam_variance_support", "off")
            if support != "off":
                metadata["ss_adam_variance_support"] = support
            for key in ("adam_te1_share_limit", "adam_te2_share_limit"):
                if config.values.get(key) is not None:
                    metadata[f"ss_{key}"] = str(config.values[key])

    def get_tokenize_strategy(self, args):
        return strategy_sdxl.SdxlTokenizeStrategy(args.max_token_length, args.tokenizer_cache_dir)

    def get_tokenizers(self, tokenize_strategy: strategy_sdxl.SdxlTokenizeStrategy):
        return [tokenize_strategy.tokenizer1, tokenize_strategy.tokenizer2]

    def get_latents_caching_strategy(self, args):
        latents_caching_strategy = strategy_sd.SdSdxlLatentsCachingStrategy(
            False, args.cache_latents_to_disk, args.vae_batch_size, args.skip_cache_check
        )
        return latents_caching_strategy

    def get_text_encoding_strategy(self, args):
        return strategy_sdxl.SdxlTextEncodingStrategy()

    def get_models_for_text_encoding(self, args, accelerator, text_encoders):
        return text_encoders + [accelerator.unwrap_model(text_encoders[-1])]

    def get_text_encoder_outputs_caching_strategy(self, args):
        if args.cache_text_encoder_outputs:
            return strategy_sdxl.SdxlTextEncoderOutputsCachingStrategy(
                args.cache_text_encoder_outputs_to_disk, None, args.skip_cache_check, is_weighted=args.weighted_captions
            )
        else:
            return None

    def cache_text_encoder_outputs_if_needed(
        self, args, accelerator: Accelerator, unet, vae, text_encoders, dataset: DatasetGroup, weight_dtype
    ):
        if args.cache_text_encoder_outputs:
            if not args.lowram:
                # メモリ消費を減らす
                logger.info("move vae and unet to cpu to save memory")
                org_vae_device = vae.device
                org_unet_device = unet.device
                vae.to("cpu")
                unet.to("cpu")
                clean_memory_on_device(accelerator.device)

            # When TE is not be trained, it will not be prepared so we need to use explicit autocast
            text_encoders[0].to(accelerator.device, dtype=weight_dtype)
            text_encoders[1].to(accelerator.device, dtype=weight_dtype)
            with accelerator.autocast():
                dataset.new_cache_text_encoder_outputs(text_encoders + [accelerator.unwrap_model(text_encoders[-1])], accelerator)
            accelerator.wait_for_everyone()

            text_encoders[0].to("cpu", dtype=torch.float32)  # Text Encoder doesn't work with fp16 on CPU
            text_encoders[1].to("cpu", dtype=torch.float32)
            clean_memory_on_device(accelerator.device)

            if not args.lowram:
                logger.info("move vae and unet back to original device")
                vae.to(org_vae_device)
                unet.to(org_unet_device)
        else:
            # Text Encoderから毎回出力を取得するので、GPUに乗せておく
            text_encoders[0].to(accelerator.device, dtype=weight_dtype)
            text_encoders[1].to(accelerator.device, dtype=weight_dtype)

    def call_unet(
        self,
        args,
        accelerator,
        unet,
        noisy_latents,
        timesteps,
        text_conds,
        batch,
        weight_dtype,
        indices: Optional[List[int]] = None,
    ):
        noisy_latents = noisy_latents.to(weight_dtype)  # TODO check why noisy_latents is not weight_dtype

        # get size embeddings
        orig_size = batch["original_sizes_hw"]
        crop_size = batch["crop_top_lefts"]
        target_size = batch["target_sizes_hw"]
        embs = sdxl_train_util.get_size_embeddings(orig_size, crop_size, target_size, accelerator.device).to(weight_dtype)

        # concat embeddings
        encoder_hidden_states1, encoder_hidden_states2, pool2 = text_conds
        vector_embedding = torch.cat([pool2, embs], dim=1).to(weight_dtype)
        text_embedding = torch.cat([encoder_hidden_states1, encoder_hidden_states2], dim=2).to(weight_dtype)

        if indices is not None and len(indices) > 0:
            noisy_latents = noisy_latents[indices]
            timesteps = timesteps[indices]
            text_embedding = text_embedding[indices]
            vector_embedding = vector_embedding[indices]

        session = self.training_session
        if session is not None and session.unet_graph is not None:
            return session.unet_graph(noisy_latents, timesteps, text_embedding, vector_embedding)
        noise_pred = unet(noisy_latents, timesteps, text_embedding, vector_embedding)
        return noise_pred

    def sample_images(self, accelerator, args, epoch, global_step, device, vae, tokenizer, text_encoder, unet):
        from library.sampling import should_sample_images
        from library.training_run_control import preserve_python_rng

        config = getattr(self, "maruo_config", None)
        run = self.training_session.run if self.training_session is not None else None
        isolate_rng = run is not None and config is not None and config.changes_training
        with preserve_python_rng() if isolate_rng and should_sample_images(args, epoch, global_step) else nullcontext():
            sdxl_train_util.sample_images(accelerator, sample_args(args, run), epoch, global_step, device,
                                         vae, tokenizer, text_encoder, unet)


def setup_parser() -> argparse.ArgumentParser:
    parser = train_network.setup_parser()
    sdxl_train_util.add_sdxl_training_arguments(parser)
    maruo_config.add_training_arguments(parser)
    return parser


def parse_training_args(parser, argv=None):
    """Use the upstream TOML/CLI merge, retaining the ordinary parser for other trainers."""
    argv = list(sys.argv[1:] if argv is None else argv)
    for token in argv:
        if token.startswith("--"):
            maruo_config.reject_retired(token.partition("=")[0], "command line")

    args = parser.parse_args(argv)
    args_util.verify_command_line_training_args(args)
    args = args_util.read_config_from_file(args, parser, argv=argv)
    custom_options = maruo_config.OPTIONS.keys() & vars(args).keys()
    if custom_options and args.network_module != "networks.lora":
        raise ValueError(f"{sorted(custom_options)}: custom SDXL options require --network_module networks.lora")
    return args


if __name__ == "__main__":
    parser = setup_parser()

    args = parse_training_args(parser)

    trainer = SdxlNetworkTrainer()
    trainer.train(args)
