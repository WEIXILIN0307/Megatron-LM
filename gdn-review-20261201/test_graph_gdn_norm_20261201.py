from dataclasses import replace
from functools import partial

import torch

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
    get_transformer_block_with_experimental_attention_variant_spec,
)
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.pipeline_parallel.fine_grained_activation_offload import ChunkOffloadHandler
from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.module import Float16Module
from tests.unit_tests.ssm import test_gdn_offload_cuda_graphs as graphs


def test_whole_gdn_moe_graph_offloads_recurrence_and_mlp_norm(monkeypatch):
    offloaded = set()
    original = ChunkOffloadHandler.bulk_offload_group

    def observe(handler, group):
        original(handler, group)
        if any(isinstance(state, tuple) for state in group._tensors.values()):
            offloaded.add(group._name)

    def build(config, groups):
        config.num_layers = 2
        config.linear_attention_freq = [1, 1]
        config.num_moe_experts = 2
        config.moe_router_topk = 2
        config.moe_router_load_balancing_type = "none"
        config.moe_token_dispatcher_type = "alltoall"
        config.moe_expert_capacity_factor = 1.0
        config.moe_pad_expert_input_to_capacity = True
        config.moe_grouped_gemm = True
        config.offload_modules = (
            ["gdn_core_attn", "mlp_norm"] if config.fine_grained_activation_offloading else []
        )
        # Re-run config normalization for the actual native GPT training options.
        config.__post_init__()
        torch.manual_seed(31)
        model_parallel_cuda_manual_seed(31)
        model = GPTModel(
            config=config,
            transformer_layer_spec=get_transformer_block_with_experimental_attention_variant_spec(
                config, pp_rank=0
            ),
            vocab_size=512,
            max_sequence_length=128,
            pg_collection=groups,
        ).cuda()
        for layer in model.decoder.layers:
            assert isinstance(layer.self_attention, GatedDeltaNet)
            assert layer.is_moe_layer
            if config.fine_grained_activation_offloading:
                assert layer.offload_mlp_norm and layer.self_attention.offload_gdn_core_attention
        models = [
            DistributedDataParallel(
                config,
                DistributedDataParallelConfig(grad_reduce_in_fp32=True),
                Float16Module(config, model),
                pg_collection=groups,
            )
        ]
        optimizer = get_megatron_optimizer(
            OptimizerConfig(bf16=True, lr=1e-3, clip_grad=1.0),
            models,
            use_gloo_process_groups=False,
            pg_collection=groups,
        )
        config.grad_scale_func = optimizer.scale_loss
        config.finalize_model_grads_func = partial(finalize_model_grads, pg_collection=groups)
        return models, optimizer

    monkeypatch.setattr(ChunkOffloadHandler, "bulk_offload_group", observe)
    monkeypatch.setattr(graphs, "_build_training_model", build)
    graphs.test_gdn_offload_with_te_graphs(
        variant="gdn",
        fused=False,
        recompute_norm=False,
        whole_layer=True,
        delay=False,
        fraction=1.0,
        tp=1,
        pp=1,
        mixed=False,
        monkeypatch=monkeypatch,
    )
    assert {"gdn_core_attn", "mlp_norm"} <= offloaded
    print("Offloaded groups:", sorted(offloaded))
