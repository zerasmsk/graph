"""Unified Graph-LLM Architecture: R-GCN + Learnable Projector + Qwen2.5-7B-Instruct (QLoRA)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import List, Optional, Tuple
import torch
import torch.nn as nn

from easrca.config import ExperimentConfig
from easrca.data.schema import TelemetryCase
from easrca.graph.builder import HeterogeneousEvidenceGraph
from easrca.graph.summary import SerializedCasePrompt, build_textual_evidence_summaries
from easrca.models.heads import EvidenceSufficiencyHead, ServicePointerHead
from easrca.models.projector import ServiceGraphProjector
from easrca.models.rgcn import HeterogeneousRGCNEncoder


@dataclass
class ModelForwardOutput:
    service_logits: torch.Tensor     # (N_svc,)
    service_probs: torch.Tensor      # (N_svc,)
    sufficiency_logit: torch.Tensor  # scalar
    sufficiency_prob: torch.Tensor   # scalar in (0, 1)
    top2_margin: torch.Tensor        # scalar p_(1) - p_(2)
    prompt_tokens: int
    graph_tokens: int


class _TinyHashTokenizer:
    """Deterministic lightweight tokenizer used ONLY when `backbone_name == 'tiny_local_qwen_stub'`."""

    def __init__(self, vocab_size: int = 4096) -> None:
        self.vocab_size = vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        tokens: List[int] = []
        for tok in text.replace("\n", " \n ").split():
            h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
            tokens.append(4 + (h % (self.vocab_size - 4)))
        return tokens or [1]


class _TinyCausalBackboneStub(nn.Module):
    """Lightweight Causal Transformer mimicking HF CausalLM `inputs_embeds` interface for fast tests."""

    def __init__(self, vocab_size: int = 4096, hidden_size: int = 192, num_layers: int = 2) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=4,
            dim_feedforward=hidden_size * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_size)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward_embeds(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        seq_len = inputs_embeds.size(1)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=inputs_embeds.device),
            diagonal=1,
        )
        h = self.encoder(inputs_embeds, mask=causal_mask)
        return self.norm(h)


class EvidenceAwareGraphLLM(nn.Module):
    """Proposed Graph-LLM architecture supporting `graph_llm`, `llm_only`, and `graph_only` modes."""

    def __init__(self, cfg: ExperimentConfig, device: Optional[torch.device] = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.mode = cfg.llm.mode
        self.device_ref = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        log_in_dim = cfg.graph.text_embedding_dim + 7
        if self.mode in ("graph_llm", "graph_only"):
            self.rgcn: Optional[HeterogeneousRGCNEncoder] = HeterogeneousRGCNEncoder(
                log_in_dim=log_in_dim,
                hidden_dim=cfg.graph.rgcn_hidden_dim,
                num_layers=cfg.graph.rgcn_num_layers,
                num_bases=cfg.graph.rgcn_num_bases,
                dropout=cfg.graph.rgcn_dropout,
            )
        else:
            self.rgcn = None

        self._is_stub = cfg.llm.backbone_name == "tiny_local_qwen_stub"
        self.llm_backbone: Optional[nn.Module] = None
        self.tokenizer = None

        if self.mode in ("graph_llm", "llm_only"):
            if self._is_stub:
                self.tokenizer = _TinyHashTokenizer(vocab_size=4096)
                stub = _TinyCausalBackboneStub(vocab_size=4096, hidden_size=192, num_layers=2)
                self.llm_backbone = stub
                llm_dim = stub.hidden_size
            else:
                llm_dim = self._init_qwen_qlora(cfg)

            if self.mode == "graph_llm":
                self.projector: Optional[ServiceGraphProjector] = ServiceGraphProjector(
                    graph_dim=cfg.graph.rgcn_hidden_dim,
                    llm_dim=llm_dim,
                )
                self.llm_only_marker: Optional[nn.Parameter] = None
            else:
                self.projector = None
                self.llm_only_marker = nn.Parameter(torch.randn(1, llm_dim) * 0.02)

            self.suff_query_token = nn.Parameter(torch.randn(1, llm_dim) * 0.02)
            head_dim = llm_dim
        elif self.mode == "graph_only":
            self.projector = None
            self.llm_only_marker = None
            self.suff_query_token = nn.Parameter(torch.randn(1, cfg.graph.rgcn_hidden_dim) * 0.02)
            head_dim = cfg.graph.rgcn_hidden_dim
        else:
            raise ValueError(f"Unknown llm.mode: {self.mode}")

        self.pointer_head = ServicePointerHead(hidden_dim=head_dim)
        self.sufficiency_head = EvidenceSufficiencyHead(hidden_dim=head_dim, aux_dim=8)

        # Move non-quantized trainable modules to target device
        if self.rgcn is not None:
            self.rgcn.to(self.device_ref)
        if self.projector is not None:
            self.projector.to(self.device_ref)
        if self._is_stub and self.llm_backbone is not None:
            self.llm_backbone.to(self.device_ref)
        if self.llm_only_marker is not None:
            self.llm_only_marker.data = self.llm_only_marker.data.to(self.device_ref)
        self.suff_query_token.data = self.suff_query_token.data.to(self.device_ref)
        self.pointer_head.to(self.device_ref)
        self.sufficiency_head.to(self.device_ref)

    def _init_qwen_qlora(self, cfg: ExperimentConfig) -> int:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        compute_dtype = torch.bfloat16 if (cfg.llm.bf16 and torch.cuda.is_available()) else torch.float16
        quant_cfg = None
        if cfg.llm.load_in_4bit and torch.cuda.is_available():
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.llm.backbone_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            cfg.llm.backbone_name,
            quantization_config=quant_cfg,
            dtype=compute_dtype if torch.cuda.is_available() else torch.float32,
            device_map={"": self.device_ref.index or 0} if self.device_ref.type == "cuda" else None,
        )
        if quant_cfg is not None:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )

        if cfg.llm.use_qlora:
            lora_cfg = LoraConfig(
                r=cfg.llm.lora_r,
                lora_alpha=cfg.llm.lora_alpha,
                lora_dropout=cfg.llm.lora_dropout,
                target_modules=list(cfg.llm.lora_target_modules),
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_cfg)
        else:
            for p in model.parameters():
                p.requires_grad = False

        self.llm_backbone = model
        return int(model.config.hidden_size)

    @staticmethod
    def _extract_observability_stats(
        graph: HeterogeneousEvidenceGraph, device: torch.device
    ) -> torch.Tensor:
        """Compute 5 instance-level observability indicators from `graph.service_features`."""
        sf = torch.as_tensor(graph.service_features, dtype=torch.float32, device=device)
        # Columns in service_features:
        # 1: has_fin_post_m, 2: has_post_l, 3: has_post_t, 8: max_m_z, 9: max_log_var
        frac_m = sf[:, 1].mean()
        frac_l = sf[:, 2].mean()
        frac_t = sf[:, 3].mean()
        max_mz = sf[:, 8].max() if sf.size(0) > 0 else torch.zeros((), device=device)
        max_lv = sf[:, 9].max() if sf.size(0) > 0 else torch.zeros((), device=device)
        return torch.stack([frac_m, frac_l, frac_t, max_mz, max_lv])

    def forward_instance(
        self,
        case: TelemetryCase,
        graph: HeterogeneousEvidenceGraph,
        prompt: Optional[SerializedCasePrompt] = None,
    ) -> ModelForwardOutput:
        """Run end-to-end forward pass on a single `(case, graph)` view."""
        dev = self.device_ref
        obs_stats = self._extract_observability_stats(graph, dev)
        n_svc = graph.num_service_nodes

        # Mode A: Graph-Only ablation
        if self.mode == "graph_only":
            assert self.rgcn is not None
            svc_h = self.rgcn.forward_single(graph, dev)  # (N_svc, 256)
            global_h = svc_h.mean(dim=0) + self.suff_query_token.squeeze(0)
            s_logits = self.pointer_head(svc_h)
            q_logit, q_prob = self.sufficiency_head(global_h, svc_h, s_logits, obs_stats)
            probs = torch.softmax(s_logits, dim=-1)
            top2 = torch.topk(probs, k=min(2, n_svc)).values
            margin = top2[0] - top2[1] if n_svc >= 2 else torch.ones_like(top2[0])
            return ModelForwardOutput(
                service_logits=s_logits,
                service_probs=probs,
                sufficiency_logit=q_logit,
                sufficiency_prob=q_prob,
                top2_margin=margin,
                prompt_tokens=0,
                graph_tokens=n_svc,
            )

        # Modes B & C: Graph-LLM and LLM-Only
        if prompt is None:
            prompt = build_textual_evidence_summaries(
                case, graph, max_service_chars=self.cfg.llm.max_service_summary_chars
            )

        assert self.llm_backbone is not None and self.tokenizer is not None
        embed_layer = self.llm_backbone.get_input_embeddings()
        embed_dtype = next(embed_layer.parameters()).dtype

        if self.mode == "graph_llm":
            assert self.rgcn is not None and self.projector is not None
            raw_svc_h = self.rgcn.forward_single(graph, dev)
            graph_tokens = self.projector(raw_svc_h)  # (N_svc, D_llm)
            n_gtok = n_svc
        else:
            assert self.llm_only_marker is not None
            graph_tokens = self.llm_only_marker.expand(n_svc, -1)
            n_gtok = 0

        # Interleave: [Preamble tokens] + for each i: [<GRAPH_TOKEN_i>, Service_i text tokens] + [Epilogue tokens, <SUFF_TOKEN>]
        segments: List[torch.Tensor] = []
        cand_positions: List[Tuple[int, int]] = []  # (graph_tok_pos, end_of_service_span_pos)
        cur_len = 0
        prompt_tok_count = 0

        pre_ids = self.tokenizer.encode(prompt.preamble, add_special_tokens=True)
        prompt_tok_count += len(pre_ids)
        pre_emb = embed_layer(torch.tensor(pre_ids, dtype=torch.long, device=dev))
        segments.append(pre_emb)
        cur_len += pre_emb.size(0)

        for idx, block_text in enumerate(prompt.service_blocks):
            gtok_pos = cur_len
            segments.append(graph_tokens[idx : idx + 1].to(embed_dtype))
            cur_len += 1

            blk_ids = self.tokenizer.encode(block_text + "\n", add_special_tokens=False)
            prompt_tok_count += len(blk_ids)
            blk_emb = embed_layer(torch.tensor(blk_ids, dtype=torch.long, device=dev))
            segments.append(blk_emb)
            cur_len += blk_emb.size(0)
            cand_positions.append((gtok_pos, cur_len - 1))

        epi_ids = self.tokenizer.encode(prompt.epilogue, add_special_tokens=False)
        prompt_tok_count += len(epi_ids)
        epi_emb = embed_layer(torch.tensor(epi_ids, dtype=torch.long, device=dev))
        segments.append(epi_emb)
        cur_len += epi_emb.size(0)

        suff_pos = cur_len
        segments.append(self.suff_query_token.to(embed_dtype))
        cur_len += 1

        inputs_embeds = torch.cat(segments, dim=0).unsqueeze(0)  # (1, L, D_llm)

        if self._is_stub:
            hidden_seq = self.llm_backbone.forward_embeds(inputs_embeds.float()).squeeze(0)
        else:
            outputs = self.llm_backbone(
                inputs_embeds=inputs_embeds,
                output_hidden_states=True,
                use_cache=False,
            )
            hidden_seq = outputs.hidden_states[-1].squeeze(0).float()  # (L, D_llm)

        # Pool each candidate's contextualized representation from its injected graph token + end-of-block token
        cand_reps: List[torch.Tensor] = []
        for idx, (g_pos, end_pos) in enumerate(cand_positions):
            # Residual skip from projected graph token ensures direct gradient highway into R-GCN!
            fused = 0.5 * (hidden_seq[g_pos] + hidden_seq[end_pos]) + graph_tokens[idx].float()
            cand_reps.append(fused)

        cand_tensor = torch.stack(cand_reps, dim=0)  # (N_svc, D_llm)
        suff_state = hidden_seq[suff_pos]

        s_logits = self.pointer_head(cand_tensor)
        q_logit, q_prob = self.sufficiency_head(suff_state, cand_tensor, s_logits, obs_stats)

        probs = torch.softmax(s_logits, dim=-1)
        top2 = torch.topk(probs, k=min(2, n_svc)).values
        margin = top2[0] - top2[1] if n_svc >= 2 else torch.ones_like(top2[0])

        return ModelForwardOutput(
            service_logits=s_logits,
            service_probs=probs,
            sufficiency_logit=q_logit,
            sufficiency_prob=q_prob,
            top2_margin=margin,
            prompt_tokens=prompt_tok_count,
            graph_tokens=n_gtok,
        )
