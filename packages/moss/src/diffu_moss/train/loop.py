"""diffu-moss-train-ref: teaches MOSS-Image's DiT to draw from a reference image, trained on a cache of style pairs
(``diffu-moss-cache-pairs``): a LoRA, or with ``--full`` every weight of the DiT (:mod:`diffu_moss.train.full`).

    diffu-moss-train-ref --transformer <MOSS-Image-Base snapshot>/transformer --cache data_pages/cache_moss_ref_v3d \\
        --val-cache data_pages/cache_moss_ref_v3d_val --out runs/moss_ref_pilot/lora --steps 1500
    diffu-moss-train-ref --full --transformer <MOSS-Image-Base snapshot>/transformer \\
        --cache data_pages/cache_moss_ref_v3d --val-cache data_pages/cache_moss_ref_v3d_val \\
        --out runs/moss_ref_full/full --steps 500

The LoRA follows the recipe of the 1715 hand LoRA (KohakuMossTrainer's, for parity): LoRA rank 32, alpha 32, on the
attention (q, k, v, o) and feed-forward (ffn_up_gate, ffn_down) of every joint block, the text refiner's blocks (qkv,
proj, ffn_gate, ffn_up, ffn_down), the prompt's projection (text_embedder.proj), the latents' embedder (video_embedder)
and the output (final_linear_video); the Base DiT frozen in bfloat16, the LoRA in float32; AdamW at 1e-4, betas (0.9,
0.999), weight decay 1e-4. The full fine-tune follows MOSS-Image's own recipe: Muon on the joint blocks' matrices and
AdamW on the rest at 5e-5, every weight in float32, the forward in bfloat16 (``--muon-momentum-dtype bfloat16`` keeps
Muon's momentum in bfloat16, stepped in float32: about 9.5 GB less). Both clip the gradients at 1, keep the
learning rate constant after 50 warmup steps (with ``--decay-steps N`` it then falls linearly over the run's last N
steps, its last step's at ``--decay-to`` of it: a wind-down) and take two samples a step, one a micro-batch. Each sample is the drawn
image's clean latents noised to a level drawn as MOSS-Image draws it (:mod:`diffu_moss.train.sigmas`; ``--sigma-shift``
moves the levels towards the clean end, where letter strokes are decided), and the loss is
flow matching's: the mean squared error between the DiT's velocity and noise minus image over the drawn image's
tokens; a reference enters clean and is not predicted (:func:`flow_matching_loss`). The joint blocks' activations are
checkpointed, as a reference adds half the drawn image's tokens again (a 1 MP target, a 0.5 MP reference).

Writes under ``--out``: ``train_log.jsonl`` (a line a step: loss, learning rate, gradient norm, its time and, on a CUDA
device, its peak memory, each sample's pair, form and noise level; a validation's losses by form on its own lines),
and every ``--save-every`` steps and at the end ``checkpoints/step_NNNNNN/``: the LoRA's weights
(``adapter.safetensors``) and shape (``adapter.json``), which ``diffu-moss-export-ref`` merges into the DiT, or the
fine-tuned DiT itself (``transformer/``, which ``diffu-moss-init`` draws with as it is). With ``--val-cache`` (a cache
of every form, ``--every-form``) the loss of each form is scored every ``--val-every`` steps at a fixed noise level and
noise per pair (the same in every run), the same for each of a pair's forms, so the forms' losses compare: does the
reference lower it? A full fine-tune that saves its state (``--save-state``) resumes from a checkpoint (``--resume``)
as it would have gone on: the same samples, noise and steps, its log cut back to the checkpoint's step. With
``--limit-pairs N`` a run trains on the cache's first N pairs drawn with their reference alone: an overfit test, whose
model ``diffu_page.cli.draw_pairs`` draws the same pairs back. With ``--encode-text`` each sample's prompt is encoded in
its step by the frozen text encoder (:class:`diffu_moss.train.cache.PromptEncoder`, loaded as the cache loads it from
``--model``, by default the model directory the cache was made with) instead of read from the cache, which then needs
its latents alone (``diffu-moss-cache-pairs --latents-only``): the same embeddings, at the cost of the encoder's
16.8 GB in bfloat16 beside the DiT and a forward of it per sample.

Over several ranks all of them gather each block's weights together, so a round of a step (one sample a rank) runs at
the pace of its largest sample and the ranks holding smaller ones wait: on 8 A100s at 2 MP a rank computed 84 % of a
step's compute time on average. ``--size-block N`` sorts each pass's samples by the tokens the DiT reads for them
(:func:`entry_tokens`) inside blocks of N rounds of the pass's shuffled order, then shuffles each block's rounds
(:class:`SizeGroups`): a round's samples are of like size, a pass still draws every entry once, and the order now
depends on the number of ranks.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from pathlib import Path
from statistics import fmean
from typing import Annotated, Any, Self

import torch
import torch.distributed as dist
import typer
from peft import LoraConfig, get_peft_model_state_dict
from pydantic import BaseModel, ConfigDict, Field, model_validator
from rich.console import Console
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.profiler import ProfilerActivity, profile, schedule

from diffu_moss.latents import PIXELS_PER_LATENT
from diffu_moss.train.cache import (
    CachedSample,
    CacheEntry,
    PromptEncoder,
    load_sample,
    read_entries,
    read_record,
    target_shape,
    with_reference,
)
from diffu_moss.train.distributed import Ranks, clip_sharded_gradients, joined, left
from diffu_moss.train.full import STATE, FullSettings, FullTraining, MomentumDtype
from diffu_moss.train.pairs import SampleSize
from diffu_moss.train.records import (
    ADAPTER_RECORD,
    ADAPTER_WEIGHTS,
    PROGRESS_RECORD,
    AdapterRecord,
    LoraSettings,
    Progress,
)
from diffu_moss.train.sigmas import draw_sigmas
from diffu_moss.transformer import CropPlace, MossTransformer, ReferenceOffset, ReferencePlace

app = typer.Typer(add_completion=False, rich_markup_mode="rich")
console = Console()

LORA_TARGETS = (
    r"layers\.\d+\.proj\.(q|k|v|o|ffn_up_gate|ffn_down)"
    r"|text_embedder\.blocks\.\d+\.(qkv|proj|ffn_gate|ffn_up|ffn_down)"
    r"|text_embedder\.proj|video_embedder|final_linear_video"
)
LOG = "train_log.jsonl"
CHECKPOINTS = "checkpoints"
VALIDATION_SEED = 0  # every run scores at the same noise, so runs of different seeds compare
# a profiled run records its fourth to sixth steps: the first two warm up the kernels and the cache, the third the profiler
PROFILE_WAIT, PROFILE_WARMUP, PROFILE_ACTIVE = 2, 1, 3
# what a resumed run may change: how long it runs, its learning rate's wind-down (added to a run under way, it takes
# from the next step), how often it saves and scores, where, whether it saves its state, whether it encodes its prompts
# (the same embeddings as cached), whether and for how many blocks it recomputes the blocks' activations, whether a
# sharded block gathers its weights again for its backward pass, and how the passes after the one under way group their
# samples by size
RESUMABLE_CHANGES = {
    "steps": True,
    "size_block": True,
    "stop_at": True,
    "decay_steps": True,
    "decay_to": True,
    "save_every": True,
    "val_every": True,
    "device": True,
    "encode_text": True,
    "full": {
        "save_state": True,
        "gradient_checkpointing": True,
        "uncheckpointed_blocks": True,
        "reshard_after_forward": True,
        "replicas": True,
    },
}


class TrainSettings(BaseModel):
    """How a reference DiT is trained (the module's docstring): the LoRA's shape and optimizer, or with ``full`` a full
    fine-tune's; the steps and samples (with ``limit_pairs``, only the cache's first that many pairs drawn with their
    reference: an overfit test); whether each prompt is encoded in the step (``encode_text``) or read from the cache;
    the shift of the drawn noise levels (``sigma_shift``, :mod:`diffu_moss.train.sigmas`; 1: MOSS-Image's own); the
    learning rate's warmup and wind-down (:func:`learning_rate_schedule`); over several ranks, the rounds each pass's
    samples are sorted by size within (``size_block``, :class:`SizeGroups`; 0: the pass as shuffled); whether its
    cache gives region crops in place of whole samples, and where they lie (``region_crops``: the place its cache's record
    gives, recorded in the checkpoints' config; the crops then all sit at reference index 1, recorded there as
    ``region_crop_index`` ``shared``); and when it is saved and scored."""

    model_config = ConfigDict(frozen=True)

    steps: int = Field(default=1500, ge=1)
    rank: int = Field(default=32, ge=1)
    alpha: int = Field(default=32, ge=1)
    learning_rate: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 1e-4
    full: FullSettings | None = None
    limit_pairs: int | None = Field(default=None, ge=1)
    encode_text: bool = False
    sigma_shift: float = Field(default=1.0, gt=0)
    caption_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    sample_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    grad_clip: float = 1.0
    warmup: int = Field(default=50, ge=1)
    decay_steps: int = Field(default=0, ge=0)
    decay_to: float = Field(default=0.0, ge=0.0, le=1.0)
    grad_accumulation: int = Field(default=2, ge=1)
    size_block: int = Field(default=0, ge=0)
    reference_place: ReferencePlace = "over"
    region_crops: CropPlace | None = None
    stop_at: int | None = Field(default=None, ge=1)
    save_every: int = Field(default=250, ge=1)
    val_every: int = Field(default=250, ge=1)
    seed: int = 0
    device: str = "cuda"

    @model_validator(mode="after")
    def _decay_within_the_run(self) -> Self:
        if self.decay_steps > self.steps:
            raise ValueError(f"a wind-down of {self.decay_steps} steps is longer than the run's {self.steps}")
        return self

    @property
    def lora(self) -> LoraSettings:
        """The LoRA's shape."""
        return LoraSettings(rank=self.rank, alpha=self.alpha, target_modules=LORA_TARGETS)


class StepLog(BaseModel):
    """One optimizer step: the mean loss of its samples, the learning rate it stepped at, the gradients' norm before
    clipping, each sample's pair, prompt form and noise level, its time and, on a CUDA device, the most memory its
    tensors held at once (GB)."""

    step: int
    loss: float
    learning_rate: float
    grad_norm: float
    pairs: list[str]
    variants: list[str]
    sigmas: list[float]
    dropped: list[bool] | None = None
    seconds: float
    peak_memory_gb: float | None = None


class ValidationLog(BaseModel):
    """A validation at ``step``: the mean loss of each prompt form over the validation cache."""

    step: int
    val_loss: dict[str, float]


def lora_config(lora: LoraSettings) -> LoraConfig:
    """``lora`` as PEFT's config: B initialised to zero, so the adapted DiT starts as the Base DiT."""
    return LoraConfig(r=lora.rank, lora_alpha=lora.alpha, target_modules=lora.target_modules, init_lora_weights=True)


def add_lora(transformer: MossTransformer, lora: LoraSettings) -> None:
    """A LoRA of shape ``lora`` added to ``transformer``, its weights in float32 whatever the DiT's dtype: diffusers
    adds them in the DiT's bfloat16, where AdamW's steps of 1e-4 on weights of 0.1 fall below the format's resolution
    and are lost."""
    transformer.add_adapter(lora_config(lora))
    for name, parameter in transformer.named_parameters():
        if ".lora_" in name:
            parameter.data = parameter.data.float()


def cast_lora(transformer: MossTransformer) -> None:
    """The LoRA's weights of ``transformer`` cast to the DiT's own dtype, for drawing. Left in the float32 they are
    trained in (:func:`add_lora`) beside a bfloat16 DiT, every adapted layer casts its input to float32 and its sum
    back to bfloat16 (PEFT's forward): the same page, a pass of it far longer (``docs/MOSS_RUNS.md``)."""
    for name, parameter in transformer.named_parameters():
        if ".lora_" in name:
            parameter.data = parameter.data.to(transformer.dtype)


def lora_transformer(base: Path, lora: LoraSettings, *, device: str, seed: int) -> MossTransformer:
    """The DiT at ``base`` (a diffusers-format folder) frozen in bfloat16 on ``device``, with a fresh LoRA of shape
    ``lora`` (float32, its A drawn after seeding torch with ``seed``), its joint blocks checkpointed."""
    transformer = MossTransformer.from_pretrained(str(base), torch_dtype=torch.bfloat16)
    return with_lora(transformer, lora, seed=seed).to(device).train()


def with_lora(transformer: MossTransformer, lora: LoraSettings, *, seed: int) -> MossTransformer:
    """``transformer`` frozen where it is, with a fresh LoRA of shape ``lora`` (float32, its A drawn after seeding
    torch with ``seed``; its B zero, so it starts as the DiT it is added to), its joint blocks checkpointed in a pass
    with gradients."""
    transformer.requires_grad_(False)
    torch.manual_seed(seed)
    add_lora(transformer, lora)
    transformer.enable_gradient_checkpointing()
    return transformer


def learning_rate_schedule(settings: TrainSettings) -> Callable[[int], float]:
    """The learning rate's factor for a step after a number of steps done: rising linearly to 1 over the warmup's
    steps, then 1 until the wind-down's (``decay_steps``) last steps of the run, over which it falls linearly to
    ``decay_to``, the run's last step's (the lower of the two where they overlap)."""
    rising, steps, falling, floor = settings.warmup, settings.steps, settings.decay_steps, settings.decay_to
    start = steps - falling

    def factor(done: int) -> float:
        warm = min(1.0, (done + 1) / rising)
        if falling == 0 or done < start:
            return warm
        return min(warm, max(floor, 1.0 - (1.0 - floor) * (done - start + 1) / falling))

    return factor


def flow_matching_loss(
    transformer: MossTransformer,
    sample: CachedSample,
    sigma: float,
    noise: Tensor,
    *,
    compute_dtype: torch.dtype | None = None,
) -> Tensor:
    """The flow-matching loss of one sample at noise level ``sigma``: the drawn image's clean latents noised to it
    (``(1 - sigma) * image + sigma * noise``), the DiT's velocity for them from the prompt and the clean reference (if
    the sample has one; its region crops, each at its offset, in a cache of region crops, on the reference axis by
    the DiT's ``region_crop_index``, which :func:`train` sets to ``shared`` for them, after the sample where the cache
    kept it), and its mean squared
    error from ``noise - image``, over the drawn image's tokens alone. With ``compute_dtype`` the DiT runs in that
    dtype's autocast (its weight cache off), else in its weights' own dtypes."""
    image = sample.target.float()
    noisy = (1 - sigma) * image + sigma * noise
    text = sample.prompt_embeds
    mask = torch.ones(text.shape[:2], dtype=torch.bool, device=text.device)
    timestep = torch.tensor([sigma * 1000], device=noisy.device)
    references = None if sample.reference is None else [sample.reference]
    offsets = None
    if sample.region_crops:
        crop_offsets: list[ReferenceOffset] = [crop.offset for crop in sample.entry.region_crops or ()]
        if sample.reference is None:
            references, offsets = sample.region_crops, crop_offsets
        else:  # the kept sample lies by the DiT's reference_place, the crops over their boxes
            references, offsets = [sample.reference, *sample.region_crops], [None, *crop_offsets]
    precision = (
        nullcontext()
        if compute_dtype is None
        else torch.autocast(noisy.device.type, dtype=compute_dtype, cache_enabled=False)
    )
    with precision:
        velocity = transformer(noisy, timestep, text, mask, references=references, reference_offsets=offsets)
    return F.mse_loss(velocity.float(), noise - image)


def entry_tokens(entry: CacheEntry) -> int:
    """The tokens the DiT reads for ``entry``: its drawn image's, its prompt's, its sample's (none without one) and its
    region crops'."""
    sizes = [entry.target_size, *([] if entry.reference_size is None else [entry.reference_size])]
    sizes += [crop.size for crop in entry.region_crops or ()]
    return entry.tokens + sum((width // PIXELS_PER_LATENT) * (height // PIXELS_PER_LATENT) for width, height in sizes)


class SizeGroups(BaseModel):
    """How a pass's samples are grouped by size over several ranks, where a round (one sample a rank) runs at the pace
    of its largest sample: entry ``i``'s size ``sizes[i]`` (:func:`entry_tokens`), the samples of a round
    (``per_round``: the ranks) and the rounds sorted together (``block``)."""

    model_config = ConfigDict(frozen=True)

    sizes: list[int]
    per_round: int = Field(ge=1)
    block: int = Field(ge=1)

    def grouped(self, order: list[int], lead: int, generator: torch.Generator) -> list[int]:
        """A pass's shuffled ``order`` regrouped: its first ``lead`` entries as they are (they finish the round the
        pass before left open), the rest sorted by size inside blocks of ``block`` rounds, each block's whole rounds
        then shuffled by ``generator``; a last, short round stays last (the next pass finishes it)."""
        span = self.per_round * self.block
        grouped = order[:lead]
        for start in range(lead, len(order), span):
            block = sorted(order[start : start + span], key=self.sizes.__getitem__)
            whole = len(block) - len(block) % self.per_round
            rounds = [block[index : index + self.per_round] for index in range(0, whole, self.per_round)]
            for place in torch.randperm(len(rounds), generator=generator).tolist():
                grouped.extend(rounds[place])
            grouped.extend(block[whole:])
        return grouped


class SampleOrder:
    """Entry indices for ever: each pass over ``count`` entries in an order drawn from ``generator`` when the pass
    begins, grouped by size with ``groups`` (:meth:`SizeGroups.grouped`); resumed, from ``order`` (the current pass's)
    with ``drawn`` of it drawn. A run starts and resumes between rounds, so the rounds are counted from there.

    Attributes:
        order: The current pass's order.
        drawn: How much of it was drawn.
    """

    def __init__(
        self,
        count: int,
        generator: torch.Generator,
        *,
        order: list[int] | None = None,
        drawn: int = 0,
        groups: SizeGroups | None = None,
    ) -> None:
        self._count = count
        self._generator = generator
        self._groups = groups
        self._open = 0  # how many samples of the round under way were drawn
        self.order = [] if order is None else order
        self.drawn = drawn

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> int:
        if self.drawn == len(self.order):
            self.order = torch.randperm(self._count, generator=self._generator).tolist()
            if self._groups is not None:
                lead = -self._open % self._groups.per_round
                self.order = self._groups.grouped(self.order, lead, self._generator)
            self.drawn = 0
        self.drawn += 1
        if self._groups is not None:
            self._open = (self._open + 1) % self._groups.per_round
        return self.order[self.drawn - 1]


def validation_losses(
    transformer: MossTransformer,
    cache: Path,
    entries: list[CacheEntry],
    *,
    device: str,
    seed: int,
    compute_dtype: torch.dtype | None = None,
    encoder: PromptEncoder | None = None,
    ranks: Ranks | None = None,
) -> dict[str, float]:
    """The mean loss of each prompt form over ``entries``, each pair at its own fixed noise level and noise (drawn
    from ``seed`` and the pair's place), the same for every form of the pair; the prompts encoded by ``encoder`` when
    given, else cached. Over several ranks each scores the entries it owns in turn (a rank short of one in the last
    round scores the first entry again and drops it: a sharded DiT's forward needs every rank), and the losses are
    summed over the ranks before the means, taken in entry order as one process takes them."""
    ranks = Ranks() if ranks is None else ranks
    pairs = {pair: k for k, pair in enumerate(dict.fromkeys(entry.pair for entry in entries))}
    rounds = -(-len(entries) // ranks.world)
    scored = [0.0] * len(entries)
    with torch.no_grad():
        for index in range(ranks.rank, rounds * ranks.world, ranks.world):
            entry = entries[index if index < len(entries) else 0]
            sample = load_sample(cache, entry, device, encoder)
            generator = torch.Generator().manual_seed(seed + pairs[entry.pair])
            sigma = draw_sigmas(1, generator).item()
            noise = torch.randn(sample.target.shape, generator=generator).to(device)
            loss = flow_matching_loss(transformer, sample, sigma, noise, compute_dtype=compute_dtype)
            if index < len(entries):
                scored[index] = loss.item()
    losses: dict[str, list[float]] = defaultdict(list)
    for entry, loss in zip(entries, ranks.summed(scored, device), strict=True):
        losses[entry.variant.value].append(loss)
    return {variant: fmean(values) for variant, values in losses.items()}


class LoraTraining:
    """A reference LoRA in training (the module's docstring): the DiT at ``base`` with a fresh LoRA, AdamW over the
    LoRA's weights, and the warmup; its checkpoints record how the samples it trains on were sized (``sample_size``).
    ``lora`` gives the LoRA another shape than the settings' (other modules); ``transformer``, a DiT already loaded
    (``base``'s, frozen in bfloat16 on the settings' device), takes the LoRA in place of a new copy of it, left in its
    mode.

    Attributes:
        transformer: The DiT, frozen in bfloat16, with its LoRA in float32.
        parameters: The LoRA's weights.
    """

    compute_dtype: torch.dtype | None = None  # the frozen DiT in its bfloat16 and the LoRA in its float32

    def __init__(
        self,
        base: Path,
        settings: TrainSettings,
        sample_size: SampleSize = SampleSize.HALF,
        *,
        lora: LoraSettings | None = None,
        transformer: MossTransformer | None = None,
    ) -> None:
        lora = settings.lora if lora is None else lora
        self.transformer = (
            lora_transformer(base, lora, device=settings.device, seed=settings.seed)
            if transformer is None
            else with_lora(transformer, lora, seed=settings.seed)
        )
        self.parameters: list[nn.Parameter] = [
            parameter for parameter in self.transformer.parameters() if parameter.requires_grad
        ]
        self._optimizer = torch.optim.AdamW(
            self.parameters, lr=settings.learning_rate, betas=settings.betas, weight_decay=settings.weight_decay
        )
        self._schedule = LambdaLR(self._optimizer, learning_rate_schedule(settings))
        self._lora = lora
        self._sample_size = sample_size

    def step(self) -> float:
        """One AdamW step of the LoRA from its gradients (then dropped).

        Returns:
            The learning rate it stepped at.
        """
        learning_rate = float(self._optimizer.param_groups[0]["lr"])
        self._optimizer.step()
        self._schedule.step()
        self._optimizer.zero_grad(set_to_none=True)
        return learning_rate

    def state_dict(self) -> dict[str, Any]:
        """The optimizer's and its schedule's states, for a run that resumes."""
        return {"optimizer": self._optimizer.state_dict(), "schedule": self._schedule.state_dict()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """The optimizer and its schedule set to ``state`` (:meth:`state_dict`'s)."""
        self._optimizer.load_state_dict(state["optimizer"])
        self._schedule.load_state_dict(state["schedule"])

    def save(self, directory: Path, progress: Progress) -> None:
        """The LoRA's weights and shape at ``progress``'s step, into ``directory``."""
        weights = {
            name: tensor.detach().cpu().contiguous()
            for name, tensor in get_peft_model_state_dict(self.transformer).items()
        }
        save_file(weights, str(directory / ADAPTER_WEIGHTS))
        record = AdapterRecord(lora=self._lora, step=progress.step, sample_size=self._sample_size)
        record.write(directory / ADAPTER_RECORD)


def _log(out: Path, record: BaseModel) -> None:
    with (out / LOG).open("a", encoding="utf-8") as log:
        log.write(f"{record.model_dump_json()}\n")


def accumulate_gradients(
    transformer: MossTransformer,
    cache: Path,
    samples: list[CacheEntry],
    generator: torch.Generator,
    device: str,
    *,
    compute_dtype: torch.dtype | None = None,
    encoder: PromptEncoder | None = None,
    sigma_shift: float = 1.0,
    ranks: Ranks | None = None,
    caption_dropout: float = 0.0,
    negative: Tensor | None = None,
    sample_dropout: float = 0.0,
) -> tuple[list[float], list[float], list[bool]]:
    """One step's gradients accumulated into the trained weights: the mean of ``samples``' flow-matching losses, each
    at a noise level (shifted by ``sigma_shift``) and noise drawn from ``generator``, its prompt encoded by ``encoder``
    when given. Over several ranks every rank draws every sample's level and noise in turn, as one process does, and
    computes the samples it owns (:meth:`Ranks.owns`), each loss divided by its own count: FSDP2 averages the ranks'
    gradients into the mean over ``samples``. With ``caption_dropout`` each sample's prompt is, at that chance (drawn
    from ``generator`` first, every rank alike), replaced by ``negative``, the prompt guidance draws against, its
    sample page kept: the unconditional branch of guidance is then trained, not only implied. With ``sample_dropout``
    each sample's sample page and region crops are, at that chance (drawn from ``generator`` after the caption's, every
    rank alike), left out, its prompt kept: the DiT learns the page without its sample, so the difference the sample
    makes can be pushed further at drawing time (guidance on the sample alone).

    Returns:
        Each sample's loss (summed over the ranks), noise level and whether its prompt was dropped.

    Raises:
        ValueError: If ``caption_dropout`` is set without ``negative``.
    """
    if caption_dropout and negative is None:
        raise ValueError("caption dropout replaces a prompt by the negative prompt: give its embeddings")
    ranks = Ranks() if ranks is None else ranks
    owned = len(samples) // ranks.world
    # the losses kept on the device and read once, after the last backward: no wait for the GPU between samples
    losses, sigmas = torch.zeros(len(samples), dtype=torch.float64, device=device), []
    dropped = []
    for index, entry in enumerate(samples):
        # drawn only with dropout on, so a run without it draws its levels and noise as before
        dropped.append(bool(caption_dropout) and torch.rand(1, generator=generator).item() < caption_dropout)
        no_sample = bool(sample_dropout) and torch.rand(1, generator=generator).item() < sample_dropout
        if not ranks.owns(index):  # its level and noise drawn all the same, so every rank's generator goes on alike
            sigmas.append(draw_sigmas(1, generator, sigma_shift).item())
            torch.randn(target_shape(cache, entry), generator=generator)
            continue
        sample = load_sample(cache, entry, device, encoder)
        if dropped[-1] and negative is not None:
            sample = sample.model_copy(update={"prompt_embeds": negative})
        if no_sample:
            sample = sample.model_copy(update={"reference": None, "region_crops": []})
        sigma = draw_sigmas(1, generator, sigma_shift).item()
        noise = torch.randn(sample.target.shape, generator=generator).to(device)
        loss = flow_matching_loss(transformer, sample, sigma, noise, compute_dtype=compute_dtype)
        (loss / owned).backward()
        losses[index] = loss.detach().double()
        sigmas.append(sigma)
    if ranks.mesh is not None:
        dist.all_reduce(losses)
    return losses.tolist(), sigmas, dropped


def _validate(
    training: LoraTraining | FullTraining,
    val_cache: Path,
    out: Path,
    step: int,
    settings: TrainSettings,
    encoder: PromptEncoder | None,
    ranks: Ranks,
) -> None:
    training.transformer.eval()
    entries = read_entries(val_cache)
    val_loss = validation_losses(
        training.transformer,
        val_cache,
        entries,
        device=settings.device,
        seed=VALIDATION_SEED,
        compute_dtype=training.compute_dtype,
        encoder=encoder,
        ranks=ranks,
    )
    training.transformer.train()
    if not ranks.main:
        return
    _log(out, ValidationLog(step=step, val_loss=val_loss))
    console.print(f"step {step}: val loss {json.dumps({form: round(loss, 4) for form, loss in val_loss.items()})}")


def resumed_progress(out: Path, checkpoint: Path, settings: TrainSettings) -> Progress:
    """The progress saved in ``checkpoint``'s state, checked to be a checkpoint of the run in ``out`` that trained as
    ``settings`` do (but for :data:`RESUMABLE_CHANGES`).

    Raises:
        ValueError: If ``settings`` are not a full fine-tune's, ``checkpoint`` is not one of ``out``'s or holds no
            state, or it was trained otherwise.
    """
    if settings.full is None:
        raise ValueError("only a full fine-tune (--full) saves the state a run resumes from")
    if checkpoint.resolve().parent != (out / CHECKPOINTS).resolve():
        raise ValueError(f"{checkpoint} is not a checkpoint of {out}: a run resumes in its own directory")
    record = checkpoint / STATE / PROGRESS_RECORD
    if not record.is_file():
        raise ValueError(f"{checkpoint} holds no state to resume from (a run saves it with --save-state)")
    progress = Progress.read(record)
    trained = TrainSettings.model_validate_json(progress.settings)
    if trained.model_dump(exclude=RESUMABLE_CHANGES) != settings.model_dump(exclude=RESUMABLE_CHANGES):
        raise ValueError(f"{checkpoint} was trained with other settings: {progress.settings}")
    return progress


def _cut_log(out: Path, step: int) -> None:
    """``out``'s log cut back to the lines of its steps up to ``step``, for a run resumed at it to go on from."""
    lines = (out / LOG).read_text(encoding="utf-8").splitlines(keepends=True)
    (out / LOG).write_text("".join(line for line in lines if json.loads(line)["step"] <= step), encoding="utf-8")


def _progress(step: int, settings: TrainSettings, generator: torch.Generator, order: SampleOrder) -> Progress:
    generator_state = bytes(generator.get_state().numpy())
    return Progress(
        step=step, settings=settings.model_dump_json(), generator=generator_state, order=order.order, drawn=order.drawn
    )


def _peak_memory_gb(device: torch.device) -> float | None:
    return torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None


def sample_size_of(cache: Path, val_cache: Path | None) -> SampleSize:
    """How the samples of the training cache ``cache`` were sized, the rule its checkpoints record.

    Raises:
        ValueError: If a cache is not finished, or the validation cache ``val_cache`` sized its samples otherwise: its
            losses would score samples the training never saw.
    """
    rule = read_record(cache).sample_size
    if val_cache is not None and (scored := read_record(val_cache).sample_size) is not rule:
        raise ValueError(f"{cache} sized its samples {rule}, the validation cache {val_cache} {scored}")
    return rule


def region_crops_of(cache: Path, val_cache: Path | None) -> CropPlace | None:
    """Where the region crops of the training cache ``cache`` lie (None: it gives whole samples).

    Raises:
        ValueError: If a cache is not finished, or the validation cache ``val_cache`` gives its references otherwise.
    """
    origin = read_record(cache).region_crops
    place = None if origin is None else origin.place
    if val_cache is not None:
        scored = read_record(val_cache).region_crops
        if (None if scored is None else scored.place) != place:
            raise ValueError(f"{cache} and the validation cache {val_cache} give their references otherwise")
    return place


def prompt_encoder(
    cache: Path, val_cache: Path | None, settings: TrainSettings, model: Path | None
) -> PromptEncoder | None:
    """The text encoder a run encodes its prompts by: with ``settings.encode_text``, the MOSS model directory
    ``model``'s, or by default that of the model directory ``cache`` was made with; else None.

    Raises:
        ValueError: If a cache is not finished, or holds no prompt embeddings (a latents-only cache) and the run does
            not encode them.
    """
    record = read_record(cache)
    if settings.encode_text:
        return PromptEncoder(Path(record.model) if model is None else model, settings.device)
    for given in (cache, val_cache):
        if given is not None and read_record(given).latents_only:
            raise ValueError(f"{given} holds no prompt embeddings (a latents-only cache): train with --encode-text")
    return None


def train(
    base: Path,
    cache: Path,
    out: Path,
    settings: TrainSettings,
    *,
    val_cache: Path | None = None,
    resume: Path | None = None,
    model: Path | None = None,
    ranks: Ranks | None = None,
    profile_dir: Path | None = None,
    negative: Path | None = None,
) -> Path:
    """The DiT at ``base`` trained from the cache at ``cache`` (the module's docstring): a LoRA, or with
    ``settings.full`` every weight, from the start or from ``out``'s checkpoint ``resume``; with
    ``settings.encode_text`` its prompts encoded by the text encoder of :func:`prompt_encoder` (``model``'s). Over
    several ``ranks`` (a ``torchrun`` launch, :mod:`diffu_moss.train.distributed`) a full fine-tune is sharded by
    FSDP2, each step's samples shared out among the ranks (with ``settings.size_block``, each round's of like size:
    :class:`SizeGroups`), and the main rank writes the log and checkpoints. With
    ``profile_dir``, steps 4 to 6 of this run are recorded by torch's profiler (CPU and, on a GPU, CUDA), each rank's
    trace written to ``profile_dir/trace_rank<rank>.json`` (a diagnostic: the training is the same).

    Returns:
        The last checkpoint's directory.

    Raises:
        ValueError: If a cache is not finished, holds no entry to train on or no prompt embeddings to read, the
            validation cache sized its samples otherwise than the training cache (:func:`sample_size_of`), ``out``
            holds a training's log already (unless resumed), or the run cannot resume from ``resume``
            (:func:`resumed_progress`; its cache's entries are others); over several ranks, if it trains a LoRA or its
            samples a step do not share out evenly among them; in one process, if it is asked to group its rounds'
            samples by size (a round is one sample a rank).
    """
    ranks = Ranks() if ranks is None else ranks
    if ranks.mesh is not None and settings.full is None:
        raise ValueError("a run over several processes shards a full fine-tune: give --full")
    if settings.grad_accumulation % ranks.world:
        raise ValueError(f"{settings.grad_accumulation} samples a step do not share out among {ranks.world} ranks")
    if settings.size_block and ranks.world == 1:
        raise ValueError("--size-block groups the samples of a round, one a rank: it needs several ranks (torchrun)")
    if settings.reference_place != "over" and settings.full is None:
        raise ValueError(
            "a LoRA is drawn on its base DiT, whose samples lie over the page: --reference-place needs --full"
        )
    if settings.region_crops is not None and settings.full is None:
        raise ValueError("a LoRA is drawn on its base DiT, which records no region crops: --region-crops needs --full")
    if resume is None and (out / LOG).exists():
        raise ValueError(f"{out} holds a training already ({LOG}); give a new directory")
    entries = read_entries(cache)
    if settings.limit_pairs is not None:
        entries = with_reference(entries, settings.limit_pairs)
    if not entries:  # the sample order would wait for ever for an entry
        raise ValueError(f"{cache} holds no entry to train on")
    progress = None if resume is None else resumed_progress(out, resume, settings)
    if progress is not None and len(progress.order) != len(entries):
        raise ValueError(f"{cache} holds {len(entries)} entries; the run resumed drew from {len(progress.order)}")
    sample_size = sample_size_of(cache, val_cache)
    place = region_crops_of(cache, val_cache)
    if place != settings.region_crops:
        given = (
            "whole samples: train it without --region-crops"
            if place is None
            else f"region crops: --region-crops {place}"
        )
        raise ValueError(f"{cache} gives {given}")
    encoder = prompt_encoder(cache, val_cache, settings, model)
    if settings.caption_dropout and negative is None:
        raise ValueError("--caption-dropout replaces a prompt by the negative prompt: give its embeddings (--negative)")
    negative_embeds = (
        None if not settings.caption_dropout or negative is None else load_file(str(negative))["prompt_embeds"]
    )
    out.mkdir(parents=True, exist_ok=True)
    training: LoraTraining | FullTraining
    if settings.full is None:
        training = LoraTraining(base, settings, sample_size)
    else:
        schedule = learning_rate_schedule(settings)
        training = FullTraining(
            base,
            settings.full,
            schedule=schedule,
            device=settings.device,
            resume=resume,
            ranks=ranks,
            sample_size=sample_size,
        )
    training.transformer.register_to_config(  # saved with every checkpoint; the forward reads the place and the index
        reference_place=settings.reference_place,
        region_crops=settings.region_crops,
        region_crop_index="own" if settings.region_crops is None else "shared",
    )
    generator = torch.Generator().manual_seed(settings.seed)
    groups = None
    if settings.size_block:
        sizes = [entry_tokens(entry) for entry in entries]
        groups = SizeGroups(sizes=sizes, per_round=ranks.world, block=settings.size_block)
    order = SampleOrder(len(entries), generator, groups=groups)
    done = 0
    if progress is not None:
        generator.set_state(torch.frombuffer(bytearray(progress.generator), dtype=torch.uint8))
        order = SampleOrder(len(entries), generator, order=progress.order, drawn=progress.drawn, groups=groups)
        done = progress.step
        if ranks.main:
            _cut_log(out, done)
    device = torch.device(settings.device)
    profiler = None if profile_dir is None else _profiler(profile_dir, device, ranks.rank)
    checkpoint = out
    last = settings.steps if settings.stop_at is None else min(settings.stop_at, settings.steps)
    for step in range(done + 1, last + 1):
        started = time.monotonic()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        samples = [entries[next(order)] for _ in range(settings.grad_accumulation)]
        losses, sigmas, dropped = accumulate_gradients(
            training.transformer,
            cache,
            samples,
            generator,
            settings.device,
            compute_dtype=training.compute_dtype,
            encoder=encoder,
            sigma_shift=settings.sigma_shift,
            ranks=ranks,
            caption_dropout=settings.caption_dropout,
            negative=None if negative_embeds is None else negative_embeds.to(settings.device),
            sample_dropout=settings.sample_dropout,
        )
        if ranks.mesh is None:
            grad_norm = torch.nn.utils.clip_grad_norm_(training.parameters, settings.grad_clip).item()
        else:
            grad_norm = clip_sharded_gradients(training.parameters, settings.grad_clip)
        learning_rate = training.step()
        seconds = time.monotonic() - started
        peak = _peak_memory_gb(device)
        logged = StepLog(
            step=step,
            loss=fmean(losses),
            learning_rate=learning_rate,
            grad_norm=grad_norm,
            pairs=[entry.pair for entry in samples],
            variants=[entry.variant.value for entry in samples],
            sigmas=sigmas,
            dropped=dropped if settings.caption_dropout else None,
            seconds=seconds,
            peak_memory_gb=peak,
        )
        if ranks.main:
            _log(out, logged)
        if ranks.main and (step % 10 == 0 or step == done + 1):
            memory = "" if peak is None else f", {peak:.1f} GB"
            console.print(f"step {step}: loss {fmean(losses):.4f}, grad norm {grad_norm:.3f}, {seconds:.1f} s{memory}")
        if step % settings.save_every == 0 or step == last:
            checkpoint = out / CHECKPOINTS / f"step_{step:06d}"
            if ranks.main:
                checkpoint.mkdir(parents=True, exist_ok=True)
            training.save(checkpoint, _progress(step, settings, generator, order))
        if val_cache is not None and (step % settings.val_every == 0 or step == settings.steps):
            _validate(training, val_cache, out, step, settings, encoder, ranks)
        if profiler is not None:
            profiler.step()
    if profiler is not None:
        profiler.stop()
    return checkpoint


def _profiler(folder: Path, device: torch.device, rank: int) -> profile:
    """A started profiler recording a run's steps 4 to 6 (:data:`PROFILE_WAIT` ...) on ``device``, its trace written
    to ``folder/trace_rank<rank>.json``."""
    folder.mkdir(parents=True, exist_ok=True)
    trace = folder / f"trace_rank{rank}.json"
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    profiler = profile(
        activities=activities,
        schedule=schedule(wait=PROFILE_WAIT, warmup=PROFILE_WARMUP, active=PROFILE_ACTIVE, repeat=1),
        on_trace_ready=lambda done: done.export_chrome_trace(str(trace)),
    )
    profiler.start()
    return profiler


@app.command()
def main(
    transformer: Annotated[
        Path,
        typer.Option(
            help="the DiT's folder to train from (diffusers format): the Base snapshot's transformer/, or a full "
            "fine-tune checkpoint's transformer/ to go on from (a new run: its optimizer and warmup start afresh)"
        ),
    ],
    cache: Annotated[Path, typer.Option(help="a finished diffu-moss-cache-pairs cache")],
    out: Annotated[Path, typer.Option(help="the run's directory: its log and checkpoints")],
    val_cache: Annotated[
        Path | None, typer.Option(help="a validation cache (diffu-moss-cache-pairs --every-form)")
    ] = None,
    full: Annotated[
        bool,
        typer.Option("--full", help="train every weight of the DiT (MOSS-Image's recipe, Muon and AdamW), not a LoRA"),
    ] = False,
    steps: Annotated[int, typer.Option(min=1, help="optimizer steps")] = 1500,
    samples_per_step: Annotated[
        int,
        typer.Option(
            min=1,
            help="samples a step, one a micro-batch; under torchrun shared out evenly among the ranks (a multiple of "
            "their number)",
        ),
    ] = 2,
    limit_pairs: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="train only on the cache's first this many pairs drawn with their reference: an overfit test "
            "(diffu_page.cli.draw_pairs draws them back)",
        ),
    ] = None,
    save_every: Annotated[int, typer.Option(min=1, help="a checkpoint every this many steps, and at the end")] = 250,
    val_every: Annotated[
        int, typer.Option(min=1, help="score --val-cache every this many steps, and at the end")
    ] = 250,
    learning_rate: Annotated[
        float | None,
        typer.Option(help="the learning rate, constant after the warmup (default: 1e-4 for a LoRA, 5e-5 with --full)"),
    ] = None,
    decay_steps: Annotated[
        int,
        typer.Option(
            min=0,
            help="a wind-down: the learning rate falls linearly over the run's last this many steps to --decay-to of it "
            "(0: none; a resumed run may add one)",
        ),
    ] = 0,
    decay_to: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="with --decay-steps: the run's last step's share of the rate")
    ] = 0.0,
    ema: Annotated[
        float | None,
        typer.Option(
            help="with --full: keep an average of the weights at this decay (the report's 0.9999; 20 GB more in "
            "float32), saved beside each checkpoint (default: none)"
        ),
    ] = None,
    save_state: Annotated[
        bool,
        typer.Option(
            "--save-state",
            help="with --full: save the float32 weights and the optimizer's state in each checkpoint (about 42 GB), "
            "to resume from",
        ),
    ] = False,
    resume: Annotated[
        Path | None, typer.Option(help="with --full: go on from a checkpoint of --out saved with --save-state")
    ] = None,
    gradient_checkpointing: Annotated[
        bool,
        typer.Option(
            "--gradient-checkpointing/--no-gradient-checkpointing",
            help="with --full: recompute the joint blocks' activations in the backward pass (less memory, more "
            "compute); --no-gradient-checkpointing keeps them, where a GPU has the memory (the same training)",
        ),
    ] = True,
    uncheckpointed_blocks: Annotated[
        int,
        typer.Option(
            min=0,
            help="with --full and gradient checkpointing: the last this many joint blocks keep their activations "
            "instead of recomputing them (more memory, less compute; the same training)",
        ),
    ] = 0,
    reshard_after_forward: Annotated[
        bool,
        typer.Option(
            "--reshard-after-forward/--no-reshard-after-forward",
            help="with --full under torchrun: drop each block's gathered weights after its forward pass and gather them "
            "again for its backward (FSDP2's default); --no-reshard-after-forward keeps them (about 10 GB a GPU more for "
            "the 5 B DiT, half the gathers; the same training)",
        ),
    ] = True,
    replicas: Annotated[
        int,
        typer.Option(
            min=1,
            help="with --full under torchrun: HSDP, the ranks split into this many groups of consecutive ranks (give "
            "the number of nodes: each node's GPUs one group), each holding the whole DiT sharded over its own ranks, "
            "so the weights are gathered within a node and only the gradients cross between nodes (more memory a GPU; "
            "the same training up to the rounding of the gradients' sums); 1 shards over every rank",
        ),
    ] = 1,
    muon_momentum_dtype: Annotated[
        MomentumDtype,
        typer.Option(
            help="with --full: the dtype Muon keeps its momentum in: float32 as torch's Muon, or bfloat16, about 9.5 "
            "GB less (the momentum stepped in float32 and stored rounded)",
        ),
    ] = MomentumDtype.FLOAT32,
    encode_text: Annotated[
        bool,
        typer.Option(
            "--encode-text",
            help="encode each prompt in its step by the frozen text encoder (16.8 GB more) instead of reading it from "
            "the cache, which then needs its latents alone (diffu-moss-cache-pairs --latents-only)",
        ),
    ] = False,
    model: Annotated[
        Path | None,
        typer.Option(
            help="with --encode-text: the MOSS model directory whose text encoder encodes the prompts (default: the "
            "one the cache was made with)"
        ),
    ] = None,
    caption_dropout: Annotated[
        float,
        typer.Option(
            min=0.0,
            max=0.99,
            help="at this chance a sample's prompt is replaced by the negative prompt (--negative), its sample page "
            "kept, so the unconditional branch guidance draws against is trained (0: never, as before)",
        ),
    ] = 0.0,
    sample_dropout: Annotated[
        float,
        typer.Option(
            min=0.0,
            max=0.99,
            help="at this chance a sample's sample page and region crops are left out, its prompt kept, so the page "
            "without its sample is trained and the sample's own effect can be pushed further when drawing (0: never)",
        ),
    ] = 0.0,
    negative: Annotated[
        Path | None,
        typer.Option(
            help="with --caption-dropout: the negative prompt's embeddings, a safetensors file holding "
            "prompt_embeds (as draw_adapters.py --encode-negative writes it)"
        ),
    ] = None,
    sigma_shift: Annotated[
        float,
        typer.Option(
            help="shift the drawn noise levels: sigma -> k sigma / (1 + (k - 1) sigma); under 1 towards the clean end, "
            "where letter strokes are decided (1/3 moves the median 0.78 to 0.54); 1 draws MOSS-Image's own (the "
            "validation always does)",
        ),
    ] = 1.0,
    size_block: Annotated[
        int,
        typer.Option(
            min=0,
            help="under torchrun: sort each pass's samples by size (the tokens the DiT reads) inside blocks of this "
            "many rounds of its shuffled order (a round: one sample a rank) and shuffle each block's rounds, so the "
            "ranks of a round hold samples of like size; a sharded round runs at the pace of its largest sample (32: "
            "about 13 % less time a step at 2 MP on 8 GPUs); 0 draws each pass as shuffled",
        ),
    ] = 0,
    reference_place: Annotated[
        ReferencePlace,
        typer.Option(
            help="where the sample lies against the drawn page among the DiT's positions (with --full; written into "
            "the checkpoints' config.json, so drawing reads it): over, MOSS-Image's own (each sample token at the place "
            "of the page token under it), or above (the sample's rows just above the page's first, nothing over the "
            "page: in the sibling pilot of 11 Nov a page drawn with another scribe's sample took that hand in 7 of 8 "
            "swaps, run B's in 1 of 8)",
        ),
    ] = "over",
    region_crops: Annotated[
        CropPlace | None,
        typer.Option(
            help="with --full: train on a cache of region crops (diffu-moss-cache-region-crops) whose crops lie there, over "
            "their regions' boxes or beside the page in their rows (its record gives the place, which must be this); "
            "written into the checkpoints' config.json as region_crops, so drawing knows the model reads region crops, "
            "with region_crop_index shared: every crop at reference index 1, told apart by its offset alone "
            "(default: whole samples)"
        ),
    ] = None,
    stop_at: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="train only to this step of the run, save a checkpoint there and stop, the learning rate's schedule "
            "still the whole run's (--steps): a chain of short jobs, each resumed from the last one's checkpoint, "
            "trains as one long job would",
        ),
    ] = None,
    seed: Annotated[int, typer.Option(help="the sample order, noise levels, noise and the LoRA's start")] = 0,
    profile_dir: Annotated[
        Path | None,
        typer.Option(
            help="record steps 4 to 6 with torch's profiler (CPU and CUDA), each rank's trace written here as "
            "trace_rank<rank>.json (a diagnostic: the training is the same)"
        ),
    ] = None,
    device: Annotated[str, typer.Option(help="where the DiT trains")] = "cuda",
) -> None:
    """Train MOSS-Image's DiT to draw from a reference image: a LoRA, or every weight (--full); under torchrun, every
    weight sharded over the ranks by FSDP2."""
    if not full and (
        ema is not None
        or save_state
        or resume is not None
        or muon_momentum_dtype is not MomentumDtype.FLOAT32
        or not gradient_checkpointing
        or not reshard_after_forward
        or uncheckpointed_blocks
        or replicas != 1
    ):
        raise typer.BadParameter(
            "--ema, --save-state, --resume, --muon-momentum-dtype, --no-gradient-checkpointing, "
            "--uncheckpointed-blocks, --no-reshard-after-forward and --replicas are a full fine-tune's: give --full"
        )
    if model is not None and not encode_text:
        raise typer.BadParameter("--model gives the text encoder of --encode-text: give --encode-text")
    rate = {} if learning_rate is None else {"learning_rate": learning_rate}  # else each kind's own default
    ranks, device = joined(device, replicas)
    if ranks.main and ranks.mesh is not None and ranks.mesh.ndim == 2:
        groups, size = ranks.mesh.shape
        console.print(f"HSDP: the DiT copied over {groups} groups of {size} ranks, sharded within each")
    try:  # a ValidationError (an --ema outside (0, 1)) is a ValueError too
        full_settings = {
            "ema": ema,
            "save_state": save_state,
            "momentum_dtype": muon_momentum_dtype,
            "gradient_checkpointing": gradient_checkpointing,
            "reshard_after_forward": reshard_after_forward,
            "replicas": replicas,
            "uncheckpointed_blocks": uncheckpointed_blocks,
            **rate,
        }
        fine_tune = FullSettings.model_validate(full_settings) if full else None
        run = {
            "steps": steps,
            "decay_steps": decay_steps,
            "decay_to": decay_to,
            "limit_pairs": limit_pairs,
            "encode_text": encode_text,
            "sigma_shift": sigma_shift,
            "caption_dropout": caption_dropout,
            "sample_dropout": sample_dropout,
            "grad_accumulation": samples_per_step,
            "size_block": size_block,
            "reference_place": reference_place,
            "region_crops": region_crops,
            "stop_at": stop_at,
            "save_every": save_every,
            "val_every": val_every,
        }
        settings = TrainSettings.model_validate(
            {**run, "seed": seed, "device": device, "full": fine_tune, **({} if full else rate)}
        )
        checkpoint = train(
            transformer,
            cache,
            out,
            settings,
            val_cache=val_cache,
            resume=resume,
            model=model,
            ranks=ranks,
            profile_dir=profile_dir,
            negative=negative,
        )
    except ValueError as error:  # an unfinished cache, a used run directory, a checkpoint not to resume: the arguments'
        raise typer.BadParameter(str(error)) from error
    finally:
        left()
    if not ranks.main:
        return
    trained = "the LoRA" if settings.full is None else "the DiT"
    console.print(f"{trained} after {settings.steps} steps -> {checkpoint}")


if __name__ == "__main__":
    app()
