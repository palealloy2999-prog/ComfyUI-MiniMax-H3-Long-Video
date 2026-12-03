# SPDX-License-Identifier: GPL-3.0-only
"""User-authored segments; the original sampler's schema and behavior stay intact."""

import hashlib
from bisect import bisect_right
from dataclasses import dataclass

from comfy.ldm.minimax.model import FRAME_PER_TOKEN
from comfy_api.latest import InputImpl, io, ui

from . import nodes as legacy
from .timeline import FPS, Segment, _guide_instruction


LONG_H3_REFERENCE_SEGMENT = io.Custom("MINIMAX_H3_LONG_REFERENCE_SEGMENT_V2")


def _ordered_inputs(values, prefix, maximum=None):
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError("{} inputs must be a dictionary".format(prefix))
    for name in values:
        suffix = name[len(prefix):] if isinstance(name, str) and name.startswith(prefix) else ""
        if not suffix.isascii() or not suffix.isdecimal():
            raise ValueError("{} inputs must use numbered pin names".format(prefix))
        if maximum is not None and int(suffix) >= maximum:
            raise ValueError("{} inputs exceed their supported pin range".format(prefix))
    return {name: values[name] for name in sorted(
        values, key=lambda name: int(name[len(prefix):])) if values[name] is not None}


def _prepare_segment_references(vae, audio_vae, width, height, raw_frames, value, pin):
    videos = {}
    for name, frames in value.ref_videos.items():
        if frames is None:
            continue
        count = frames.shape[0]
        if count == 0:
            raise ValueError("{}.{} has no frames; supply a nonempty reference video".format(pin, name))
        if count < 5:
            # H3's shortest encodable video is five frames. Hold the last
            # supplied frame without changing reference labels or soundtracks.
            frames = legacy.torch.cat((frames, frames[-1:].expand(5 - count, *frames.shape[1:])), dim=0)
        videos[name] = frames
    return legacy._prepare_references(
        vae, audio_vae, width, height, raw_frames, value.ref_image_size,
        value.ref_images, videos, value.ref_video_audios, value.ref_audios)


@dataclass(frozen=True)
class ReferenceSegment:
    prompt: str
    length: int
    ref_image_size: str
    ref_images: dict
    ref_videos: dict
    ref_video_audios: dict
    ref_audios: dict
    inherit_previous_latent: bool = True


class MiniMaxH3LongReferenceSegment(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        standard = legacy.h3.MiniMaxH3ReferenceToVideo.define_schema()
        inputs = [item for item in standard.inputs
                  if item.id not in {"clip", "vae", "audio_vae", "width", "height"}]
        length = next(item for item in inputs if item.id == "length")
        length.step = 1
        length.tooltip = (
            "Delivered frame count at 24 fps. One sampling pass; guide frames and "
            "H3 grid padding are added internally and removed from the final video.")
        inputs.append(io.Boolean.Input(
            "inherit_previous_latent", default=True, optional=True,
            tooltip="At this segment's start, use the preceding segment's video/audio latent as a continuation guide. Disable for a hard cut. The first segment starts fresh."))
        return io.Schema(
            node_id="MiniMaxH3LongReferenceSegment",
            display_name="MiniMax H3 Long Reference Segment",
            category="sampling/minimax",
            description="One local H3 prompt and its references. Prompt timestamps start at zero.",
            inputs=inputs,
            outputs=[LONG_H3_REFERENCE_SEGMENT.Output("segment")],
        )

    @classmethod
    def execute(cls, prompt, length, ref_image_size="match", ref_images=None,
                ref_videos=None, ref_video_audios=None, ref_audios=None,
                inherit_previous_latent=True):
        if not isinstance(prompt, str):
            raise ValueError("segment prompt must be text")
        if type(length) is not int or not 5 <= length <= 3600:
            raise ValueError("segment length must be an integer from 5 to 3600 frames")
        if ref_image_size not in ("match", "max"):
            raise ValueError("ref_image_size must be match or max")
        if type(inherit_previous_latent) is not bool:
            raise ValueError("inherit_previous_latent must be a boolean")
        images = _ordered_inputs(ref_images, "ref_image_", 9)
        videos = _ordered_inputs(ref_videos, "ref_video_", 3)
        soundtracks = _ordered_inputs(ref_video_audios, "ref_video_audio_", 3)
        audios = _ordered_inputs(ref_audios, "ref_audio_", 3)
        for name in soundtracks:
            if "ref_video_" + name.rsplit("_", 1)[-1] not in videos:
                raise ValueError("reference video audio requires the same-numbered reference video")
        return io.NodeOutput(ReferenceSegment(
            prompt, length, ref_image_size, images, videos, soundtracks, audios,
            inherit_previous_latent))


def _plan_segments(values, context_frames, has_initial_latent):
    ordered = _ordered_inputs(values, "segment_")
    if not ordered:
        raise ValueError("connect at least one reference segment")
    result = []
    output_start = 0
    for index, (pin, value) in enumerate(ordered.items()):
        if not isinstance(value, ReferenceSegment):
            raise ValueError("{} must come from MiniMax H3 Long Reference Segment".format(pin))
        context = context_frames if (index or has_initial_latent) and getattr(value, "inherit_previous_latent", True) else 0
        if index and context:
            previous_segment = result[-1][2]
            available = previous_segment.context_frames + previous_segment.output_frames
            context = max(frames for frames in (5, 22, 39) if frames <= min(context, available))
        segment = Segment(index, legacy.h3.align_frame_count(context + value.length),
                          context, output_start, value.length)
        result.append((pin, value, segment))
        output_start += value.length
    return result


def _segment_fingerprint(graph, unique_id, pin, value, model, clip, sampler,
                         sigmas, initial_latent, *, delivered_tail=False):
    # Include only this segment's source graph, so editing a later segment can
    # reuse the preceding checkpoints. Still include all shared model inputs.
    if isinstance(graph, dict) and str(unique_id) in graph:
        # The effective switch is already represented by context_frames in the
        # checkpoint lineage. Omit the new input from graph hashes so missing,
        # default ON and changes to the first segment keep compatible caches.
        graph = {node_id: {**node, "inputs": {
            name: item for name, item in node.get("inputs", {}).items()
            if name != "inherit_previous_latent"}}
            if node.get("class_type") == "MiniMaxH3LongReferenceSegment" else node
            for node_id, node in graph.items()}
        root = graph[str(unique_id)]
        inputs = dict(root.get("inputs", {}))
        inputs.pop("initial_latent", None)
        link = inputs.get("segments." + pin, inputs.get(pin))
        inputs["ref_image_segment"] = link
        graph = {**graph, str(unique_id): {**root, "inputs": inputs}}
    base = legacy._generation_fingerprint(
        graph, unique_id, model, clip, sampler, sigmas, value.ref_image_size,
        initial_latent, value.ref_images, value.ref_videos,
        value.ref_video_audios, value.ref_audios)
    prefix = "manual-segments-v2:delivered-tail-v1:" if delivered_tail else "manual-segments-v2:"
    return hashlib.sha256((prefix + base).encode("utf-8")).hexdigest()


def _add_segment_continuation_guide(conditioning, previous, context_frames, previous_segment):
    if previous_segment is None:
        return legacy._add_continuation_guide(conditioning, previous, context_frames)
    video, audio = legacy._streams(previous)
    end_frame = previous_segment.context_frames + previous_segment.output_frames
    start_frame = end_frame - context_frames
    starts = [0]
    for index in range(video.shape[2]):
        starts.append(starts[-1] + FRAME_PER_TOKEN[index % len(FRAME_PER_TOKEN)])
    # Keep complete tokens before the delivered endpoint. Start on a five-token
    # chunk boundary so the guide retains H3's native 1,4,4,4,4 frame pattern.
    start_token = max(0, bisect_right(starts, start_frame) - 1) // 5 * 5
    end_token = bisect_right(starts, end_frame) - 1
    audio_end = round(end_frame / FPS * legacy.h3.AUDIO_LATENT_FPS)
    audio_steps = round(context_frames / FPS * legacy.h3.AUDIO_LATENT_FPS)
    if start_frame < 0 or end_token <= start_token or audio.shape[-1] < audio_end:
        raise ValueError("the previous H3 AV latent is shorter than the delivered continuation guide")
    video_guide = {
        "resolved_frame_index": starts[start_token] - start_frame,
        "latent": video[:, :, start_token:end_token].detach().clone(),
    }
    audio_guide = {"resolved_frame_index": 0,
                   "audio_latent": audio[..., audio_end - audio_steps:audio_end].detach().clone()}
    keyframes = list(conditioning[0][1].get("minimax_keyframes", []))
    if video_guide["resolved_frame_index"] == 0:
        video_guide["audio_latent"] = audio_guide["audio_latent"]
        keyframes.append(video_guide)
    else:
        keyframes.extend((video_guide, audio_guide))
    return legacy.node_helpers.conditioning_set_values(conditioning, {"minimax_keyframes": keyframes})


class MiniMaxH3LongReferenceSamplerV2(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        original = legacy.MiniMaxH3LongReferenceSampler.define_schema()
        removed = {"prompt", "length", "max_raw_frames", "ref_image_size", "ref_images",
                   "ref_videos", "ref_video_audios", "ref_audios", "prompt_plan"}
        inputs = [item for item in original.inputs if item.id not in removed]
        next(item for item in inputs if item.id == "cache_name").default = "h3_long_video_v2"
        next(item for item in inputs if item.id == "initial_latent").tooltip = (
            "Retained for saved workflow compatibility. The v2 sampler always starts its first segment fresh.")
        inputs.append(io.Autogrow.Input(
            "segments", optional=True, template=io.Autogrow.TemplatePrefix(
                input=LONG_H3_REFERENCE_SEGMENT.Input("segment"),
                prefix="segment_", min=0, max=10),
            tooltip="Sample connected segments in numeric pin order. Each pin is one sampling pass."))
        return io.Schema(
            node_id="MiniMaxH3LongReferenceSamplerV2",
            display_name="MiniMax H3 Long Reference Sampler_v2",
            category="sampling/minimax",
            description="Sample up to 10 user-authored H3 segments with preceding AV latent guidance, then assemble one video.",
            inputs=inputs, hidden=original.hidden, outputs=original.outputs,
        )

    @classmethod
    def execute(cls, model, clip, vae, audio_vae, width, height, context_frames,
                noise_seed, sampler, sigmas, cache_name, resume,
                reroll_from_segment, crf, initial_latent=None, segments=None):
        initial_latent = None
        if not (32 <= width <= 4096 and 32 <= height <= 4096) or width % 32 or height % 32:
            raise ValueError("width and height must be multiples of 32 from 32 to 4096")
        context_frames = int(context_frames)
        if context_frames not in (22, 39):
            raise ValueError("context_frames must be 22 or 39")
        plan = _plan_segments(segments, context_frames, False)
        # Reroll selects checkpoints to preserve only when resuming. A fresh
        # run must not reject a stale index after segment pins are removed.
        if not resume:
            reroll_from_segment = -1
        if not -1 <= reroll_from_segment < len(plan):
            raise ValueError(
                "reroll_from_segment must be -1 or a connected segment index "
                "(0 to {} for {} connected segments); got {}. "
                "Set -1 to resume automatically.".format(len(plan) - 1, len(plan), reroll_from_segment))
        hidden = cls.hidden
        graph = hidden.prompt if hidden is not None else None
        unique_id = hidden.unique_id if hidden is not None else None
        cache_name = legacy._expand_cache_name(
            cache_name, graph, hidden.extra_pnginfo if hidden is not None else None)
        fingerprints = [_segment_fingerprint(
            graph, unique_id, pin, value, model, clip, sampler, sigmas, initial_latent,
            delivered_tail=segment.index > 0)
            for pin, value, segment in plan]
        project, master_path, relative_folder = legacy._output_paths(cache_name, resume, width, height)
        paths = [project / "latents" / "segment_{:04d}.safetensors".format(segment.index)
                 for _, _, segment in plan]
        predecessor = "root"
        expected = []
        for (_, value, segment), fingerprint in zip(plan, fingerprints):
            prompt_hash = legacy._prompt_hash(value.prompt)
            lineage = legacy._segment_lineage(fingerprint, predecessor, segment, prompt_hash)
            expected.append((prompt_hash, fingerprint, predecessor, lineage))
            predecessor = lineage
        # Check kept segments before overwriting prompts or the manifest.
        if resume and reroll_from_segment > 0:
            for (_, _, segment), path, details in zip(plan, paths, expected):
                if segment.index >= reroll_from_segment:
                    break
                if not path.is_file():
                    raise ValueError("segment {} checkpoint is missing".format(segment.index))
                with legacy.safe_open(str(path), framework="pt", device="cpu") as handle:
                    metadata = handle.metadata() or {}
                if not legacy._metadata_matches(
                        metadata, segment, details[0], width, height, noise_seed, *details[1:]):
                    raise ValueError("segment {} no longer matches the current generation inputs".format(segment.index))
        prompt_directory = project / "prompts"
        prompt_directory.mkdir(exist_ok=True)
        for _, value, segment in plan:
            legacy._atomic_text(prompt_directory / "segment_{:04d}.txt".format(segment.index), value.prompt)
        manifest = {
            "schema": legacy.SCHEMA_VERSION, "sampler_version": 2,
            "status": "sampling", "fps": FPS, "latent_format": "minimax_h3_av",
            "width": width, "height": height,
            "length": sum(segment.output_frames for _, _, segment in plan),
            "context_frames": context_frames, "seed": noise_seed,
            "prompt_source": "manual_segments", "segments": [],
        }
        manifest_path = project / "manifest.json"
        legacy._atomic_json(manifest_path, manifest)
        previous = initial_latent
        generated = False
        for (pin, value, segment), checkpoint, details in zip(plan, paths, expected):
            prompt_hash, fingerprint, predecessor, lineage = details
            reused = False
            if resume and not generated and (reroll_from_segment < 0 or segment.index < reroll_from_segment) and checkpoint.is_file():
                cached, metadata = legacy._load_segment(checkpoint)
                if legacy._metadata_matches(metadata, segment, prompt_hash, width, height,
                                            noise_seed, fingerprint, predecessor, lineage):
                    previous = cached
                    reused = True
                cached = None
            if not reused:
                generated = True
                refs, blocks = _prepare_segment_references(
                    vae, audio_vae, width, height, segment.raw_frames, value, pin)
                prompt = value.prompt
                if segment.context_frames:
                    prompt = _guide_instruction(segment.context_frames / FPS) + "\n\n" + prompt
                conditioning = legacy._conditioning(clip, prompt, refs, blocks)
                if segment.context_frames:
                    previous_segment = plan[segment.index - 1][2] if segment.index else None
                    conditioning = _add_segment_continuation_guide(
                        conditioning, previous, segment.context_frames, previous_segment)
                latent, _ = legacy.h3._empty_av_latent(width, height, segment.raw_frames)
                guider = legacy.custom_sampler.BasicGuider.execute(model, conditioning)[0]
                noise = legacy.custom_sampler.RandomNoise.execute(noise_seed)[0]
                sampled = legacy.custom_sampler.SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent)[0]
                previous = legacy._cpu_latent(sampled)
                metadata = {
                    "schema": legacy.SCHEMA_VERSION, "sampler_version": 2,
                    "index": segment.index, "raw_frames": segment.raw_frames,
                    "context_frames": segment.context_frames, "output_start": segment.output_start,
                    "output_frames": segment.output_frames, "width": width, "height": height,
                    "seed": noise_seed, "prompt_sha256": prompt_hash,
                    "generation_fingerprint": fingerprint, "predecessor_lineage": predecessor, "lineage": lineage,
                }
                legacy._save_segment(checkpoint, previous, metadata)
                refs = blocks = conditioning = latent = guider = noise = sampled = None
            entry = legacy._manifest_segment(
                segment, "reused" if reused else "generated", checkpoint, prompt_hash, noise_seed, lineage)
            entry.update({"input_pin": pin, "prompt_window_start": 0,
                          "prompt_window_end": value.length / FPS})
            manifest["segments"].append(entry)
            legacy._atomic_json(manifest_path, manifest)
        previous = model = clip = sampler = sigmas = initial_latent = segments = None
        manifest["status"] = "decoding"
        legacy._atomic_json(manifest_path, manifest)
        legacy._write_master(master_path, paths, [item[2] for item in plan], vae, audio_vae, width, height, crf)
        last_latent, _ = legacy._load_segment(paths[-1])
        manifest.update({"status": "complete", "master": master_path.name})
        legacy._atomic_json(manifest_path, manifest)
        video = InputImpl.VideoFromFile(str(master_path))
        preview = ui.PreviewVideo([ui.SavedResult(master_path.name, relative_folder, io.FolderType.output)])
        return io.NodeOutput(video, legacy._cpu_latent(last_latent), str(master_path), len(plan), ui=preview)
