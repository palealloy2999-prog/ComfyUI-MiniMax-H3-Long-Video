import asyncio
import copy
import hashlib
import inspect
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

from test_backend import AudioVAE, VideoVAE, h3, long_nodes, torch
from minimax_h3_long_video import nodes_v2 as v2


def segment(prompt="A continuous shot", length=124, **kwargs):
    return v2.MiniMaxH3LongReferenceSegment.execute(prompt, length, **kwargs)[0]


class V2Tests(unittest.TestCase):
    def test_discovery_and_schema_contracts(self):
        registered = asyncio.run(long_nodes.MiniMaxH3LongVideoExtension().get_node_list())
        self.assertIn(v2.MiniMaxH3LongReferenceSamplerV2, registered)
        self.assertIn(v2.MiniMaxH3LongReferenceSegment, registered)
        standard = h3.MiniMaxH3ReferenceToVideo.define_schema()
        sub = v2.MiniMaxH3LongReferenceSegment.define_schema()
        self.assertEqual([item.id for item in sub.inputs[:-1]], [
            item.id for item in standard.inputs
            if item.id not in {"clip", "vae", "audio_vae", "width", "height"}])
        switch = sub.inputs[-1]
        self.assertEqual(switch.id, "inherit_previous_latent")
        self.assertTrue(switch.default)
        self.assertTrue(switch.optional)
        self.assertEqual(len(sub.outputs), 1)
        schema = v2.MiniMaxH3LongReferenceSamplerV2.define_schema()
        self.assertEqual(schema.display_name, "MiniMax H3 Long Reference Sampler_v2")
        dynamic = next(item for item in schema.inputs if item.id == "segments")
        self.assertEqual((dynamic.template.min, dynamic.template.max), (0, 10))
        self.assertTrue(dynamic.optional)
        for cls in (v2.MiniMaxH3LongReferenceSegment, v2.MiniMaxH3LongReferenceSamplerV2):
            schema = cls.define_schema()
            parameters = inspect.signature(cls.execute).parameters
            self.assertEqual({item.id for item in schema.inputs}, set(parameters))
            cls.GET_NODE_INFO_V1()
        # Constructing v2 schemas must not mutate schemas of existing nodes.
        self.assertEqual(next(item for item in h3.MiniMaxH3ReferenceToVideo.define_schema().inputs
                              if item.id == "length").step, 17)
        old = long_nodes.MiniMaxH3LongReferenceSampler.define_schema()
        self.assertIn("prompt", [item.id for item in old.inputs])
        self.assertEqual(next(item for item in old.inputs if item.id == "cache_name").default,
                         "h3_long_video")

    def test_frame_counts_are_exact_and_never_split_or_reversed(self):
        values = {"segment_9": segment(length=3600), "segment_2": segment(length=124),
                  "segment_0": segment(length=5)}
        plan = v2._plan_segments(values, 22, False)
        self.assertEqual([item[0] for item in plan], ["segment_0", "segment_2", "segment_9"])
        self.assertEqual([item[2].output_frames for item in plan], [5, 124, 3600])
        self.assertEqual([item[2].output_start for item in plan], [0, 5, 129])
        self.assertEqual([item[2].context_frames for item in plan], [0, 5, 22])
        self.assertTrue(all(item[2].raw_frames % 17 == 5 for item in plan))
        self.assertEqual(len(v2._plan_segments(
            {"segment_{}".format(i): segment() for i in range(10)}, 39, True)), 10)
        self.assertEqual(v2._plan_segments({"segment_0": segment()}, 39, True)[0][2].context_frames, 39)

    def test_old_segment_and_workflow_defaults_still_inherit(self):
        old = v2.ReferenceSegment("old", 73, "match", {}, {}, {}, {})
        self.assertTrue(old.inherit_previous_latent)
        old.__dict__.pop("inherit_previous_latent")
        self.assertTrue(old.inherit_previous_latent)
        plan = v2._plan_segments({"segment_0": old, "segment_1": old}, 22, False)
        self.assertEqual([item[2].context_frames for item in plan], [0, 22])
        workflow = json.loads((Path(__file__).resolve().parents[1] /
            "sample/minimax_pi-H3-KJ-Sol_long_video.json").read_text(encoding="utf-8"))
        old_nodes = [n for n in workflow["nodes"] if n["type"] == "MiniMaxH3LongReferenceSegment"]
        self.assertTrue(old_nodes)
        for node in old_nodes:
            # The new widget is appended after the three existing widget values.
            value = v2.MiniMaxH3LongReferenceSegment.execute(*node["widgets_values"])[0]
            self.assertTrue(value.inherit_previous_latent)
            self.assertEqual(value.prompt, node["widgets_values"][0])

    def test_switch_graph_input_preserves_legacy_fingerprints(self):
        graph = {
            "1": {"class_type": "MiniMaxH3LongReferenceSegment", "inputs": {"prompt": "A", "length": 73}},
            "2": {"class_type": "MiniMaxH3LongReferenceSamplerV2", "inputs": {"segments.segment_0": ["1", 0]}},
        }
        args = ("2", "segment_0", segment("A", 73), None, None, "sampler", torch.tensor([1., 0.]), None)
        old_graph = copy.deepcopy(graph)
        old_graph["2"]["inputs"]["ref_image_segment"] = ["1", 0]
        base = long_nodes._generation_fingerprint(
            old_graph, "2", None, None, "sampler", args[-2], "match", None, {}, {}, {}, {})
        legacy_hash = hashlib.sha256(("manual-segments-v2:" + base).encode()).hexdigest()
        self.assertEqual(v2._segment_fingerprint(graph, *args), legacy_hash)
        for flag in (True, False):
            graph["1"]["inputs"]["inherit_previous_latent"] = flag
            self.assertEqual(v2._segment_fingerprint(graph, *args), legacy_hash)
        graph["1"]["inputs"]["inherit_previous_latent"] = ["3", 0]
        graph["3"] = {"class_type": "PrimitiveBoolean", "inputs": {"value": False}}
        self.assertEqual(v2._segment_fingerprint(graph, *args), legacy_hash)

    def test_invalid_pins_and_segment_values(self):
        for values in ({}, {"segment_bad": segment()}, {"segment_0": "text"}):
            with self.assertRaises(ValueError):
                v2._plan_segments(values, 22, False)
        for length in (0, -1, True, 1.5, 3601):
            with self.assertRaises(ValueError):
                segment(length=length)
        with self.assertRaisesRegex(ValueError, "same-numbered"):
            segment(ref_video_audios={"ref_video_audio_0": object()})

    def test_only_connected_segments_are_used_without_a_backend_pin_limit(self):
        plan = v2._plan_segments({"segment_9": None, "segment_3": segment()}, 22, False)
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0][0], "segment_3")
        plan = v2._plan_segments({"segment_{}".format(i): segment() for i in range(25)}, 22, False)
        self.assertEqual(len(plan), 25)
        self.assertEqual(plan[-1][0], "segment_24")

    def test_short_reference_videos_are_encoded_and_keep_labels_and_audio(self):
        class ReferenceVideoVAE:
            def encode(self, frames):
                encoded.append(frames.clone())
                return torch.zeros(1, 24, h3.video_latent_t(frames.shape[0]), 2, 2)
        for count in (1, 2, 4, 5, 22):
            with self.subTest(count=count):
                encoded = []
                frames = (torch.arange(count, dtype=torch.float32) / max(1, count - 1)).reshape(-1, 1, 1, 1).expand(-1, 32, 32, 3)
                audio = {"waveform": torch.zeros(1, 2, 800), "sample_rate": 32000}
                value = segment(ref_videos={"ref_video_0": frames},
                                ref_video_audios={"ref_video_audio_0": audio})
                with mock.patch.object(h3, "_encode_ref_audio", return_value=(torch.zeros(1, 32, 2, 8), 8)) as encode_audio:
                    items, blocks = v2._prepare_segment_references(
                        ReferenceVideoVAE(), AudioVAE(), 32, 32, 124, value, "segment_0")
                self.assertEqual(encoded[0].shape[0], max(5, count))
                torch.testing.assert_close(encoded[0][-1], frames[-1])
                self.assertEqual([item["type"] for item in items], ["audio", "video"])
                self.assertEqual(blocks[0]["kind"], "video_audio")
                encode_audio.assert_called_once_with(mock.ANY, audio)
                self.assertEqual(frames.shape[0], count)
        with self.assertRaisesRegex(ValueError, r"segment_3.ref_video_0 has no frames"):
            v2._prepare_segment_references(None, None, 32, 32, 124,
                segment(ref_videos={"ref_video_0": torch.zeros(0, 32, 32, 3)}), "segment_3")

    def test_reference_numbering_is_numeric_and_video_audio_stays_paired(self):
        a, b, c = object(), object(), object()
        value = segment(ref_images={"ref_image_2": b, "ref_image_0": a},
                        ref_videos={"ref_video_1": b},
                        ref_video_audios={"ref_video_audio_1": c},
                        ref_audios={"ref_audio_0": a})
        self.assertEqual(list(value.ref_images.values()), [a, b])
        self.assertIs(value.ref_video_audios["ref_video_audio_1"], c)

    def test_segment_fingerprint_tracks_own_source_graph(self):
        graph = {
            "1": {"class_type": "Loader", "inputs": {"name": "model"}},
            "2": {"class_type": "Segment", "inputs": {"prompt": "first"}},
            "3": {"class_type": "Segment", "inputs": {"prompt": "second"}},
            "4": {"class_type": "SamplerV2", "inputs": {
                "model": ["1", 0], "segments.segment_0": ["2", 0],
                "segments.segment_1": ["3", 0]}},
        }
        def fingerprint(pin):
            return v2._segment_fingerprint(graph, "4", pin, segment(), None, None,
                                           "sampler", torch.tensor([1., 0.]), None)
        first, second = fingerprint("segment_0"), fingerprint("segment_1")
        graph["3"]["inputs"]["prompt"] = "changed"
        self.assertEqual(first, fingerprint("segment_0"))
        self.assertNotEqual(second, fingerprint("segment_1"))
        graph["1"]["inputs"]["name"] = "another model"
        self.assertNotEqual(first, fingerprint("segment_0"))

    def test_continuation_guide_stays_before_delivered_endpoint(self):
        for context in (22, 39):
            for length in (5, 6, 73, 124, 360, 362):
                with self.subTest(context=context, length=length):
                    previous_segment = v2._plan_segments(
                        {"segment_0": segment(length=length)}, context, True)[0][2]
                    video_steps = h3.video_latent_t(previous_segment.raw_frames)
                    audio_steps = round(previous_segment.raw_frames / 24 * 40)
                    video = torch.arange(video_steps, dtype=torch.float32).reshape(1, 1, -1, 1, 1).expand(1, 24, -1, 2, 2)
                    audio = torch.arange(audio_steps, dtype=torch.float32).reshape(1, 1, 1, -1).expand(1, 32, 2, -1)
                    previous = {"samples": long_nodes.comfy.nested_tensor.NestedTensor((video, audio))}
                    sentinel = {"resolved_frame_index": 0, "image": "existing"}
                    original = [[torch.zeros(1, 1, 1), {"minimax_keyframes": [sentinel]}]]
                    result = v2._add_segment_continuation_guide(original, previous, context, previous_segment)
                    keys = result[0][1]["minimax_keyframes"]
                    self.assertIs(keys[0], sentinel)
                    self.assertEqual(len(original[0][1]["minimax_keyframes"]), 1)
                    vguide = next(k for k in keys if "latent" in k)
                    aguide = next(k for k in keys if "audio_latent" in k)
                    first = int(vguide["latent"][0, 0, 0, 0, 0])
                    last = int(vguide["latent"][0, 0, -1, 0, 0]) + 1
                    starts = [0]
                    for i in range(video_steps):
                        starts.append(starts[-1] + v2.FRAME_PER_TOKEN[i % 5])
                    endpoint = previous_segment.context_frames + previous_segment.output_frames
                    self.assertEqual(first % 5, 0)
                    self.assertLessEqual(starts[last], endpoint)
                    self.assertLessEqual(endpoint - starts[last], 3)
                    self.assertEqual(vguide["resolved_frame_index"], starts[first] - (endpoint - context))
                    self.assertEqual(aguide["audio_latent"][0, 0, 0, -1], round(endpoint / 24 * 40) - 1)
                    self.assertEqual(aguide["audio_latent"].shape[-1], round(context / 24 * 40))

    def test_continuation_fingerprint_invalidates_old_guidance_only(self):
        args = (None, None, "segment_0", segment(), None, None,
                "sampler", torch.tensor([1., 0.]), None)
        before = v2._segment_fingerprint(*args)
        self.assertEqual(before, v2._segment_fingerprint(*args, delivered_tail=False))
        self.assertNotEqual(before, v2._segment_fingerprint(*args, delivered_tail=True))

    def test_short_segments_never_use_padding_to_fill_the_next_guide(self):
        for length, expected in ((5, 5), (6, 5), (21, 5), (22, 22), (38, 22), (39, 39)):
            with self.subTest(length=length):
                plan = v2._plan_segments({"segment_0": segment(length=length),
                                         "segment_1": segment(length=5),
                                         "segment_2": segment(length=5)}, 39, False)
                self.assertEqual(plan[1][2].context_frames, expected)
                for index in (1, 2):
                    previous = plan[index - 1][2]
                    latent, _ = h3._empty_av_latent(32, 32, previous.raw_frames)
                    result = v2._add_segment_continuation_guide(
                        [[torch.zeros(1, 1, 1), {}]], latent, plan[index][2].context_frames, previous)
                    self.assertTrue(result[0][1]["minimax_keyframes"])

    def test_sequential_sampling_references_guides_resume_and_reroll(self):
        prompts, references, guides, latents = [], [], [], []
        def encode(clip, text, refs, blocks):
            prompts.append(text)
            return [[torch.zeros((1, 1, 1)), {}]]
        def prepare(*args):
            references.append(args[6:])
            return [], []
        def guider(model, cond):
            guides.append(cond[0][1].get("minimax_keyframes", []))
            return ("guider",)
        def sample(noise, guider, sampler, sigmas, latent):
            latents.append(latent)
            return (latent,)
        def write(path, *args):
            path.write_bytes(b"mp4")
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            project = Path(directory)
            (project / "latents").mkdir()
            for target, name, kwargs in (
                (long_nodes, "_output_paths", {"return_value": (project, project / "master.mp4", "test")}),
                (long_nodes, "_prepare_references", {"side_effect": prepare}),
                (long_nodes, "_conditioning", {"side_effect": encode}),
                (long_nodes, "_write_master", {"side_effect": write}),
                (long_nodes.custom_sampler.BasicGuider, "execute", {"side_effect": guider}),
                (long_nodes.custom_sampler.RandomNoise, "execute", {"return_value": ("noise",)}),
                (long_nodes.custom_sampler.SamplerCustomAdvanced, "execute", {"side_effect": sample}),
            ):
                stack.enter_context(mock.patch.object(target, name, **kwargs))
            local = "detailed_description: [Shot 1] At 00:00.000, use <Picture 1>."
            a = segment("first", ref_images={"ref_image_0": torch.zeros(1, 32, 32, 3)})
            b = segment(local, length=73, ref_audios={"ref_audio_0": {"sample_rate": 32000,
                          "waveform": torch.zeros(1, 2, 800)}})
            values = {"segment_1": b, "segment_0": a}
            def run(resume=False, reroll=-1):
                return v2.MiniMaxH3LongReferenceSamplerV2.execute(
                    None, None, VideoVAE(), AudioVAE(), 32, 32, "22", 7,
                    "sampler", torch.tensor([1., 0.]), "test", resume, reroll, 28,
                    segments=values)
            self.assertEqual(run()[3], 2)
            self.assertEqual(len(latents), 2)
            self.assertEqual(prompts[0], "first")
            self.assertTrue(prompts[1].endswith(local))
            self.assertIn("Segment time 00:00.000", prompts[1])
            self.assertEqual(guides[0], [])
            self.assertEqual(guides[1][0]["resolved_frame_index"], 0)
            self.assertEqual(guides[1][0]["latent"].shape[2], h3.video_latent_t(22))
            self.assertEqual(guides[1][0]["audio_latent"].shape[-1], round(22 / 24 * 40))
            self.assertTrue(all("noise_mask" not in latent for latent in latents))
            self.assertIs(references[0][0]["ref_image_0"], a.ref_images["ref_image_0"])
            self.assertIs(references[1][3]["ref_audio_0"], b.ref_audios["ref_audio_0"])
            manifest = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["length"], 197)
            self.assertEqual(manifest["sampler_version"], 2)
            self.assertEqual(manifest["segments"][1]["output_start"], 124)
            self.assertEqual(manifest["segments"][1]["prompt_window_start"], 0)
            self.assertEqual((project / "prompts/segment_0001.txt").read_text(encoding="utf-8"), local)
            run(True)
            self.assertEqual(len(latents), 2)
            values["segment_1"] = segment("second edited", length=73)
            run(True, 1)
            self.assertEqual(len(latents), 3)
            before = (project / "manifest.json").read_bytes()
            values["segment_0"] = segment("first edited")
            with self.assertRaisesRegex(ValueError, "current generation inputs"):
                run(True, 1)
            self.assertEqual((project / "manifest.json").read_bytes(), before)
            run(True)
            self.assertEqual(len(latents), 5)

            # A fresh second run must ignore a leftover resume-only reroll
            # index, even after reducing the number of connected segments.
            run(False, 5)
            self.assertEqual(len(latents), 7)
            values.pop("segment_1")
            run(False, 5)
            self.assertEqual(len(latents), 8)
            run(True)
            self.assertEqual(len(latents), 8)

            # With resume enabled, invalid indices must still fail before
            # changing existing checkpoints, prompts, or the manifest.
            before = {path: path.read_bytes() for path in project.rglob("*") if path.is_file()}
            for reroll in (-2, 1, 5):
                with self.subTest(reroll=reroll), self.assertRaisesRegex(ValueError, "reroll_from_segment"):
                    run(True, reroll)
            self.assertEqual({path: path.read_bytes() for path in project.rglob("*") if path.is_file()}, before)
            self.assertEqual(len(latents), 8)


    def test_v2_assembles_exact_frame_count_with_real_checkpoint_and_mp4_io(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            stack.enter_context(mock.patch.object(long_nodes.folder_paths, "get_output_directory", return_value=directory))
            stack.enter_context(mock.patch.object(long_nodes, "_prepare_references", return_value=([], [])))
            stack.enter_context(mock.patch.object(long_nodes, "_conditioning", side_effect=lambda *args: [[torch.zeros(1, 1, 1), {}]]))
            stack.enter_context(mock.patch.object(long_nodes.custom_sampler.BasicGuider, "execute", return_value=("guider",)))
            stack.enter_context(mock.patch.object(long_nodes.custom_sampler.RandomNoise, "execute", return_value=("noise",)))
            stack.enter_context(mock.patch.object(long_nodes.custom_sampler.SamplerCustomAdvanced, "execute",
                                                  side_effect=lambda *args: (args[-1],)))
            result = v2.MiniMaxH3LongReferenceSamplerV2.execute(
                None, None, VideoVAE(), AudioVAE(), 32, 32, "39", 7,
                "sampler", torch.tensor([1., 0.]), "video", False, -1, 28,
                segments={"segment_0": segment(length=5), "segment_1": segment(length=124),
                          "segment_2": segment(length=73)})
            with long_nodes.av.open(result[2]) as container:
                self.assertEqual(len(list(container.decode(video=0))), 202)
            manifest = json.loads((Path(result[2]).parent / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["length"], 202)
            self.assertEqual([item["context_frames"] for item in manifest["segments"]], [0, 5, 39])
            with long_nodes.av.open(result[2]) as container:
                audio = container.streams.audio[0]
                self.assertAlmostEqual(float(audio.duration * audio.time_base), 202 / 24, delta=0.04)
            # A single connected pin works even when its socket number is not zero.
            single = v2.MiniMaxH3LongReferenceSamplerV2.execute(
                None, None, VideoVAE(), AudioVAE(), 32, 32, "39", 7,
                "sampler", torch.tensor([1., 0.]), "single", False, -1, 28,
                segments={"segment_4": segment(length=124), "segment_9": None})
            self.assertEqual(single[3], 1)
            with long_nodes.av.open(single[2]) as container:
                self.assertEqual(len(list(container.decode(video=0))), 124)

    def test_mixed_cuts_resume_and_upscale_assembly(self):
        prompts, sample_markers = [], []
        values = {"segment_0": segment("A", 73), "segment_1": segment("B", 73),
                  "segment_2": segment("C", 73, inherit_previous_latent=False),
                  "segment_3": segment("D", 73)}

        def encode(clip, prompt, *args):
            prompts.append(prompt)
            return [[torch.zeros(1, 1, 1), {}]]

        def sample(*args):
            marker = len(sample_markers) + 1
            sample_markers.append(marker)
            video, audio = args[-1]["samples"].unbind()
            return ({"samples": long_nodes.comfy.nested_tensor.NestedTensor((
                torch.full_like(video, marker), torch.full_like(audio, marker)))},)

        def read_manifest(path):
            return json.loads((path / "manifest.json").read_text(encoding="utf-8"))

        def check_movie(path, cut_frame):
            with long_nodes.av.open(str(path)) as container:
                frames = list(container.decode(video=0))
            self.assertEqual(len(frames), 292)
            # VideoVAE ramps from black at local frame zero: a cut must retain it.
            self.assertLess(float(frames[cut_frame].to_ndarray(format="rgb24").mean()), 4)
            self.assertGreater(float(frames[cut_frame - 1].to_ndarray(format="rgb24").mean()), 100)
            with long_nodes.av.open(str(path)) as container:
                audio = container.streams.audio[0]
                self.assertAlmostEqual(float(audio.duration * audio.time_base), 292 / 24, delta=0.04)

        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            stack.enter_context(mock.patch.object(long_nodes.folder_paths, "get_output_directory", return_value=directory))
            stack.enter_context(mock.patch.object(long_nodes, "_prepare_references", return_value=([], [])))
            stack.enter_context(mock.patch.object(long_nodes, "_conditioning", side_effect=encode))
            stack.enter_context(mock.patch.object(long_nodes.custom_sampler.BasicGuider, "execute", return_value=("guider",)))
            stack.enter_context(mock.patch.object(long_nodes.custom_sampler.RandomNoise, "execute", return_value=("noise",)))
            stack.enter_context(mock.patch.object(long_nodes.custom_sampler.SamplerCustomAdvanced, "execute", side_effect=sample))
            guide = stack.enter_context(mock.patch.object(v2, "_add_segment_continuation_guide", wraps=v2._add_segment_continuation_guide))

            def run(resume=False):
                return v2.MiniMaxH3LongReferenceSamplerV2.execute(
                    None, None, VideoVAE(), AudioVAE(), 32, 32, "22", 7,
                    "sampler", torch.tensor([1., 0.]), "mixed", resume, -1, 18,
                    initial_latent={"unused": "first must start fresh"}, segments=values)

            result = run()
            source = Path(result[2]).parent
            manifest = read_manifest(source)
            self.assertEqual([e["context_frames"] for e in manifest["segments"]], [0, 22, 0, 22])
            self.assertEqual(manifest["length"], 292)
            self.assertEqual(prompts[0], "A")
            self.assertTrue(prompts[1].endswith("\n\nB"))
            self.assertEqual(prompts[2], "C")
            self.assertTrue(prompts[3].endswith("\n\nD"))
            self.assertEqual(guide.call_count, 2)
            self.assertEqual([call.args[1]["samples"].unbind()[0][0, 0, 0, 0, 0].item()
                              for call in guide.call_args_list], [1, 3])
            self.assertEqual([call.args[1]["samples"].unbind()[1][0, 0, 0, 0].item()
                              for call in guide.call_args_list], [1, 3])
            check_movie(result[2], 146)

            # Use the existing load/save/assemble path, mocking only the upscale
            # operation by enlarging spatial latent dimensions.
            job, count = long_nodes.MiniMaxH3LongUpscalePrepare.execute(result[2])
            self.assertEqual(count, 4)
            for index in range(count):
                loaded = long_nodes.MiniMaxH3LongSegmentLoad.execute(job, index)
                latent, token = loaded[0], loaded[6]
                video, audio = latent["samples"].unbind()
                enlarged = {"samples": long_nodes.comfy.nested_tensor.NestedTensor((
                    video.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1), audio))}
                progress = long_nodes.MiniMaxH3LongSegmentSave.execute(enlarged, token)[0]
            assembled = long_nodes.MiniMaxH3LongUpscaleAssemble.execute(progress, VideoVAE(), AudioVAE(), 18)
            check_movie(assembled[2], 146)
            self.assertEqual([e["context_frames"] for e in read_manifest(Path(assembled[2]).parent)["segments"]], [0, 22, 0, 22])

            # First-segment toggle has no effective impact and must keep all caches.
            values["segment_0"] = segment("A", 73, inherit_previous_latent=False)
            run(True)
            self.assertEqual(len(sample_markers), 4)
            self.assertTrue(all(e["status"] == "reused" for e in read_manifest(source)["segments"]))

            # Changing C regenerates C and D while keeping A and B.
            values["segment_2"] = segment("C", 73, inherit_previous_latent=True)
            run(True)
            self.assertEqual(len(sample_markers), 6)
            self.assertEqual([e["status"] for e in read_manifest(source)["segments"]],
                             ["reused", "reused", "generated", "generated"])
            values["segment_2"] = segment("C", 73, inherit_previous_latent=False)
            run(True)
            self.assertEqual(len(sample_markers), 8)

            # Resume after C: D still guides from C, even though C was a cut.
            (source / "latents/segment_0003.safetensors").unlink()
            partial = read_manifest(source)
            partial["status"] = "sampling"
            partial["segments"] = partial["segments"][:3]
            long_nodes._atomic_json(source / "manifest.json", partial)
            before_calls = guide.call_count
            run(True)
            self.assertEqual(len(sample_markers), 9)
            self.assertEqual(guide.call_count, before_calls + 1)
            self.assertEqual(guide.call_args.args[1]["samples"].unbind()[0][0, 0, 0, 0, 0].item(), 7)
            self.assertEqual(guide.call_args.args[1]["samples"].unbind()[1][0, 0, 0, 0].item(), 7)
            self.assertEqual([e["status"] for e in read_manifest(source)["segments"]],
                             ["reused", "reused", "reused", "generated"])


if __name__ == "__main__":
    unittest.main()
