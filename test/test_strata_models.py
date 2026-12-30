import importlib.util
import json
import os
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "strata_prepare", ROOT / "src" / "cpp" / "resources" / "strata_prepare.py"
)
bridge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bridge)


class StrataModelsTest(unittest.TestCase):
    def test_new_shape_catalog(self):
        registry = json.loads(
            (ROOT / "src" / "cpp" / "resources" / "server_models.json").read_text()
        )
        for family in ("glimmer", "nemochonk", "dsv41"):
            rows = [
                row
                for row in registry.values()
                if row.get("recipe") == "strata" and row["strata"]["family"] == family
            ]
            self.assertTrue(rows, family)
            for row in rows:
                sources = row.get("checkpoints", {"main": row.get("checkpoint")})
                revisions = row["strata"].get("revisions")
                if revisions:
                    self.assertEqual(set(sources), set(revisions))
                    self.assertTrue(
                        all(len(revision) == 40 for revision in revisions.values())
                    )
                else:
                    self.assertEqual(len(row["strata"]["revision"]), 40)
                if family == "nemochonk":
                    self.assertTrue({"tokenizer", "chat_template"} <= set(sources))
                if family == "dsv41":
                    self.assertTrue(
                        {"engram", "shard_2", "shard_3", "shard_4", "shard_5"}
                        <= set(sources)
                    )

    def test_new_shape_preparation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for family in ("glimmer", "nemochonk", "dsv41"):
                with self.subTest(family=family):
                    folder = root / family
                    folder.mkdir()
                    paths = {}
                    for role in (
                        "main",
                        "tokenizer",
                        "chat_template",
                        "engram",
                        "shard_2",
                        "shard_3",
                        "shard_4",
                        "shard_5",
                    ):
                        path = folder / role
                        path.touch()
                        paths[role] = str(path)

                    def write_tokenizer(*args):
                        destination = Path(args[1])
                        destination.mkdir(parents=True, exist_ok=True)
                        (destination / "vocab.json").write_text("{}")
                        (destination / "chat_template.jinja").touch()
                        return destination

                    setup = SimpleNamespace(
                        FAMILIES={},
                        OWN_PATH_FAMILIES={},
                        ram_gb=lambda: 64,
                        glimmer_tokenizer_dir=write_tokenizer,
                    )
                    glimmer_fit = SimpleNamespace(
                        launch_plan=Mock(
                            return_value=["--model", paths["main"], "--ctx", "4096"]
                        )
                    )
                    nemochonk_fit = SimpleNamespace(
                        launch_plan=Mock(return_value={"args": ["--ctx", "4096"]})
                    )
                    dsv41_fit = SimpleNamespace(
                        launch_plan=Mock(
                            return_value=[
                                "--model",
                                paths["main"],
                                "--max-context",
                                "4096",
                            ]
                        )
                    )
                    modules = {
                        "strata_control": SimpleNamespace(
                            glimmer_fit=glimmer_fit,
                            nemochonk_fit=nemochonk_fit,
                            dsv41_fit=dsv41_fit,
                        ),
                        "nemochonk_tokenizer": SimpleNamespace(
                            convert_files=write_tokenizer
                        ),
                        "strata_tokenizer": SimpleNamespace(
                            extract_dir=write_tokenizer
                        ),
                    }
                    # NemoChonk's converter takes its destination as the third argument.
                    modules["nemochonk_tokenizer"].convert_files = (
                        lambda _source, _template, destination: write_tokenizer(
                            None, destination
                        )
                    )
                    request = {
                        "selection": {
                            "family": family,
                            "model": "build",
                            "backends": ["cuda"],
                        },
                        "backend": "cuda",
                        "context": 4096,
                        "parallel": 1,
                        "paths": paths,
                        "args": [],
                        "output": str(folder),
                        "cache": str(folder / "cache"),
                        "executable": str(folder / "engine"),
                        "name": family,
                        "config": str(folder / "config.json"),
                        "drafting": "off",
                        "vram_gb": 16,
                    }
                    with patch.dict(sys.modules, modules):
                        bridge.prepare(setup, root, request)
                    config = json.loads(Path(request["config"]).read_text())
                    self.assertEqual(
                        config["arch"],
                        {
                            "glimmer": "muse-glimmer",
                            "nemochonk": "nemochonk",
                            "dsv41": "deepseek41",
                        }[family],
                    )
                    self.assertIn(paths["main"], config["args"])
                    self.assertEqual(config["aliases"], [family])
                    if family == "glimmer":
                        self.assertFalse(
                            glimmer_fit.launch_plan.call_args.kwargs["draft"]
                        )
                    elif family == "dsv41":
                        self.assertFalse(
                            dsv41_fit.launch_plan.call_args.kwargs["dspark"]
                        )
                        self.assertEqual(
                            dsv41_fit.launch_plan.call_args.kwargs["engram_path"],
                            Path(paths["engram"]),
                        )
                        dsv41_fit.launch_plan.return_value = [
                            "--model",
                            paths["main"],
                            "--max-context",
                            "32768",
                        ]
                        with patch.dict(sys.modules, modules):
                            with self.assertRaisesRegex(
                                ValueError, "planner requires 32768"
                            ):
                                bridge.prepare(setup, root, request)
                            Path(paths["shard_5"]).unlink()
                            with self.assertRaisesRegex(ValueError, "shard 5"):
                                bridge.prepare(setup, root, request)

    def test_qwen4_unsloth_revision_pins(self):
        registry = json.loads(
            (ROOT / "src" / "cpp" / "resources" / "server_models.json").read_text()
        )
        models = [
            row
            for row in registry.values()
            if row.get("recipe") == "strata"
            and row["strata"]["family"] == "qwen4"
            and row.get("checkpoints", {})
            .get("main", "")
            .startswith("unsloth/Qwen4-35B-A3B-GGUF:")
        ]
        self.assertTrue(models)
        for row in models:
            with self.subTest(model=row["strata"]["model"]):
                revision = (
                    "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c"
                    if row["strata"]["model"] == "UD-Q8_K_XL"
                    else "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda"
                )
                self.assertEqual(row["strata"]["revisions"]["main"], revision)
                self.assertEqual(
                    row["strata"]["revisions"]["shard_2"],
                    "85a51187d937d87d799be9a10fa30732ee31432c",
                )

    def test_qwen4_gguf_preparation(self):
        class AcquisitionRefused(RuntimeError):
            pass

        family = SimpleNamespace(
            ARCH="qwen4exp_q4_lite",
            GGUF_BUILDS=("UD-Q4_K_XL", "UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL"),
            GGUF_PROFILE_FILE="expert-profile-40x256.bin",
            GGUF_MTP_RT="mtp-rt",
            GGUF_MTP_CHAIN=(
                "tools/mtp_fetch.py",
                "tools/mtp_pack.py",
                "tools/mtp_rt.py",
            ),
            GGUF_MTP_WORKDIR="mtp-bf16",
            GGUF_MTP_PACKED="mtp-q8_0.gguf",
            MTP_REPO="Qwen/Qwen4-35B-A3B",
            HF_REVISION="hf-revision",
            TOKENIZER_DIR="tokenizer",
            TOKENIZER_FILE="tokenizer.json",
            CHAT_TEMPLATE_FILE="chat_template.jinja",
            MTP_CONFIG_KEY="qwen4_mtp",
            MTP_MODE_KEY="qwen4_mtp_mode",
            gguf_engine_args=lambda trunk, ple, **kwargs: [
                "--native",
                str(trunk),
                "--ple-gguf",
                str(ple),
                "--max-context",
                str(kwargs["ctx"]),
            ],
            model_key=lambda build: f"qwen4-35b-a3b-{build.lower()}",
            write_uniform_profile=lambda path: path.write_text(
                "profile", encoding="utf-8"
            ),
        )
        setup = SimpleNamespace(
            FAMILIES={},
            OWN_PATH_FAMILIES={},
            ROOT=None,
            acquisition=SimpleNamespace(AcquisitionRefused=AcquisitionRefused),
            qwen4_gguf_prepare=Mock(),
            run=Mock(),
            qwen4_tokenizer_dir=lambda model, out, engine, data: out,
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            setup.ROOT = root / "control"
            cache = root / "cache"
            trunk = cache / "trunk40.gguf"
            mtp = cache / "mtp-rt"
            setup.qwen4_gguf_prepare.return_value = trunk
            for name in family.GGUF_MTP_CHAIN:
                tool = setup.ROOT / name
                tool.parent.mkdir(parents=True, exist_ok=True)
                tool.write_text("", encoding="utf-8")

            def prepare_mtp_runtime(command):
                if Path(command[1]).name == "mtp_rt.py":
                    runtime = Path(command[command.index("--out") + 1])
                    runtime.mkdir(parents=True, exist_ok=True)
                    (runtime / "dense.bin").write_text("runtime", encoding="utf-8")

            setup.run.side_effect = prepare_mtp_runtime
            paths = {}
            for role, filename in (
                ("main", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
                ("shard_2", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
                ("tokenizer_json", "tokenizer.json"),
                ("tokenizer_config", "tokenizer_config.json"),
                ("chat_template", "chat_template.jinja"),
                ("generation_config", "generation_config.json"),
            ):
                path = root / filename
                path.write_text(role, encoding="utf-8")
                paths[role] = str(path)
            request = {
                "backend": "rocm",
                "context": 32768,
                "parallel": 1,
                "paths": paths,
                "output": str(root),
                "cache": str(cache),
                "offline": False,
                "executable": str(root / "strata"),
                "name": "Qwen4 GGUF",
                "args": [],
                "config": str(root / "config.json"),
                "drafting": "auto",
                "selection": {
                    "family": "qwen4",
                    "model": "UD-Q4_K_XL",
                    "format": "gguf",
                    "backends": ["rocm"],
                },
            }
            with patch.dict(
                sys.modules, {"strata_control": SimpleNamespace(qwen4_family=family)}
            ):
                bridge.prepare(setup, root, request)
            config = json.loads(Path(request["config"]).read_text(encoding="utf-8"))
            self.assertEqual(config["arch"], "qwen4exp_q4_lite")
            self.assertEqual(config["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")
            self.assertEqual(config["backend"], "hip")
            self.assertEqual(config["args"][0:2], ["--native", str(trunk)])
            self.assertEqual(config["args"][3], paths["shard_2"])
            self.assertEqual(config["qwen4_mtp"], str(mtp))
            self.assertEqual(config["qwen4_mtp_mode"], "auto")
            setup.qwen4_gguf_prepare.assert_called_once_with(
                cache, Path(paths["main"]), cache, "UD-Q4_K_XL", backend="hip"
            )
            self.assertEqual(setup.run.call_count, 3)
            fetch_command = setup.run.call_args_list[0].args[0]
            self.assertEqual(fetch_command[0], sys.executable)
            self.assertEqual(Path(fetch_command[1]).name, "mtp_fetch.py")
            self.assertNotIn("-I", fetch_command)
            self.assertIn(
                "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/hf-revision/",
                fetch_command,
            )
            legacy_prepare = setup.qwen4_gguf_prepare
            legacy_args = family.gguf_engine_args
            setup.qwen4_gguf_prepare = lambda folder, source, pack, build: trunk
            family.gguf_engine_args = (
                lambda trunk, ple, *, pack, profile, ctx, backend: [
                    "--native",
                    str(trunk),
                    "--ple-gguf",
                    str(ple),
                    "--max-context",
                    str(ctx),
                ]
            )
            with patch.dict(
                sys.modules, {"strata_control": SimpleNamespace(qwen4_family=family)}
            ):
                bridge.prepare(setup, root, request)
            setup.qwen4_gguf_prepare = legacy_prepare
            family.gguf_engine_args = legacy_args
            for quant, ple_quant in (
                ("UD-Q5_K_XL", "UD-Q5_K_XL"),
                ("UD-Q6_K_XL", "UD-Q6_K_XL"),
                ("UD-Q8_K_XL", "UD-Q6_K_XL"),
            ):
                with self.subTest(quant=quant):
                    request["selection"]["model"] = quant
                    request["paths"]["main"] = str(root / f"{quant}-shard1.gguf")
                    request["paths"]["shard_2"] = str(root / f"{ple_quant}-shard2.gguf")
                    with patch.dict(
                        sys.modules,
                        {"strata_control": SimpleNamespace(qwen4_family=family)},
                    ):
                        bridge.prepare(setup, root, request)
                    config = json.loads(
                        Path(request["config"]).read_text(encoding="utf-8")
                    )
                    self.assertEqual(
                        config["model_name"], f"qwen4-35b-a3b-{quant.lower()}"
                    )
                    self.assertEqual(config["args"][3], request["paths"]["shard_2"])
                    self.assertEqual(config["qwen4_mtp"], str(mtp))
                    setup.qwen4_gguf_prepare.assert_called_with(
                        cache,
                        Path(request["paths"]["main"]),
                        cache,
                        quant,
                        backend="hip",
                    )
            self.assertEqual(setup.run.call_count, 3)

            family.GGUF_BUILDS += ("GSQ-RCO-IQ2_S",)
            family.gguf_mtp_rt_name = lambda build: "mtp-rt-blk40"
            family.gguf_mtp_in_file = lambda build: True
            in_file_runtime = cache / "mtp-rt-blk40"
            in_file_runtime.mkdir()
            (in_file_runtime / "dense.bin").write_text("runtime", encoding="utf-8")
            setup.qwen4_gguf_file_mtp_rt = Mock(return_value=in_file_runtime)
            request["selection"]["model"] = "GSQ-RCO-IQ2_S"
            request["offline"] = True
            request["drafting"] = "mtp"
            with patch.dict(
                sys.modules, {"strata_control": SimpleNamespace(qwen4_family=family)}
            ):
                bridge.prepare(setup, root, request)
            config = json.loads(Path(request["config"]).read_text(encoding="utf-8"))
            self.assertEqual(config["qwen4_mtp"], str(in_file_runtime))
            del family.gguf_mtp_in_file
            del family.gguf_mtp_rt_name
            request["offline"] = False
            request["drafting"] = "auto"

            for quant, backends in bridge.QWEN4_EXTRA_GGUF_BACKENDS.items():
                with self.subTest(quant=quant):
                    request["selection"]["model"] = quant
                    request["name"] = f"Qwen4-35B-A3B-{quant}-Strata"
                    request["paths"]["main"] = str(root / f"{quant}-shard1.gguf")
                    request["paths"]["shard_2"] = str(root / f"{quant}-ple.gguf")
                    with patch.dict(
                        sys.modules,
                        {"strata_control": SimpleNamespace(qwen4_family=family)},
                    ):
                        bridge.prepare(setup, root, request)
                    config = json.loads(
                        Path(request["config"]).read_text(encoding="utf-8")
                    )
                    self.assertIn("rocm", backends)
                    self.assertEqual(config["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")
                    self.assertEqual(config["aliases"], [request["name"]])
                    self.assertEqual(config["args"][3], request["paths"]["shard_2"])
                    self.assertEqual(config["qwen4_mtp"], str(mtp))
                    setup.qwen4_gguf_prepare.assert_called_with(
                        cache,
                        Path(request["paths"]["main"]),
                        cache,
                        "UD-Q4_K_XL",
                        backend="hip",
                    )

            request["backend"] = "sycl"
            request["selection"]["backends"] = ["sycl"]
            request["selection"]["model"] = "UD-IQ2_M"
            with patch.dict(
                sys.modules, {"strata_control": SimpleNamespace(qwen4_family=family)}
            ):
                with self.assertRaisesRegex(ValueError, "Unsupported.*sycl.*UD-IQ2_M"):
                    bridge.prepare(setup, root, request)
                request["selection"]["model"] = "BF16"
                with self.assertRaisesRegex(ValueError, "Unsupported.*BF16"):
                    bridge.prepare(setup, root, request)
                for backend in ("cuda", "rocm", "sycl"):
                    request["backend"] = backend
                    request["selection"]["backends"] = [backend]
                    for quant in ("UD-IQ1_M", "UD-IQ1_S", "UD-IQ2_XS", "UD-IQ2_XXS"):
                        with self.subTest(backend=backend, quant=quant):
                            request["selection"]["model"] = quant
                            with self.assertRaisesRegex(
                                ValueError, f"Unsupported.*{quant}"
                            ):
                                bridge.prepare(setup, root, request)

    def test_qwen4_gguf_requested_mtp_fails_if_control_refuses_preparation(self):
        class AcquisitionRefused(RuntimeError):
            pass

        family = SimpleNamespace(
            ARCH="qwen4exp_q4_lite",
            GGUF_BUILDS=("UD-Q4_K_XL",),
            GGUF_PROFILE_FILE="expert-profile-40x256.bin",
            GGUF_MTP_RT="mtp-rt",
            GGUF_MTP_CHAIN=(
                "tools/mtp_fetch.py",
                "tools/mtp_pack.py",
                "tools/mtp_rt.py",
            ),
            GGUF_MTP_WORKDIR="mtp-bf16",
            GGUF_MTP_PACKED="mtp-q8_0.gguf",
            MTP_REPO="Qwen/Qwen4-35B-A3B",
            HF_REVISION="hf-revision",
            TOKENIZER_DIR="tokenizer",
            TOKENIZER_FILE="tokenizer.json",
            CHAT_TEMPLATE_FILE="chat_template.jinja",
            MTP_CONFIG_KEY="qwen4_mtp",
            MTP_MODE_KEY="qwen4_mtp_mode",
            gguf_engine_args=lambda *_, **__: ["--native", "trunk.gguf"],
            model_key=lambda build: f"qwen4-35b-a3b-{build.lower()}",
            write_uniform_profile=lambda path: path.write_text(
                "profile", encoding="utf-8"
            ),
        )
        setup = SimpleNamespace(
            FAMILIES={},
            OWN_PATH_FAMILIES={},
            ROOT=None,
            acquisition=SimpleNamespace(AcquisitionRefused=AcquisitionRefused),
            qwen4_gguf_prepare=Mock(return_value=Path("trunk.gguf")),
            run=Mock(side_effect=AcquisitionRefused("bundled Python is out of date")),
            qwen4_tokenizer_dir=lambda model, out, engine, data: out,
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            setup.ROOT = root / "control"
            for name in family.GGUF_MTP_CHAIN:
                tool = setup.ROOT / name
                tool.parent.mkdir(parents=True, exist_ok=True)
                tool.write_text("", encoding="utf-8")
            cache = root / "cache"
            paths = {}
            for role, filename in (
                ("main", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
                ("shard_2", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
                ("tokenizer_json", "tokenizer.json"),
                ("tokenizer_config", "tokenizer_config.json"),
                ("chat_template", "chat_template.jinja"),
                ("generation_config", "generation_config.json"),
            ):
                path = root / filename
                path.write_text(role, encoding="utf-8")
                paths[role] = str(path)
            request = {
                "backend": "rocm",
                "context": 32768,
                "parallel": 1,
                "paths": paths,
                "output": str(root),
                "cache": str(cache),
                "offline": False,
                "executable": str(root / "strata"),
                "name": "Qwen4 GGUF",
                "args": [],
                "config": str(root / "config.json"),
                "drafting": "mtp",
                "selection": {
                    "family": "qwen4",
                    "model": "UD-Q4_K_XL",
                    "format": "gguf",
                    "backends": ["rocm"],
                },
            }
            with patch.dict(
                sys.modules, {"strata_control": SimpleNamespace(qwen4_family=family)}
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "MTP was requested but could not be prepared"
                ):
                    bridge.prepare(setup, root, request)
            self.assertEqual(setup.run.call_count, 1)

    def test_qwen4_native_preparation(self):
        family = SimpleNamespace(
            ARCH="qwen4exp_q4_lite",
            TOKENIZER_DIR="tokenizer",
            TOKENIZER_FILE="tokenizer.json",
            CHAT_TEMPLATE_FILE="chat_template.jinja",
            MTP_CONFIG_KEY="qwen4_mtp",
            MTP_MODE_KEY="qwen4_mtp_mode",
            MTP_SPEC_CONFIG_KEY="qwen4_mtp_spec",
            FAMILY="qwen4-35b-a3b",
            MAIN_ENV={"STRATA_PREFILL_CPU_SHARE": "auto"},
            main_paths=lambda folder, build: {
                "pack": folder / "main" / build.lower() / "pack",
                "mtp_rt": folder / "main" / build.lower() / "mtp" / "rt",
            },
            main_engine_args=lambda paths, ple, **kwargs: [
                "--pack",
                str(paths["pack"]),
                "--ple-gguf",
                str(ple),
                "--max-context",
                str(kwargs["ctx"]),
            ],
            build_of_file=lambda path: (
                "Compact" if path.name == "Qwen4-35B-A3B-Compact.strata" else None
            ),
            engine_args=lambda model, ple, ctx, backend: [
                "--model",
                str(model),
                "--ple-gguf",
                str(ple),
                "--max-ctx",
                str(ctx),
            ],
            model_key=lambda build: f"qwen4-35b-a3b-{build.lower()}",
        )
        setup = SimpleNamespace(
            FAMILIES={},
            OWN_PATH_FAMILIES={},
            qwen4_tokenizer_dir=lambda model, out, engine, data: out,
            qwen4_main_prepare=Mock(
                return_value={"ok": True, "mtp_ok": True, "vision_ok": False}
            ),
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = {}
            for role, filename in (
                ("main", "Qwen4-35B-A3B-Compact.strata"),
                ("ple", "Qwen4-35B-A3B-PLE-Q4.gguf"),
                ("mtp", "Qwen4-35B-A3B-MTP.strata"),
                ("tokenizer_json", "tokenizer.json"),
                ("tokenizer_config", "tokenizer_config.json"),
                ("chat_template", "chat_template.jinja"),
                ("generation_config", "generation_config.json"),
            ):
                path = root / filename
                path.write_text(role, encoding="utf-8")
                paths[role] = str(path)
            request = {
                "backend": "rocm",
                "context": 32768,
                "parallel": 1,
                "paths": paths,
                "output": str(root),
                "cache": str(root / "cache"),
                "offline": True,
                "executable": str(root / "strata.exe"),
                "name": "Qwen4 compact",
                "args": [],
                "config": str(root / "config.json"),
                "drafting": "auto",
                "selection": {
                    "family": "qwen4",
                    "model": "Compact",
                    "backends": ["rocm"],
                },
            }
            with patch.dict(
                sys.modules, {"strata_control": SimpleNamespace(qwen4_family=family)}
            ):
                bridge.prepare(setup, root, request)
            config = json.loads(Path(request["config"]).read_text(encoding="utf-8"))
            self.assertEqual(config["arch"], "qwen4exp_q4_lite")
            self.assertEqual(config["model_name"], "qwen4-35b-a3b-compact")
            self.assertEqual(config["backend"], "hip")
            self.assertEqual(config["exe"], request["executable"])
            self.assertEqual(config["args"][0], "--pack")
            self.assertEqual(config["args"][3], paths["ple"])
            self.assertEqual(
                config["qwen4_mtp"],
                str(
                    root
                    / "cache"
                    / "models"
                    / family.FAMILY
                    / "main"
                    / "compact"
                    / "mtp"
                    / "rt"
                ),
            )
            self.assertEqual(config["qwen4_mtp_mode"], "auto")
            setup.qwen4_main_prepare.assert_called_once()

            setup.qwen4_main_prepare.return_value = {
                "ok": True,
                "mtp_ok": False,
                "vision_ok": False,
            }
            request["drafting"] = "dflash2"
            with patch.dict(
                sys.modules, {"strata_control": SimpleNamespace(qwen4_family=family)}
            ), patch.object(bridge, "prepare_drafting", return_value=[]) as prepare_df2:
                bridge.prepare(setup, root, request)
            config = json.loads(Path(request["config"]).read_text(encoding="utf-8"))
            self.assertEqual(config["qwen4_mtp_mode"], "auto")
            self.assertIsNone(setup.qwen4_main_prepare.call_args.args[4])
            self.assertEqual(prepare_df2.call_args.args[3]["qwen4_mtp_mode"], "auto")

            request["drafting"] = "mtp"
            with patch.dict(
                sys.modules, {"strata_control": SimpleNamespace(qwen4_family=family)}
            ):
                with self.assertRaisesRegex(RuntimeError, "MTP preparation failed"):
                    bridge.prepare(setup, root, request)

            request["drafting"] = "auto"
            setup.qwen4_main_prepare.reset_mock()
            request["parallel"] = 2
            with patch.dict(
                sys.modules, {"strata_control": SimpleNamespace(qwen4_family=family)}
            ):
                bridge.prepare(setup, root, request)
            config = json.loads(Path(request["config"]).read_text(encoding="utf-8"))
            self.assertEqual(config["exe"], request["executable"])
            self.assertEqual(config["args"][0:2], ["--model", paths["main"]])
            self.assertEqual(config["qwen4_mtp"], paths["mtp"])
            setup.qwen4_main_prepare.assert_not_called()

    def test_preparation(self):
        setup = SimpleNamespace(
            FAMILIES={"qwen": {"name": "qwen3.8-flash-next"}},
            OWN_PATH_FAMILIES={
                "qwen36": {"arch": "qwen35moe"},
                "ornith": {"arch": "qwen35moe"},
            },
            MODELS={"Q2_0": {}},
            get_llama_cpp=lambda: None,
            ram_gb=lambda: 64,
            kv_streaming_wanted=lambda *_: True,
            model_shards=lambda *_: 2,
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            request = {
                "backend": "rocm",
                "context": 262144,
                "parallel": 1,
                "paths": {
                    "main": str(root / "model.gguf"),
                    "shard_2": str(root / "model-2.gguf"),
                },
                "output": str(root),
                "cache": str(root / "cache"),
                "mtp_cache": str(root / "mtp"),
                "offline": False,
                "executable": str(root / "strata"),
                "name": "model",
                "args": ["--chunk", "512"],
                "config": str(root / "config.json"),
            }
            for family, model, tool in (
                ("qwen36", "Q8_0", "tools/strata_tokenizer.py"),
                ("qwen36", "UD-IQ1_M", "tools/strata_tokenizer.py"),
                ("ornith", "Q4_K_M", "tools/strata_tokenizer.py"),
                ("qwen", "Q2_0", "tools/iq_pack.py"),
            ):
                with self.subTest(family=family, model=model), patch.object(
                    bridge, "run_tool"
                ) as run, patch.object(
                    bridge, "prepare_mtp", return_value=root / "mtp" / "rt"
                ), patch.object(
                    bridge, "ple_shard", return_value=root / "model.gguf"
                ), patch.dict(
                    sys.modules,
                    {
                        "strata_control": SimpleNamespace(
                            drafting=SimpleNamespace(
                                hardware_for=lambda _: ("hip", ["gfx1201"]),
                                choice_of=lambda *_, **__: "mtp",
                                blocked_by=lambda *_, **__: False,
                            ),
                            drafting_fetch=SimpleNamespace(),
                        )
                    },
                ):
                    request["selection"] = {
                        "family": family,
                        "model": model,
                        "backends": ["rocm"],
                    }
                    bridge.prepare(setup, root, request)
                    config = json.loads(Path(request["config"]).read_text())
                    if family == "qwen":
                        self.assertEqual(
                            config["model_name"], "qwen3.8-flash-next-q2_0"
                        )
                        self.assertEqual(config["aliases"], [request["name"]])
                    self.assertEqual(run.call_args.args[1], tool)
                    args = config["args"]
                    self.assertEqual(args[args.index("--max-context") + 1], "262144")
                    self.assertEqual(config["user_args"], ["--chunk", "512"])
                    self.assertNotIn("--prefill", args)
                    self.assertEqual(config["backend"], "hip")
                    self.assertEqual(
                        args[args.index("--mtp") + 1],
                        (
                            "2"
                            if family in ("qwen36", "ornith")
                            else str(root / "mtp" / "rt")
                        ),
                    )
                    apu = {"available": True, "integrated": True}
                    discrete = {"available": True, "integrated": False}
                    for gpus, user_args, mapped in (
                        ([apu], [], True),
                        ([discrete], [], False),
                        ([apu, discrete], [], False),
                        ([discrete, apu], [], False),
                        ([{"available": False, "integrated": True}], [], False),
                        ([{"available": True}], [], False),
                        ([apu], ["--shared-expert-arena", "arena.bin"], False),
                        ([apu], ["--resident-experts"], False),
                        ([apu], ["--resident-budget-gib=8"], False),
                    ):
                        with self.subTest(gpus=gpus, user_args=user_args):
                            request["amd_gpu"] = gpus
                            request["args"] = ["--chunk", "512", *user_args]
                            bridge.prepare(setup, root, request)
                            config = json.loads(Path(request["config"]).read_text())
                            self.assertEqual(
                                "--mmap-experts" in config["args"],
                                mapped and family == "qwen",
                            )
                            self.assertEqual(
                                config["user_args"],
                                [
                                    "--chunk",
                                    "512",
                                    *[
                                        part
                                        for arg in user_args
                                        for part in arg.split("=", 1)
                                    ],
                                ],
                            )
                    request.pop("amd_gpu")
                    request["args"] = ["--chunk", "512"]

    def test_additional_expert_pack_preparation(self):
        """Prepare supported quants that are absent from Strata's menu."""
        registry = json.loads(
            (ROOT / "src" / "cpp" / "resources" / "server_models.json").read_text(
                encoding="utf-8"
            )
        )
        for name in (
            "Swift-1.5-IQ3_S_G8-Strata",
            "Qwen3.8-Flash-Next-Gyro-L-Strata",
        ):
            selection = registry[name]["strata"]
            family, model = selection["family"], selection["model"]
            setup = SimpleNamespace(
                FAMILIES={
                    family: {
                        "name": f"qwen3.8-flash-next-{family}",
                        "shards": 1 if family == "gyro" else 2,
                    }
                },
                OWN_PATH_FAMILIES={},
                MODELS={},
                ram_gb=lambda: 128,
            )
            setup.model_shards = lambda definition, quant, models=setup.MODELS: models[
                quant
            ].get("shards", definition["shards"])
            setup.kv_streaming_wanted = (
                lambda quant, _context, _kv, ram, models=setup.MODELS: ram
                >= models[quant]["ram_gb"] + 4
                and ram >= models[quant]["arena_gb"] + 16
            )
            with self.subTest(model=model), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                request = {
                    "selection": selection,
                    "backend": "rocm",
                    "context": 65536,
                    "parallel": 1,
                    "drafting": "off",
                    "paths": {
                        "main": str(root / "model.gguf"),
                        "shard_2": str(root / "model-2.gguf"),
                    },
                    "output": temp,
                    "cache": str(root / "pack"),
                    "executable": str(root / "strata"),
                    "name": name,
                    "args": [],
                    "config": str(root / "config.json"),
                }
                with patch.object(bridge, "run_tool") as run, patch.object(
                    bridge, "ple_shard", return_value=root / "model.gguf"
                ) as ple, patch.dict(
                    sys.modules,
                    {
                        "strata_control": SimpleNamespace(
                            drafting=SimpleNamespace(
                                hardware_for=lambda _: ("hip", ["gfx1201"]),
                                choice_of=lambda *_, **__: "off",
                                blocked_by=lambda *_, **__: False,
                            ),
                            drafting_fetch=SimpleNamespace(),
                        )
                    },
                ):
                    bridge.prepare(setup, root, request)
                    config = json.loads(
                        Path(request["config"]).read_text(encoding="utf-8")
                    )
                    self.assertEqual(
                        config["model_name"],
                        f"qwen3.8-flash-next-{family}-{model.lower()}",
                    )
                    self.assertEqual(config["aliases"], [name])
                    self.assertIn("--kv-resident", config["args"])
                    self.assertNotIn("--mtp", config["args"])
                    self.assertEqual(run.call_args.args[1], "tools/iq_pack.py")
                    self.assertEqual(
                        len(ple.call_args.args[1]), 1 if family == "gyro" else 2
                    )
                    del setup.MODELS[model]
                    del request["selection"]["preparation"]
                    with self.assertRaisesRegex(
                        ValueError, "No Strata preparation sizing"
                    ):
                        bridge.prepare(setup, root, request)

    def test_shape_preparation(self):
        setup = SimpleNamespace(
            FAMILIES={},
            OWN_PATH_FAMILIES={},
            hy4_tokenizer_dir=Mock(side_effect=lambda _, out, __: out),
        )
        tokenizer = SimpleNamespace(convert_files=Mock())
        vision_reader = SimpleNamespace(
            wanted=lambda *_args, **_kwargs: "gpu",
            choose=lambda folder, *_args, **_kwargs: SimpleNamespace(
                mode="gpu", exe=folder / "strata-vision-hip", note=""
            ),
            vision_section=lambda reader, base: {
                **base,
                "exe": str(reader.exe),
                "gpu": True,
            },
        )
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            sys.modules,
            {
                "inkling_tokenizer": tokenizer,
                "strata_control": SimpleNamespace(vision_reader=vision_reader),
            },
        ):
            root = Path(temp)
            (root / "strata-vision-hip").touch()
            for family, arch, model_format in (
                ("hy4", "hy4flash", "ready"),
                ("inkling", "inkling2_loop", "ready"),
                ("inkling", "inkling2_loop", "gguf"),
            ):
                with self.subTest(family=family, model_format=model_format):
                    request = {
                        "selection": {
                            "family": family,
                            "model": (
                                "UD-Q4_K_XL" if model_format == "gguf" else "SQ-10"
                            ),
                            "format": model_format,
                            "backends": ["rocm"],
                        },
                        "backend": "rocm",
                        "context": 32768,
                        "parallel": 1 if family == "hy4" else 64,
                        "drafting": "off",
                        "paths": {
                            key: str(root / key)
                            for key in (
                                "main",
                                "engram",
                                "vision",
                                "tokenizer",
                                "chat_template",
                                "dflash2",
                            )
                        },
                        "output": temp,
                        "cache": str(root / family),
                        "executable": str(root / f"strata-{family}"),
                        "name": "model",
                        "args": ["--chunk", "512"],
                        "config": str(root / "config.json"),
                    }
                    bridge.prepare(setup, root, request)
                    cfg = json.loads(Path(request["config"]).read_text())
                    self.assertEqual(cfg["arch"], arch)
                    self.assertEqual(cfg["parallel"], request["parallel"])
                    self.assertEqual(cfg["drafting"], "off")
                    self.assertIn("--vision", cfg["args"])
                    self.assertNotIn("--mtp", cfg["args"])
                    self.assertNotIn("--spec", cfg["args"])
                    self.assertNotIn("--dspark", cfg["args"])
                    if family == "inkling":
                        self.assertEqual(
                            cfg["env"]["STRATA_INK_DFLASH2"],
                            request["paths"]["dflash2"],
                        )
                    self.assertNotIn("--expert-profile", cfg["args"])
                    self.assertEqual("--engram" in cfg["args"], family == "hy4")
                    self.assertEqual(
                        cfg["args"][cfg["args"].index("--draft") + 1], "off"
                    )
                    request["drafting"] = "auto"
                    request["offline"] = False
                    with patch.object(bridge, "prepare_inkling_drafting") as probe:
                        bridge.prepare(setup, root, request)
                    self.assertEqual(probe.call_count, int(family == "inkling"))
                    if family == "inkling":
                        self.assertEqual(
                            probe.call_args.args[0]["user_args"], ["--chunk", "512"]
                        )
                        self.assertEqual(
                            probe.call_args.args[1:], (root / family, False)
                        )
                    cfg = json.loads(Path(request["config"]).read_text())
                    self.assertNotIn("--draft", cfg["args"])
                    self.assertNotIn("--dspark", cfg["args"])
            self.assertEqual(tokenizer.convert_files.call_count, 4)
            self.assertEqual(setup.hy4_tokenizer_dir.call_count, 2)

    def test_inkling_drafting_probe_cache(self):
        def measure(cfg, *_args, **_kwargs):
            cfg["drafting_probe"] = {"key": cfg["args"][-1], "decision": "on"}

        probe = SimpleNamespace(
            probe_run_config=Mock(side_effect=measure),
            note=lambda _: "Drafting measurement complete",
        )
        kind = SimpleNamespace(
            needs_drafting_probe=lambda cfg: cfg.get("drafting_probe", {}).get("key")
            != cfg["args"][-1],
            engine_args=lambda cfg, *_args, **_kwargs: cfg["args"],
        )
        env = Mock(return_value={"HF_HUB_OFFLINE": "1"})
        atomic = SimpleNamespace(
            write_text=lambda path, text: path.write_text(text, encoding="utf-8")
        )
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            sys.modules,
            {
                "serve": SimpleNamespace(inkling_kind=kind),
                "serve.server": SimpleNamespace(child_env=env),
                "strata_control": SimpleNamespace(atomic=atomic, inkling_probe=probe),
            },
        ):
            cache = Path(temp)
            for context, calls in (("32768", 1), ("32768", 1), ("65536", 2)):
                cfg = {"exe": "engine", "cwd": temp, "args": ["--max-context", context]}
                bridge.prepare_inkling_drafting(cfg, cache, True)
                self.assertEqual(probe.probe_run_config.call_count, calls)
                self.assertEqual(cfg["drafting_probe"]["key"], context)
                self.assertEqual(
                    json.loads((cache / "drafting.json").read_text()),
                    cfg["drafting_probe"],
                )
            self.assertTrue(env.call_args.kwargs["offline"])
            self.assertEqual(
                probe.probe_run_config.call_args.kwargs["env"],
                {"HF_HUB_OFFLINE": "1"},
            )

    def test_dflash_preparation_and_offline_reuse(self):
        drafting = SimpleNamespace(
            hardware_for=lambda _: ("cuda", ["sm_89"]),
            choice_of=Mock(return_value="dflash2"),
            blocked_by=Mock(return_value=False),
            data_dir_of=lambda _: Path("cache"),
            drafter_ready=Mock(return_value=True),
            provide_vocab=Mock(return_value=Path("draft_vocab.bin")),
        )
        fetch = SimpleNamespace(ensure_for=Mock(return_value=Path("draft.pack")))
        with patch.dict(
            sys.modules,
            {
                "strata_control": SimpleNamespace(
                    drafting=drafting, drafting_fetch=fetch
                )
            },
        ), patch.object(bridge, "prepare_mtp") as mtp:
            request = {
                "parallel": 1,
                "drafting": "auto",
                "offline": False,
                "version": "v0.2.26",
            }
            cfg = {
                "backend": "cuda",
                "model_name": "qwen3.8-flash-next-iq3_s",
                "exe": "strata",
            }
            args = ["--pack", "cache/packs/model"]
            extra = bridge.prepare_drafting(
                None, None, request, cfg, args, ["--spec", "6"], "qwen"
            )
            fetch.ensure_for.assert_called_once()
            self.assertEqual(drafting.choice_of.call_args.kwargs["engine"], "strata")
            self.assertEqual(
                fetch.ensure_for.call_args.kwargs["feed"],
                "https://github.com/Niko1221/Strata/releases/download/v0.2.26/strata-feed.json",
            )
            mtp.assert_not_called()
            self.assertNotIn("--mtp", args)
            self.assertEqual(extra, ["--spec", "6"])
            request["offline"] = True
            fetch.ensure_for.reset_mock()
            bridge.prepare_drafting(None, None, request, cfg, args, [], "qwen")
            fetch.ensure_for.assert_not_called()
            drafting.drafter_ready.return_value = False
            with self.assertRaisesRegex(RuntimeError, "offline"):
                bridge.prepare_drafting(None, None, request, cfg, args, [], "qwen")
            request["offline"] = False
            fetch.ensure_for.return_value = None
            with self.assertRaisesRegex(RuntimeError, "could not be downloaded"):
                bridge.prepare_drafting(None, None, request, cfg, args, [], "qwen")

    def test_metal_mtp_preparation_and_offline_reuse(self):
        setup = SimpleNamespace(
            fetch_mtp=Mock(return_value=True),
            refresh_draft_vocab=lambda runtime: (
                runtime / "draft_vocab.bin"
            ).write_bytes(b"vocab"),
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "mtp"

            def pack(_, tool, *args):
                self.assertEqual(tool, "tools/mtp_pack.py")
                Path(args[args.index("--out") + 1]).write_bytes(b"GGUF")

            with patch.object(bridge, "run_tool", side_effect=pack) as run:
                runtime = bridge.prepare_mtp(setup, root, cache, metal=True)
                run.assert_called_once()
                bridge.prepare_mtp(setup, root, cache, offline=True, metal=True)
                run.assert_called_once()
                setup.fetch_mtp.assert_called_once()
                self.assertEqual(runtime, cache / "rt")
                (cache / "mtp-q2_0.gguf").unlink()
                with self.assertRaisesRegex(RuntimeError, "offline"):
                    bridge.prepare_mtp(setup, root, cache, offline=True, metal=True)
                setup.fetch_mtp.return_value = False
                with self.assertRaisesRegex(RuntimeError, "could not be downloaded"):
                    bridge.prepare_mtp(setup, root, cache, metal=True)

    def test_vision(self):
        setup = SimpleNamespace(
            FAMILIES={},
            OWN_PATH_FAMILIES={"qwen36": {"arch": "qwen35moe"}},
        )
        wanted_calls = []
        choose_calls = []
        suffix = ".exe" if os.name == "nt" else ""

        class Reader:
            def __init__(self, mode, exe=None, cpu_exe=None, note=""):
                self.mode, self.exe, self.cpu_exe, self.note = mode, exe, cpu_exe, note

        def wanted(asked, vram_gb, make="", *, unified=False):
            wanted_calls.append((asked, vram_gb, make, unified))
            if asked in ("no", "none", "off"):
                return "none"
            if asked in ("gpu", "cpu"):
                return asked
            if unified:
                return "gpu"
            if make == "intel":
                return "cpu"
            return "cpu" if vram_gb and vram_gb < 23.5 else "gpu"

        def choose(folder, asked, *, windows, mac=False):
            choose_calls.append((Path(folder), asked, windows, mac))
            sfx = ".exe" if windows else ""
            have = {
                name: folder / (name + sfx)
                for name in ("strata-vision", "strata-vision-hip", "strata-vision-sycl")
                if (folder / (name + sfx)).is_file()
            }
            cpu = have.get("strata-vision")
            gpu = have.get("strata-vision-hip") or have.get("strata-vision-sycl")
            if mac:
                gpu = cpu
            if asked == "cpu":
                return (
                    Reader("cpu", cpu)
                    if cpu
                    else Reader(
                        "none", note="this engine has no picture reader: pictures off"
                    )
                )
            if gpu:
                return Reader("gpu", gpu, cpu)
            if cpu:
                return Reader(
                    "cpu",
                    cpu,
                    note="this engine has no GPU picture reader: pictures are read on the CPU",
                )
            return Reader(
                "none", note="this engine has no picture reader: pictures off"
            )

        def vision_section(reader, base):
            out = {**base, "exe": str(reader.exe), "gpu": reader.mode == "gpu"}
            if reader.mode == "gpu" and reader.cpu_exe:
                out["cpu_exe"] = str(reader.cpu_exe)
            else:
                out.pop("cpu_exe", None)
            return out

        vision_reader = SimpleNamespace(
            Reader=Reader, wanted=wanted, choose=choose, vision_section=vision_section
        )
        modules = {
            "strata_control": SimpleNamespace(vision_reader=vision_reader),
            "strata_control.vision_reader": vision_reader,
        }

        def prepare(
            backend, args, readers=("strata-vision",), vram=32, with_vision=True
        ):
            wanted_calls.clear()
            choose_calls.clear()
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                for name in readers:
                    (root / (name + suffix)).touch()
                paths = {"main": str(root / "model.gguf")}
                if with_vision:
                    paths["vision"] = str(root / "mmproj.gguf")
                request = {
                    "backend": backend,
                    "context": 8192,
                    "parallel": 1,
                    "paths": paths,
                    "selection": {
                        "family": "qwen36",
                        "model": "Q8_0",
                        "backends": [backend],
                    },
                    "output": str(root),
                    "cache": str(root / "cache"),
                    "mtp_cache": str(root / "mtp"),
                    "offline": False,
                    "executable": str(root / "strata"),
                    "name": "model",
                    "args": args,
                    "config": str(root / "config.json"),
                    "vram_gb": vram,
                    "gpu_make": "intel" if backend == "sycl" else "",
                }
                with patch.object(bridge, "run_tool"), patch.dict(sys.modules, modules):
                    bridge.prepare(setup, root, request)
                return root, json.loads(Path(request["config"]).read_text())

        both = ("strata-vision", "strata-vision-hip")
        root, config = prepare("rocm", [], both)
        self.assertEqual(wanted_calls, [("yes", 32, "", False)])
        self.assertEqual(choose_calls, [(root, "gpu", os.name == "nt", False)])
        self.assertEqual(
            config["vision"],
            {
                "mmproj": str(root / "mmproj.gguf"),
                "model": str(root / "model.gguf"),
                "exe": str(root / ("strata-vision-hip" + suffix)),
                "gpu": True,
                "cpu_exe": str(root / ("strata-vision" + suffix)),
            },
        )
        self.assertEqual(config["args"][-3:], ["--vision", "--vram-reserve-mib", "700"])

        root, config = prepare("rocm", [], both, vram=8)
        self.assertEqual(wanted_calls, [("yes", 8, "", False)])
        self.assertEqual(choose_calls, [(root, "cpu", os.name == "nt", False)])
        self.assertFalse(config["vision"]["gpu"])
        self.assertEqual(config["args"][-1], "--vision")
        self.assertNotIn("--vram-reserve-mib", config["args"])

        for args in (["--vision", "cpu"], ["--vision=cpu"]):
            _, config = prepare("rocm", args, both)
            self.assertEqual(wanted_calls[0][0], "cpu")
            self.assertFalse(config["vision"]["gpu"])
            self.assertEqual(config["user_args"], [])

        _, config = prepare("rocm", ["--vram-reserve-mib", "1024"], both)
        self.assertEqual(config["args"][-1], "--vision")
        self.assertEqual(config["user_args"], ["--vram-reserve-mib", "1024"])

        root, config = prepare("cuda", [])
        self.assertEqual(wanted_calls, [("yes", 32, "", False)])
        self.assertEqual(choose_calls, [])
        self.assertEqual(
            config["vision"],
            {
                "mmproj": str(root / "mmproj.gguf"),
                "model": str(root / "model.gguf"),
                "exe": str(root / ("strata-vision" + suffix)),
                "gpu": True,
            },
        )
        self.assertEqual(config["args"][-3:], ["--vision", "--vram-reserve-mib", "700"])

        _, config = prepare("cuda", [], vram=8)
        self.assertFalse(config["vision"]["gpu"])
        self.assertNotIn("--vram-reserve-mib", config["args"])

        with patch("builtins.print") as printed:
            _, config = prepare("cuda", [], ())
        self.assertNotIn("vision", config)
        self.assertNotIn("--vision", config["args"])
        self.assertIn("not found", printed.call_args.args[0])

        _, config = prepare("cuda", ["--vision", "gpu"], vram=8)
        self.assertTrue(config["vision"]["gpu"])

        _, config = prepare("sycl", [], ("strata-vision", "strata-vision-sycl"))
        self.assertEqual(wanted_calls[0][2], "intel")
        self.assertFalse(config["vision"]["gpu"])

        root, config = prepare("metal", [])
        self.assertTrue(wanted_calls[0][3])
        self.assertEqual(choose_calls, [(root, "gpu", os.name == "nt", True)])
        self.assertTrue(config["vision"]["gpu"])

        _, config = prepare("rocm", ["--vision", "off"], both)
        self.assertNotIn("vision", config)
        self.assertNotIn("--vision", config["args"])
        self.assertEqual(config["user_args"], [])

        with patch("builtins.print") as printed:
            _, config = prepare("rocm", [], ())
        self.assertNotIn("vision", config)
        self.assertIn("pictures off", printed.call_args.args[0])

        with self.assertRaisesRegex(ValueError, "--vision"):
            prepare("rocm", ["--vision", "bogus"], both)

        _, config = prepare("rocm", [], with_vision=False)
        self.assertEqual(wanted_calls, [])
        self.assertNotIn("vision", config)
        self.assertNotIn("--vision", config["args"])
        self.assertEqual(config["user_args"], [])

    def test_catalog(self):
        registry = json.loads(
            (ROOT / "src" / "cpp" / "resources" / "server_models.json").read_text()
        )
        models = [row for row in registry.values() if row.get("recipe") == "strata"]
        self.assertTrue(models)
        for row in models:
            self.assertEqual(
                "vision" in row.get("labels", []),
                "vision" in row.get("checkpoints", {}),
            )
            self.assertNotIn("NVFP4-QAD", str(row))
            sources = row.get("checkpoints", {"main": row.get("checkpoint")})
            revisions = row["strata"].get("revisions")
            if revisions is not None:
                self.assertEqual(set(sources), set(revisions))
            else:
                self.assertEqual(len(row["strata"]["revision"]), 40)

        self.assertEqual(
            registry["Qwen3.6-35B-A3B-Strata"]["checkpoints"]["vision"],
            "unsloth/Qwen3.6-35B-A3B-MTP-GGUF:mmproj-F16.gguf",
        )

        for quant, ple_quant in (
            ("UD-Q5_K_XL", "UD-Q5_K_XL"),
            ("UD-Q6_K_XL", "UD-Q6_K_XL"),
            ("UD-Q8_K_XL", "UD-Q6_K_XL"),
        ):
            with self.subTest(quant=quant):
                row = registry[f"Qwen4-35B-A3B-{quant}-Strata"]
                self.assertEqual(row["strata"]["model"], quant)
                self.assertEqual(row["strata"]["format"], "gguf")
                self.assertEqual(row["strata"]["backends"], ["cuda", "rocm", "sycl"])
                self.assertEqual(
                    row["checkpoints"]["main"],
                    f"unsloth/Qwen4-35B-A3B-GGUF:{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf",
                )
                self.assertEqual(
                    row["checkpoints"]["shard_2"],
                    f"unsloth/Qwen4-35B-A3B-GGUF:{ple_quant}/Qwen4-35B-A3B-{ple_quant}-00002-of-00002.gguf",
                )
                self.assertEqual(
                    row["strata"]["revisions"]["shard_2"],
                    "85a51187d937d87d799be9a10fa30732ee31432c",
                )
                self.assertIn("mtp", row["labels"])

        for quant in ("UD-IQ1_M", "UD-IQ1_S", "UD-IQ2_XS", "UD-IQ2_XXS"):
            with self.subTest(quant=quant):
                self.assertNotIn(f"Qwen4-35B-A3B-{quant}-Strata", registry)

        for quant in ("GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S"):
            with self.subTest(quant=quant):
                row = registry[f"Qwen4-35B-A3B-{quant}-Strata"]
                self.assertEqual(row["strata"]["model"], quant)
                self.assertEqual(row["strata"]["format"], "gguf")
                self.assertEqual(row["strata"]["backends"], ["cuda", "rocm"])
                self.assertIn("mtp", row["labels"])
                self.assertIn(
                    "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", row["checkpoints"]["shard_2"]
                )

        for quant, backends in bridge.QWEN4_EXTRA_GGUF_BACKENDS.items():
            with self.subTest(quant=quant):
                row = registry[f"Qwen4-35B-A3B-{quant}-Strata"]
                if quant in ("UD-Q5_K_M", "UD-Q5_K_S"):
                    ple_quant = "UD-Q5_K_XL"
                elif quant in ("UD-Q6_K", "Q8_0"):
                    ple_quant = "UD-Q6_K_XL"
                else:
                    ple_quant = "UD-Q4_K_XL"
                self.assertEqual(row["strata"]["model"], quant)
                self.assertEqual(row["strata"]["backends"], list(backends))
                self.assertTrue(row["suggested"])
                self.assertEqual(
                    row["checkpoints"]["main"],
                    f"unsloth/Qwen4-35B-A3B-GGUF:{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf",
                )
                self.assertEqual(
                    row["checkpoints"]["shard_2"],
                    f"unsloth/Qwen4-35B-A3B-GGUF:{ple_quant}/Qwen4-35B-A3B-{ple_quant}-00002-of-00002.gguf",
                )
                self.assertIn("mtp", row["labels"])

        qwen36 = [row for row in models if row["strata"]["family"] == "qwen36"]
        self.assertEqual(
            {row["strata"]["model"] for row in qwen36},
            {
                "Q8_0",
                "UD-IQ1_M",
                "UD-IQ2_M",
                "UD-IQ2_XXS",
                "UD-IQ3_S",
                "UD-IQ3_XXS",
                "UD-IQ4_NL",
                "UD-IQ4_XS",
                "UD-Q2_K_XL",
                "UD-Q3_K_M",
                "UD-Q3_K_XL",
                "UD-Q4_K_M",
                "UD-Q4_K_S",
                "UD-Q4_K_XL",
                "UD-Q5_K_M",
                "UD-Q5_K_S",
                "UD-Q5_K_XL",
                "UD-Q6_K",
                "UD-Q6_K_XL",
            },
        )
        ornith = [row for row in models if row["strata"]["family"] == "ornith"]
        self.assertEqual(
            {row["strata"]["model"] for row in ornith},
            {"Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"},
        )
        for row in qwen36 + ornith:
            family, quant = row["strata"]["family"], row["strata"]["model"]
            with self.subTest(family=family, quant=quant):
                prefix = (
                    "unsloth/Qwen3.6-35B-A3B-MTP-GGUF:Qwen3.6-35B-A3B"
                    if family == "qwen36"
                    else "ornith-ai/Ornith-1.5-35B-A3B-GGUF:Ornith-1.5-35B"
                )
                source = row.get("checkpoints", {}).get("main", row.get("checkpoint"))
                self.assertEqual(source, f"{prefix}-{quant}.gguf")
                self.assertEqual(row["strata"]["backends"], ["cuda", "rocm"])
                self.assertIn("mtp", row["labels"])
                self.assertTrue(row["suggested"])

        self.assertEqual(
            {
                row["strata"]["model"]
                for row in models
                if row["strata"]["family"] == "swift"
            },
            {"Q2_0", "IQ2_XS", "IQ3_XXS", "IQ3_S", "IQ3_S_G8"},
        )
        self.assertEqual(
            registry["Qwen3.8-Flash-Next-Gyro-L-Strata"]["strata"]["backends"],
            ["cuda", "rocm"],
        )
        self.assertTrue(registry["Qwen3.8-Flash-Next-Gyro-L-Strata"]["suggested"])
        for name in ("Swift-1.5-Q2_0-Strata", "Swift-1.5-IQ3_S_G8-Strata"):
            self.assertTrue(registry[name]["suggested"])
        self.assertNotIn(
            "UD-IQ1_S",
            {
                row["strata"]["model"]
                for row in models
                if row["strata"]["family"] == "unsloth"
            },
        )

        inkling_ggufs = [
            row
            for row in models
            if row["strata"]["family"] == "inkling"
            and row["strata"]["format"] == "gguf"
        ]
        self.assertEqual(len(inkling_ggufs), 11)
        for row in inkling_ggufs:
            if row["strata"]["model"] != "GSQ-RCO-IQ3_S":
                self.assertEqual(
                    row["checkpoints"]["main"],
                    f"unsloth/Inkling-2-Mini-GGUF:Inkling-2-Mini-{row['strata']['model']}.gguf",
                )
            self.assertIn("dflash2", row["checkpoints"])
            self.assertNotIn("dspark", row["checkpoints"])
            self.assertEqual(
                row["checkpoints"]["dflash2"],
                "incoai/Inkling-2-Mini-DFlash2:model.safetensors",
            )
        gsq = next(
            row for row in inkling_ggufs if row["strata"]["model"] == "GSQ-RCO-IQ3_S"
        )
        self.assertEqual(
            gsq["checkpoints"]["main"],
            "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF:Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
        )


if __name__ == "__main__":
    unittest.main()
