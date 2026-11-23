"""Prepare the fixed LLaVA/ViSpec benchmark suite beneath one repository root."""

import argparse
import ast
import fcntl
import hashlib
import importlib
import json
import os
import re
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

MODELS = {
    "base": ("llava-hf/llava-v1.6-vicuna-7b-hf", "llava-v1.6-vicuna-7b-hf"),
    "draft": (
        "JLKang/ViSpec-llava-v1.6-vicuna-7b-hf",
        "ViSpec-llava-v1.6-vicuna-7b-hf",
    ),
    # The released HiViS draft for the same target, used by experiment 12.
    "hivis_draft": (
        "Irisssme/HiViS-llava-v1.6-vicuna-7b-hf",
        "HiViS-llava-v1.6-vicuna-7b-hf",
    ),
}
# Revisions fixed in advance. Other LLaVA-suite models record the revision resolved on first
# preparation, as before.
MODEL_PINS = {"hivis_draft": "afe269b29b6276f6087d0189c9e0a2985f6d4aa2"}
QWEN_MODELS = {
    "base": ("Qwen/Qwen2.5-VL-3B-Instruct", "Qwen2.5-VL-3B-Instruct"),
    "draft": (
        "JLKang/ViSpec-Qwen2.5-VL-3B-Instruct",
        "ViSpec-Qwen2.5-VL-3B-Instruct",
    ),
}
QWEN7B_MODELS = {
    "base": (
        "Qwen/Qwen2.5-VL-7B-Instruct",
        "Qwen2.5-VL-7B-Instruct",
        "cc594898137f460bfe9f0759e9844b3ce807cfb5",
    ),
    "vispec_draft": (
        "JLKang/ViSpec-Qwen2.5-VL-7B-Instruct",
        "ViSpec-Qwen2.5-VL-7B-Instruct",
        "e06635b54327df78a5eb82361791f2ccec9f41ab",
    ),
    "hivis_draft": (
        "Irisssme/HiViS-Qwen2.5-VL-7B-Instruct",
        "HiViS-Qwen2.5-VL-7B-Instruct",
        "6dd8717d912a5626d6ad4e81b124c54bb8a08ef2",
    ),
}
REVERSE_DEFAULT_DIR = "/home/aeternum/Research/Comic/M3/reverse_plus"
BERT_REPO = "bert-base-uncased"
BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
BERT_FILES = [
    "config.json",
    "vocab.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
]
COCO_REPO = "yerevann/coco-karpathy"
COCO_FILE = "data/test-00000-of-00001.parquet"
SOURCES = {
    "textvqa_json": "https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json",
    "textvqa_images": "https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip",
    "gqa_images": "https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip",
    "gqa_questions": "https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip",
    "gqa_prompts": "https://drive.google.com/uc?id=1atZSBBrAX54yYpxtVVW33zFvcnaHeFPy",
    "textvqa_evaluator": "https://raw.githubusercontent.com/haotian-liu/LLaVA/main/llava/eval/m4c_evaluator.py",
}


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def configure(root):
    """Set cache paths before importing Hugging Face/datasets or gdown."""
    cache = root / ".cache"
    values = {
        "HF_HOME": cache / "huggingface",
        "HF_HUB_CACHE": cache / "huggingface/hub",
        "HUGGINGFACE_HUB_CACHE": cache / "huggingface/hub",
        "HF_DATASETS_CACHE": cache / "huggingface/datasets",
        "HF_ASSETS_CACHE": cache / "huggingface/assets",
        "HF_XET_CACHE": cache / "huggingface/xet",
        "XDG_CACHE_HOME": cache,
        "UV_CACHE_DIR": cache / "uv",
        "TMPDIR": cache / "tmp",
    }
    for key, path in values.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    return values


def validate_download(path, kind):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing/empty file: {path}")
    if kind == "zip":
        with ZipFile(path) as archive:
            if not archive.namelist():
                raise ValueError(f"Empty ZIP archive: {path}")
    elif kind == "json":
        json.loads(path.read_text())
    elif kind == "image":
        from PIL import Image

        with Image.open(path) as image:
            image.load()
    elif kind == "python":
        tree = ast.parse(path.read_text())
        if not any(
            isinstance(node, ast.ClassDef) and node.name == "EvalAIAnswerProcessor"
            for node in tree.body
        ):
            raise ValueError(f"Not a TextVQA answer processor: {path}")


def quarantine(path):
    if path.exists():
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        destination = path.with_name(path.name + ".invalid-" + stamp)
        path.replace(destination)
        print(f"Preserved invalid download: {destination}", flush=True)


def reuse(path, kind):
    if not path.exists():
        return False
    try:
        validate_download(path, kind)
    except (ValueError, BadZipFile, SyntaxError, UnicodeError):
        quarantine(path)
        return False
    print(f"Reusing {path}", flush=True)
    return True


def download_http(url, path, kind):
    """Resume .part files with Range/If-Range, restarting if the server ignores Range."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if reuse(path, kind):
        return
    partial = path.with_name(path.name + ".part")
    metadata_path = partial.with_name(partial.name + ".json")
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        previous = (
            json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        )
        if previous.get("url", url) != url:
            quarantine(partial)
            offset = 0
            previous = {}
        headers = {"User-Agent": "cv-systems-preparation/1"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
            validator = previous.get("etag") or previous.get("last_modified")
            if validator:
                headers["If-Range"] = validator
        print(f"Downloading {url} (resume offset {offset} bytes)", flush=True)
        try:
            with urlopen(Request(url, headers=headers), timeout=120) as response:
                append = response.status == 206 and offset > 0
                if response.status == 206:
                    content_range = response.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if not match or int(match[1]) != offset:
                        raise ValueError(f"Unexpected Content-Range: {content_range}")
                expected = response.headers.get("Content-Length")
                atomic_json(
                    metadata_path,
                    {
                        "url": url,
                        "etag": response.headers.get("ETag"),
                        "last_modified": response.headers.get("Last-Modified"),
                    },
                )
                received = 0
                next_progress = 256 * 1024 * 1024
                with partial.open("ab" if append else "wb") as stream:
                    while chunk := response.read(1024 * 1024):
                        stream.write(chunk)
                        received += len(chunk)
                        if received >= next_progress:
                            print(
                                f"  {path.name}: {(received + (offset if append else 0)) / 2**30:.2f} GiB",
                                flush=True,
                            )
                            next_progress += 256 * 1024 * 1024
                if expected is not None and received != int(expected):
                    raise OSError(f"Incomplete response: {received}/{expected} bytes")
            validate_download(partial, kind)
            partial.replace(path)
            metadata_path.unlink(missing_ok=True)
            return
        except HTTPError as error:
            if error.code == 416 and partial.exists():
                try:
                    validate_download(partial, kind)
                    partial.replace(path)
                    metadata_path.unlink(missing_ok=True)
                    return
                except (ValueError, BadZipFile, SyntaxError, UnicodeError):
                    quarantine(partial)
            if error.code not in (416, 429, 500, 502, 503, 504) or attempt == 2:
                raise
        except (
            URLError,
            OSError,
            ValueError,
            BadZipFile,
            SyntaxError,
            UnicodeError,
        ) as error:
            if isinstance(error, (ValueError, BadZipFile, SyntaxError, UnicodeError)):
                quarantine(partial)
            if attempt == 2:
                raise
            print(f"Retrying after {error}", flush=True)
        time.sleep(attempt + 1)
    raise RuntimeError(f"Download failed: {url}")


def download_prompts(path):
    if reuse(path, "zip"):
        return
    try:
        gdown = importlib.import_module("gdown")
    except ModuleNotFoundError:
        raise RuntimeError(
            "Missing gdown. Install requirements.txt into the project environment "
            "with uv pip install --python .venv/bin/python -r requirements.txt "
            "--extra-index-url https://download.pytorch.org/whl/cu128 "
            "--index-strategy unsafe-best-match on a compute node, then rerun preparation."
        ) from None
    # gdown's cookie file otherwise lives in the user's home directory.
    result = gdown.download(
        SOURCES["gqa_prompts"], str(path), resume=True, use_cookies=False
    )
    if not result:
        raise RuntimeError("GQA prompt download failed; rerun preparation to resume")
    validate_download(path, "zip")


def extract_member(archive_path, filename, destination):
    with ZipFile(archive_path) as archive:
        matches = [
            item for item in archive.infolist() if Path(item.filename).name == filename
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one {filename} in {archive_path}, found {len(matches)}"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".extract.part")
        with archive.open(matches[0]) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
        temporary.replace(destination)


def extract_images(archive_path, destination):
    """Flatten image entries into the exact directory expected by the evaluators."""
    destination.mkdir(parents=True, exist_ok=True)
    extracted = 0
    seen = set()
    try:
        with ZipFile(archive_path) as archive:
            for item in archive.infolist():
                name = Path(item.filename)
                if item.is_dir() or name.suffix.lower() not in {
                    ".jpg",
                    ".jpeg",
                    ".png",
                }:
                    continue
                if name.name in seen:
                    raise ValueError(
                        f"Duplicate image basename in archive: {name.name}"
                    )
                seen.add(name.name)
                target = destination / name.name
                if target.is_file() and target.stat().st_size == item.file_size:
                    continue
                temporary = target.with_name(target.name + ".extract.part")
                with archive.open(item) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output)
                temporary.replace(target)
                extracted += 1
                if extracted % 10000 == 0:
                    print(
                        f"Extracted {extracted} images into {destination}", flush=True
                    )
    except BadZipFile:
        quarantine(archive_path)
        raise
    if not seen:
        raise ValueError(f"No images in {archive_path}")
    print(
        f"Images ready: {destination} ({len(seen)} files; {extracted} extracted this run)",
        flush=True,
    )


def validate_benchmarks(root):
    bench = root / "bench_data"
    text = json.loads((bench / "textvqa/TextVQA_0.5.1_val.json").read_text())
    if (
        text.get("dataset_type"),
        text.get("dataset_name"),
        text.get("dataset_version"),
    ) != ("val", "textvqa", "0.5.1"):
        raise ValueError("Unexpected TextVQA split/version")
    rows = text["data"]
    if len(rows) < 100:
        raise ValueError("TextVQA needs at least 100 rows")
    for row in rows:
        image = bench / "textvqa/train_images" / (row["image_id"] + ".jpg")
        if not image.is_file() or len(row["answers"]) != 10:
            raise ValueError(
                f"Missing image or references for TextVQA {row['question_id']}"
            )
    labels = json.loads((bench / "gqa/testdev_balanced_questions.json").read_text())
    seen = set()
    with (bench / "gqa/llava_gqa_testdev_balanced.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            key = str(row["question_id"])
            image = bench / "gqa/images" / row["image"]
            if (
                not image.is_file()
                or key not in labels
                or not isinstance(labels[key].get("answer"), str)
                or key in seen
            ):
                raise ValueError(
                    f"Missing GQA image/answer or duplicate question: {key}"
                )
            seen.add(key)
    if len(seen) < 100:
        raise ValueError("GQA needs at least 100 rows")
    validate_download(root / "tools/downloaded/m4c_evaluator.py", "python")
    return {"textvqa_input_rows": len(rows), "gqa_input_rows": len(seen)}


def validate_model(path, require_processor=False):
    json.loads((path / "config.json").read_text())
    if require_processor:
        for filename in ("tokenizer_config.json", "preprocessor_config.json"):
            json.loads((path / filename).read_text())
        if not any(
            (path / name).is_file() and (path / name).stat().st_size > 0
            for name in ("tokenizer.model", "tokenizer.json")
        ):
            raise ValueError(f"Missing tokenizer vocabulary: {path}")
    indexes = list(path.glob("*.index.json"))
    weights = list(path.glob("*.safetensors")) + list(path.glob("pytorch_model*.bin"))
    if not weights:
        raise ValueError(f"Missing model weights: {path}")
    for index in indexes:
        data = json.loads(index.read_text())
        for filename in set(data.get("weight_map", {}).values()):
            if not (path / filename).is_file() or (path / filename).stat().st_size == 0:
                raise ValueError(f"Missing model shard: {path / filename}")
    if any(item.stat().st_size == 0 for item in weights):
        raise ValueError(f"Empty model weights: {path}")


def prepare_models(root, state):
    from huggingface_hub import HfApi, snapshot_download

    for key, (repo_id, directory) in MODELS.items():
        entry = state.setdefault("models", {}).setdefault(key, {"repo_id": repo_id})
        if "revision" not in entry:
            entry["revision"] = MODEL_PINS.get(key) or HfApi().model_info(repo_id).sha
        if key in MODEL_PINS and entry["revision"] != MODEL_PINS[key]:
            raise ValueError(f"{key} is pinned to {MODEL_PINS[key]}, manifest has {entry['revision']}")
            atomic_json(root / ".preparation/assets.json", state)
        path = root / "models" / directory
        snapshot_download(repo_id, revision=entry["revision"], local_dir=str(path))
        validate_model(path, require_processor=key == "base")
        entry["path"] = str(path.relative_to(root))
        atomic_json(root / ".preparation/assets.json", state)
        print(f"{key} model ready: {path} @ {entry['revision']}", flush=True)


def prepare_data(root):
    downloads = root / "downloads"
    bench = root / "bench_data"
    download_http(
        SOURCES["textvqa_json"], bench / "textvqa/TextVQA_0.5.1_val.json", "json"
    )
    for key, archive_name, image_dir in [
        ("textvqa_images", "textvqa-images.zip", bench / "textvqa/train_images"),
        ("gqa_images", "gqa-images.zip", bench / "gqa/images"),
    ]:
        archive = downloads / archive_name
        download_http(SOURCES[key], archive, "zip")
        extract_images(archive, image_dir)
    archive = downloads / "gqa-questions.zip"
    download_http(SOURCES["gqa_questions"], archive, "zip")
    extract_member(
        archive,
        "testdev_balanced_questions.json",
        bench / "gqa/testdev_balanced_questions.json",
    )
    prompts = downloads / "llava-eval.zip"
    download_prompts(prompts)
    extract_member(
        prompts,
        "llava_gqa_testdev_balanced.jsonl",
        bench / "gqa/llava_gqa_testdev_balanced.jsonl",
    )
    download_http(
        SOURCES["textvqa_evaluator"],
        root / "tools/downloaded/m4c_evaluator.py",
        "python",
    )
    return validate_benchmarks(root)


def prepare_textvqa(root):
    """Download the TextVQA subset inputs and scorer shared by both suites."""
    bench = root / "bench_data"
    download_http(
        SOURCES["textvqa_json"], bench / "textvqa/TextVQA_0.5.1_val.json", "json"
    )
    archive = root / "downloads/textvqa-images.zip"
    download_http(SOURCES["textvqa_images"], archive, "zip")
    extract_images(archive, bench / "textvqa/train_images")
    download_http(
        SOURCES["textvqa_evaluator"],
        root / "tools/downloaded/m4c_evaluator.py",
        "python",
    )


def validate_textvqa(root):
    bench = root / "bench_data/textvqa"
    text = json.loads((bench / "TextVQA_0.5.1_val.json").read_text())
    if (
        text.get("dataset_type"),
        text.get("dataset_name"),
        text.get("dataset_version"),
    ) != ("val", "textvqa", "0.5.1"):
        raise ValueError("Unexpected TextVQA split/version")
    rows = text["data"]
    if len(rows) < 100:
        raise ValueError("TextVQA needs at least 100 rows")
    for row in rows:
        if (
            not (bench / "train_images" / (row["image_id"] + ".jpg")).is_file()
            or len(row["answers"]) != 10
        ):
            raise ValueError(
                f"Missing image or references for TextVQA {row['question_id']}"
            )
    validate_download(root / "tools/downloaded/m4c_evaluator.py", "python")
    return len(rows)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def coco_subset_rows(root):
    sys.path.insert(0, str(root))
    from vispec.evaluation.benchmarks import coco_subset

    return coco_subset(root / "bench_data/coco/karpathy_test.parquet")


def prepare_coco(root, state):
    from huggingface_hub import HfApi, hf_hub_download

    entry = state.setdefault("coco", {"repo_id": COCO_REPO, "file": COCO_FILE})
    if "revision" not in entry:
        entry["revision"] = HfApi().dataset_info(COCO_REPO).sha
        atomic_json(root / ".preparation/assets_qwen.json", state)
    target = root / "bench_data/coco/karpathy_test.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    cached = hf_hub_download(
        COCO_REPO, COCO_FILE, repo_type="dataset", revision=entry["revision"]
    )
    recorded = entry.get("parquet_sha256")
    if not (target.is_file() and recorded and file_sha256(target) == recorded):
        temporary = target.with_name(target.name + ".part")
        shutil.copyfile(cached, temporary)
        temporary.replace(target)
    digest = file_sha256(target)
    if recorded and digest != recorded:
        raise ValueError(
            f"Karpathy parquet SHA-256 {digest} differs from recorded {recorded}"
        )
    entry["parquet_sha256"] = digest
    atomic_json(root / ".preparation/assets_qwen.json", state)
    for row in coco_subset_rows(root):
        download_http(row["url"], root / "bench_data/coco/val2014" / row["filename"], "image")
    return validate_coco(root, entry)


def validate_coco(root, entry):
    target = root / "bench_data/coco/karpathy_test.parquet"
    if not target.is_file():
        raise ValueError(f"Missing {target}")
    digest = file_sha256(target)
    if not entry.get("parquet_sha256"):
        raise ValueError("Manifest has no coco.parquet_sha256")
    if entry["parquet_sha256"] != digest:
        raise ValueError(
            f"Karpathy parquet SHA-256 {digest} differs from manifest "
            f"{entry['parquet_sha256']}"
        )
    rows = coco_subset_rows(root)
    for row in rows:
        validate_download(root / "bench_data/coco/val2014" / row["filename"], "image")
    return len(rows)


def prepare_qwen_models(root, state):
    from huggingface_hub import HfApi, snapshot_download

    for key, (repo_id, directory) in QWEN_MODELS.items():
        entry = state.setdefault("models", {}).setdefault(key, {"repo_id": repo_id})
        if "revision" not in entry:
            entry["revision"] = HfApi().model_info(repo_id).sha
            atomic_json(root / ".preparation/assets_qwen.json", state)
        path = root / "models" / directory
        snapshot_download(repo_id, revision=entry["revision"], local_dir=str(path))
        validate_model(path, require_processor=key == "base")
        entry["path"] = str(path.relative_to(root))
        atomic_json(root / ".preparation/assets_qwen.json", state)
        print(f"{key} model ready: {path} @ {entry['revision']}", flush=True)


def validate_qwen_models(root):
    for key, (_, directory) in QWEN_MODELS.items():
        validate_model(root / "models" / directory, require_processor=key == "base")


def run_qwen(root, check_only):
    state_path = root / ".preparation/assets_qwen.json"
    state = (
        json.loads(state_path.read_text())
        if state_path.exists()
        else {"schema_version": 1, "suite": "qwen", "sources": SOURCES}
    )
    if check_only:
        if not state_path.exists():
            raise ValueError(
                f"Missing manifest {state_path}; run bash prepare.sh --suite qwen first"
            )
        missing = [
            name
            for name, value in (
                ("ready", state.get("ready")),
                ("models.base.revision", state.get("models", {}).get("base", {}).get("revision")),
                ("models.draft.revision", state.get("models", {}).get("draft", {}).get("revision")),
                ("coco.revision", state.get("coco", {}).get("revision")),
                ("coco.parquet_sha256", state.get("coco", {}).get("parquet_sha256")),
            )
            if not value
        ]
        if missing:
            raise ValueError(
                f"Manifest {state_path} lacks: {', '.join(missing)}; rerun preparation"
            )
    state["ready"] = False
    if check_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    else:
        for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
            os.environ.pop(key, None)
        for module in ("huggingface_hub", "datasets"):
            try:
                importlib.import_module(module)
            except ModuleNotFoundError as error:
                raise RuntimeError(f"Missing preparation dependency {module}") from error
        atomic_json(state_path, state)
        prepare_textvqa(root)
        prepare_qwen_models(root, state)
        prepare_coco(root, state)
    validate_qwen_models(root)
    textvqa_rows = validate_textvqa(root)
    coco_entry = state.setdefault("coco", {"repo_id": COCO_REPO, "file": COCO_FILE})
    coco_images = validate_coco(root, coco_entry)
    state.update(
        ready=True,
        counts={"textvqa_input_rows": textvqa_rows, "coco_subset_images": coco_images},
        finished_utc=datetime.now(UTC).isoformat(),
        textvqa_evaluator_sha256=file_sha256(root / "tools/downloaded/m4c_evaluator.py"),
    )
    if not check_only:
        atomic_json(state_path, state)
    print("Qwen preparation complete. All assets are under:", root, flush=True)


def qwen7b_metadata(path):
    """Return {file name: (revision, etag)} from the Hub download records of a model folder."""
    records = {}
    for item in sorted((path / ".cache/huggingface/download").glob("*.metadata")):
        lines = item.read_text().splitlines()
        records[item.name[: -len(".metadata")]] = (
            lines[0].strip() if lines else "",
            lines[1].strip().strip('"') if len(lines) > 1 else "",
        )
    return records


def qwen7b_revision_matches(path, revision):
    records = qwen7b_metadata(path)
    return bool(records) and all(found == revision for found, _ in records.values())


def prepare_qwen7b_models(root, models):
    """Download only folders that are missing or not at the pinned revision; hash every weight file."""
    from huggingface_hub import snapshot_download

    for key, (repo_id, directory, revision) in QWEN7B_MODELS.items():
        path = root / "models" / directory
        present = False
        if path.is_dir():
            try:
                validate_model(path, require_processor=key == "base")
                present = qwen7b_revision_matches(path, revision)
            except (OSError, ValueError):
                present = False
        if present:
            print(f"{key} model present at {revision}: {path}", flush=True)
        else:
            print(f"Downloading {repo_id} @ {revision} into {path}", flush=True)
            snapshot_download(repo_id, revision=revision, local_dir=str(path))
        validate_model(path, require_processor=key == "base")
        if not qwen7b_revision_matches(path, revision):
            raise ValueError(f"{path} is not at the pinned revision {revision}")
        records = qwen7b_metadata(path)
        files = {}
        for weight in sorted(path.glob("*.safetensors")):
            digest = file_sha256(weight)
            etag = records.get(weight.name, ("", ""))[1]
            if digest != etag:
                raise ValueError(
                    f"SHA-256 of {weight} is {digest}; the Hub record says {etag or 'nothing'}"
                )
            files[weight.name] = {"bytes": weight.stat().st_size, "sha256": digest}
            print(f"  {key}: {weight.name} sha256 matches the Hub record", flush=True)
        models[key] = {
            "repo_id": repo_id,
            "revision": revision,
            "path": str(path.relative_to(root)),
            "files": files,
        }
        print(f"{key} model ready: {path} @ {revision}", flush=True)


def check_qwen7b_models(root, manifest, state_path):
    """Offline: folders validate, revisions equal the pins, weight sizes equal the manifest."""
    for key, (repo_id, directory, revision) in QWEN7B_MODELS.items():
        path = root / "models" / directory
        entry = manifest.get("models", {}).get(key, {})
        if entry.get("repo_id") != repo_id or entry.get("revision") != revision:
            raise ValueError(f"Manifest {state_path} has a different {key} repository or revision")
        validate_model(path, require_processor=key == "base")
        if not qwen7b_revision_matches(path, revision):
            raise ValueError(f"{path} is not at the pinned revision {revision}")
        recorded = entry.get("files") or {}
        found = {item.name: item for item in sorted(path.glob("*.safetensors"))}
        if set(recorded) != set(found) or not found:
            raise ValueError(
                f"Weight files in {path} differ from the manifest {state_path}: "
                f"{sorted(found)} against {sorted(recorded)}"
            )
        for name, item in found.items():
            if item.stat().st_size != recorded[name]["bytes"]:
                raise ValueError(
                    f"Size of {item} is {item.stat().st_size}, "
                    f"the manifest says {recorded[name]['bytes']}"
                )


def run_qwen7b(root, check_only):
    state_path = root / ".preparation/assets_qwen7b.json"
    data_path = root / ".preparation/assets_qwen.json"
    if not data_path.exists():
        raise ValueError(f"Missing manifest {data_path}; run bash prepare.sh --suite qwen first")
    data_state = json.loads(data_path.read_text())
    if not data_state.get("ready"):
        raise ValueError(f"Manifest {data_path} is not ready; run bash prepare.sh --suite qwen first")
    if check_only:
        if not state_path.exists():
            raise ValueError(
                f"Missing manifest {state_path}; run bash prepare.sh --suite qwen7b first"
            )
        manifest = json.loads(state_path.read_text())
        if not manifest.get("ready"):
            raise ValueError(f"Manifest {state_path} is not ready; rerun preparation")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        check_qwen7b_models(root, manifest, state_path)
    else:
        for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
            os.environ.pop(key, None)
        try:
            importlib.import_module("huggingface_hub")
        except ModuleNotFoundError as error:
            raise RuntimeError("Missing preparation dependency huggingface_hub") from error
        models = {}
        prepare_qwen7b_models(root, models)
        manifest = {"schema_version": 1, "suite": "qwen7b", "models": models}
    # The 7B runs reuse the 3B suite's TextVQA and COCO files; they are checked, never rewritten.
    textvqa_rows = validate_textvqa(root)
    coco_images = validate_coco(root, data_state.get("coco", {}))
    manifest.update(
        ready=True,
        data_manifest={
            "path": str(data_path.relative_to(root)),
            "finished_utc": data_state.get("finished_utc"),
        },
        finished_utc=datetime.now(UTC).isoformat(),
    )
    if not check_only:
        atomic_json(state_path, manifest)
    print(f"Data files ready: {textvqa_rows} TextVQA rows, {coco_images} COCO images", flush=True)
    print("Qwen 7B preparation complete. All assets are under:", root, flush=True)


def reverse_dir():
    return Path(os.environ.get("REVERSE_PLUS_DIR") or REVERSE_DEFAULT_DIR)


def validate_reverse(dataset):
    """Hash volume 1 pages against FREEZE_manifest.tsv. Opens dataset files read-only."""
    if not dataset.is_dir():
        raise ValueError(f"Re:Verse+ directory not found: {dataset}")
    freeze = json.loads((dataset / "FREEZE.json").read_text())
    expected = {}
    for line in (dataset / "FREEZE_manifest.tsv").read_text().splitlines():
        if line.strip():
            relative, digest = line.split("\t")
            expected[relative] = digest
    image_pattern = re.compile(r"volume_1/images/chapter_(\d+)/(\d+)\.jpg")
    text_pattern = re.compile(r"volume_1/text/chapter_(\d+)/(\d+)\.txt")
    pages = {"images": {}, "text": {}}
    hashed = 0
    for relative, digest in sorted(expected.items()):
        if relative.startswith("volume_1/images/"):
            kind, match = "images", image_pattern.fullmatch(relative)
        elif relative.startswith("volume_1/text/") and text_pattern.fullmatch(relative):
            kind, match = "text", text_pattern.fullmatch(relative)
        else:
            continue  # chapter_<n>.txt aggregates and non-page files are not used
        if match is None:
            raise ValueError(f"Unexpected volume 1 file in manifest: {relative}")
        path = dataset / relative
        if not path.is_file():
            raise ValueError(f"Missing Re:Verse+ file: {path}")
        if file_sha256(path) != digest:
            raise ValueError(f"SHA-256 mismatch against FREEZE_manifest.tsv: {relative}")
        pages[kind].setdefault(int(match[1]), set()).add(int(match[2]))
        hashed += 1
    if set(pages["images"]) != set(pages["text"]) or not pages["images"]:
        raise ValueError("Image and text chapters differ or are empty")
    chapters = {}
    for chapter in sorted(pages["images"]):
        images, texts = pages["images"][chapter], pages["text"][chapter]
        if images != texts or images != set(range(1, len(images) + 1)):
            raise ValueError(
                f"Chapter {chapter}: image/text pages differ or are not 1..N"
            )
        chapters[str(chapter)] = {"pages": len(images), "texts": len(texts)}
    # Every page file on disk must also be in the manifest (no unhashed extras).
    for kind, folder, suffix in (("images", "images", "jpg"), ("text", "text", "txt")):
        for chapter, numbers in pages[kind].items():
            on_disk = {
                int(item.stem)
                for item in (dataset / f"volume_1/{folder}/chapter_{chapter}").glob(
                    f"[0-9]*.{suffix}"
                )
            }
            if on_disk != numbers:
                raise ValueError(f"Chapter {chapter} {kind}: files on disk differ from manifest")
    return {
        "freeze_sha256": freeze["sha256"],
        "freeze_date": freeze["date"],
        "terms_sha256": file_sha256(dataset / "TERMS.txt"),
        "files_hashed": hashed,
        "chapters": chapters,
        "total_pages": sum(item["pages"] for item in chapters.values()),
    }


def link_reverse(root, dataset):
    """Create bench_data/reverse_plus only if absent or already the same target."""
    link = root / "bench_data/reverse_plus"
    target = dataset.resolve()
    if link.is_symlink() or link.exists():
        if not link.is_symlink() or link.resolve() != target:
            raise ValueError(f"{link} exists and does not point at {target}")
        return link
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
    return link


def validate_bert(root):
    path = root / "models/bert-base-uncased"
    validate_model(path)
    for name in ("vocab.txt", "tokenizer_config.json"):
        if not (path / name).is_file() or (path / name).stat().st_size == 0:
            raise ValueError(f"Missing {path / name}")


def run_reverse(root, check_only):
    state_path = root / ".preparation/assets_reverse.json"
    dataset = reverse_dir()
    if state_path.resolve().is_relative_to(dataset.resolve()) or root.resolve().is_relative_to(dataset.resolve()):
        raise ValueError("Refusing to write inside the read-only dataset directory")
    state = (
        json.loads(state_path.read_text())
        if state_path.exists()
        else {"schema_version": 1, "suite": "reverse"}
    )
    if check_only:
        if not state_path.exists():
            raise ValueError(
                f"Missing manifest {state_path}; run bash prepare.sh --suite reverse first"
            )
        missing = [
            name
            for name, value in (
                ("ready", state.get("ready")),
                ("freeze_sha256", state.get("freeze_sha256")),
                ("terms_sha256", state.get("terms_sha256")),
                ("bert.revision", state.get("bert", {}).get("revision")),
                ("chapters", state.get("chapters")),
            )
            if not value
        ]
        if missing:
            raise ValueError(
                f"Manifest {state_path} lacks: {', '.join(missing)}; rerun preparation"
            )
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    state["ready"] = False
    facts = validate_reverse(dataset)
    if check_only:
        for key in ("freeze_sha256", "freeze_date", "terms_sha256", "chapters"):
            if state[key] != facts[key]:
                raise ValueError(f"Dataset {key} differs from manifest {state_path}")
        link = root / "bench_data/reverse_plus"
        if not link.is_symlink() or link.resolve() != dataset.resolve():
            raise ValueError(f"{link} is missing or does not point at {dataset}")
        if state["bert"]["revision"] != BERT_REVISION:
            raise ValueError("Manifest BERT revision differs from the pinned revision")
    else:
        for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
            os.environ.pop(key, None)
        from huggingface_hub import snapshot_download

        link_reverse(root, dataset)
        path = root / "models/bert-base-uncased"
        snapshot_download(
            BERT_REPO, revision=BERT_REVISION, local_dir=str(path), allow_patterns=BERT_FILES
        )
        print(f"BERT ready: {path} @ {BERT_REVISION}", flush=True)
    validate_bert(root)
    state.update(
        facts,
        dataset_dir=str(dataset),
        bert={
            "repo_id": BERT_REPO,
            "revision": BERT_REVISION,
            "path": "models/bert-base-uncased",
            "weights_sha256": file_sha256(root / "models/bert-base-uncased/model.safetensors"),
        },
        ready=True,
        finished_utc=datetime.now(UTC).isoformat(),
    )
    if not check_only:
        atomic_json(state_path, state)
    print(
        f"Re:Verse+ volume 1: {len(facts['chapters'])} chapters, "
        f"{facts['total_pages']} pages, {facts['files_hashed']} files verified",
        flush=True,
    )
    print("Reverse preparation complete. Assets:", root, flush=True)


def cache_mmvet(check_only=False):
    from datasets import DownloadConfig, load_dataset

    # Default revision matches the unchanged evaluator's Hub ID and offline cache lookup.
    data = load_dataset(
        "whyu/mm-vet",
        split="test",
        download_config=DownloadConfig(local_files_only=check_only),
    )
    if len(data) == 0 or not {"id", "question", "image"}.issubset(data.column_names):
        raise ValueError("Unexpected MM-Vet schema or empty split")
    return {"test_rows": len(data), "fingerprint": data._fingerprint}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate existing assets without downloads or installations",
    )
    parser.add_argument("--suite", choices=("llava", "qwen", "qwen7b", "reverse"), default="llava")
    args = parser.parse_args()
    root = args.repo_dir.resolve()
    configure(root)
    state_path = root / ".preparation/assets.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    # Check-only runs take a shared lock, so runners that start together (for example two
    # jobs on NFS) can validate at the same time; full preparation keeps the exclusive lock.
    # "a+" opens the file for reading and writing without truncating it: NFS emulates
    # flock with POSIX locks, and a shared lock there needs a readable descriptor.
    with (root / ".preparation/prepare.lock").open("a+") as lock:
        try:
            fcntl.flock(
                lock,
                (fcntl.LOCK_SH if args.check_only else fcntl.LOCK_EX) | fcntl.LOCK_NB,
            )
        except BlockingIOError as error:
            raise RuntimeError(
                "Another preparation process is using this repository"
            ) from error
        if args.suite == "qwen":
            run_qwen(root, args.check_only)
            return
        if args.suite == "qwen7b":
            run_qwen7b(root, args.check_only)
            return
        if args.suite == "reverse":
            run_reverse(root, args.check_only)
            return
        state = (
            json.loads(state_path.read_text())
            if state_path.exists()
            else {"schema_version": 1, "sources": SOURCES}
        )
        state["ready"] = False
        if args.check_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["HF_DATASETS_OFFLINE"] = "1"
            for key, (_, directory) in MODELS.items():
                validate_model(
                    root / "models" / directory, require_processor=key == "base"
                )
            counts = validate_benchmarks(root)
        else:
            for key in (
                "HF_HUB_OFFLINE",
                "HF_DATASETS_OFFLINE",
                "TRANSFORMERS_OFFLINE",
            ):
                os.environ.pop(key, None)
            for module in ("huggingface_hub", "datasets", "gdown"):
                try:
                    importlib.import_module(module)
                except ModuleNotFoundError as error:
                    raise RuntimeError(
                        f"Missing preparation dependency {module}. Install requirements.txt "
                        "with uv pip install --python .venv/bin/python -r requirements.txt "
                        "--extra-index-url https://download.pytorch.org/whl/cu128 "
                        "--index-strategy unsafe-best-match on a compute node before preparation"
                    ) from error
            atomic_json(state_path, state)
            counts = prepare_data(root)
            prepare_models(root, state)
        mmvet = cache_mmvet(check_only=args.check_only)
        state.update(
            ready=True,
            counts=counts,
            mmvet=mmvet,
            finished_utc=datetime.now(UTC).isoformat(),
        )
        scorer = root / "tools/downloaded/m4c_evaluator.py"
        state["textvqa_evaluator_sha256"] = hashlib.sha256(
            scorer.read_bytes()
        ).hexdigest()
        if not args.check_only:
            atomic_json(state_path, state)
        print("Preparation complete. All assets are under:", root, flush=True)
        print("Next: bash experiment/00_baseline_original/run.sh", flush=True)
        print("Then: bash experiment/01_baseline_draft/run.sh", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"Preparation failed: {error}\nRerun bash prepare.sh to resume. See the preparation log for details.",
            file=sys.stderr,
        )
        raise
