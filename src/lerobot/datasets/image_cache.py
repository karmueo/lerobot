"""本地 Parquet RGB 帧的确定性缩放缓存。"""

import hashlib
import json
import logging
import math
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import datasets
import torch
from filelock import FileLock
from tqdm import tqdm

from lerobot.configs.default import ImageCacheConfig
from lerobot.transforms.image_resize import letterbox_image
from lerobot.utils.utils import inside_slurm

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImageCache:
    """只传递文件描述信息，加载进程各自映射同一份只读数据。"""

    path: Path
    keys: tuple[str, ...]
    size: tuple[int, int]
    frames: int

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.frames, len(self.keys), 3, *self.size)

    def open(self, *, write: bool = False) -> torch.Tensor:
        """写入时共享临时文件，读取时采用私有映射以保护磁盘内容。"""
        return torch.from_file(
            str(self.path), shared=write, size=math.prod(self.shape), dtype=torch.float32
        ).view(self.shape)


def _populate(cache: ImageCache, source: datasets.Dataset, workers: int) -> None:
    """小批量复用原始 HF 解码逻辑，避免同时展开整个训练批次的高清图像。"""
    target = cache.open(write=True)
    indices = source.select_columns("index").with_format(None)[:]["index"]
    if sorted(indices) != list(range(cache.frames)):
        raise ValueError("Image cache requires unique contiguous global frame indices")
    # 每个线程处理互不重叠的行区间，避免在已初始化 CUDA 后派生子进程。
    workers = min(workers, cache.frames)

    progress_lock = threading.Lock()

    def fill(worker: int) -> None:
        start = worker * cache.frames // workers
        stop = (worker + 1) * cache.frames // workers
        for camera, key in enumerate(cache.keys):
            column = source.select_columns(key)
            for offset in range(start, stop, 4):
                batch = column[offset : min(offset + 4, stop)][key]
                for row, image in enumerate(batch, offset):
                    if image.shape[0] != 3:
                        raise ValueError(f"Expected RGB image for {key}, got {image.shape}")
                    target[indices[row], camera].copy_(letterbox_image(image, cache.size))
                # 多个线程共用一个计数器，每批写完后再累计实际图片数。
                with progress_lock:
                    progress.update(len(batch))

    # 只有持有文件锁且未命中缓存的进程会进入这里。
    with (
        tqdm(
            total=cache.frames * len(cache.keys),
            desc="Building image cache",
            unit="img",
            disable=inside_slurm(),
        ) as progress,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        list(pool.map(fill, range(workers)))


def prepare_image_cache(
    config: ImageCacheConfig,
    root: Path,
    source: datasets.Dataset,
    keys: tuple[str, ...],
    size: tuple[int, int],
) -> ImageCache:
    """按数据源和缩放参数复用缓存，只有完整写入后才向其他进程发布。"""
    # 缩放算法或数据布局发生变化时递增版本。
    files = []
    for path in sorted((root / "data").glob("*/*.parquet")):
        stat = path.stat()
        files.append((str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns))
    identity = ("letterbox-f32-v1", str(root.resolve()), files, keys, size, len(source))
    digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    directory = Path(config.root).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{digest}.bin"
    cache = ImageCache(path, keys, size, len(source))
    required = math.prod(cache.shape) * 4
    with FileLock(str(path) + ".lock"):
        if path.exists() and path.stat().st_size == required:
            logger.info("Image cache hit: %s", path)
            return cache
        pending = path.with_suffix(".partial")
        # 清理上次意外退出的未发布文件，禁止将仅分配了空间的文件当作命中。
        pending.unlink(missing_ok=True)
        if shutil.disk_usage(directory).free < required:
            raise OSError(
                f"Image cache needs {required} free bytes in {directory}. Set dataset.image_cache.enable=false to disable."
            )
        logger.info(
            "Building image cache: %s, %s frames, %s, %.2f GiB", path, len(source), size, required / 2**30
        )
        try:
            with pending.open("xb") as stream:
                if hasattr(os, "posix_fallocate"):
                    os.posix_fallocate(stream.fileno(), 0, required)
                else:
                    stream.truncate(required)
            _populate(ImageCache(pending, keys, size, len(source)), source, config.num_workers)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
        logger.info("Image cache ready: %s", path)
    return cache
