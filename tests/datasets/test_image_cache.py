"""验证缓存与原始图像加载的数值和时序一致性。"""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("datasets")
pytest.importorskip("av")

from lerobot.configs.default import DatasetConfig, ImageCacheConfig
from lerobot.datasets.factory import make_dataset, make_train_eval_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.transforms.image_resize import LetterboxImageTransform

pytestmark = pytest.mark.dataset


@pytest.fixture
def cache_config(tmp_path: Path, lerobot_dataset_factory: Callable[..., LeRobotDataset]) -> SimpleNamespace:
    """构造多回合数据，保留历史观测及跨边界动作窗口。"""
    cameras = {
        f"observation.images.{name}": {"shape": (36, 64, 3), "names": ["height", "width", "channels"]}
        for name in ("left", "right")
    }
    ds = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=3, total_frames=15, use_videos=False, camera_features=cameras
    )
    config = DatasetConfig(repo_id=ds.repo_id, root=str(ds.root), eval_split=0.3)
    config.image_cache = ImageCacheConfig(enable=True, root=str(tmp_path / "cache"), num_workers=2)
    policy = SimpleNamespace(
        resize_shape=(18, 32),
        resize_mode="letterbox",
        observation_delta_indices=[-1, 0],
        action_delta_indices=[0, 1],
        reward_delta_indices=None,
    )
    return SimpleNamespace(dataset=config, trainable_config=policy, rename_map={}, tolerance_s=1e-4)


def test_split_and_history(cache_config: SimpleNamespace) -> None:
    """验证划分后绝对索引、边界补帧和禁用缓存后的所有字段。"""
    cfg = cache_config
    cached = make_train_eval_datasets(cfg)
    assert cached[0].reader.image_cache is cached[1].reader.image_cache
    assert cached[0].reader.image_cache is not None
    cfg.dataset.image_cache.enable = False
    plain = make_train_eval_datasets(cfg)
    for ds, ref in zip(cached, plain, strict=True):
        assert ref.reader.image_cache is None
        indices = [len(ds) - 1, 0, 1, 0]
        for item, expected in zip(ds.__getitems__(indices), ref.__getitems__(indices), strict=True):
            assert item[ds.meta.image_keys[0]].shape == (2, 3, 18, 32)
            assert item.pop("task") == expected.pop("task")
            torch.testing.assert_close(item, expected, atol=0, rtol=0)
        ds.clear_image_transforms()
        ref.clear_image_transforms()
        for key in ds.meta.image_keys:
            assert torch.equal(ds[0][key], ref[0][key])


def test_image_cache_progress(
    cache_config: SimpleNamespace, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """双相机各写入 15 张图片，复用或关闭缓存时不再显示构建进度。"""
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    make_dataset(cache_config)
    output = capsys.readouterr().err
    assert "Building image cache" in output and "30/30" in output
    make_dataset(cache_config)
    cache_config.dataset.image_cache.enable = False
    make_dataset(cache_config)
    assert "Building image cache" not in capsys.readouterr().err


def test_cache_reuse_and_rebuild(cache_config: SimpleNamespace) -> None:
    """相同参数命中，尺寸或源文件变化失效，中断的临时文件不参与读取。"""
    cfg = cache_config
    cache = make_dataset(cfg).reader.image_cache
    stamp = cache.path.stat().st_mtime_ns
    assert make_dataset(cfg).reader.image_cache.path.stat().st_mtime_ns == stamp
    cache.path.write_bytes(b"truncated")
    partial = cache.path.with_suffix(".partial")
    partial.write_bytes(b"unfinished")
    assert make_dataset(cfg).reader.image_cache.path.stat().st_size > 100
    assert not partial.exists()
    next(Path(cfg.dataset.root).glob("data/*/*.parquet")).touch()
    changed = make_dataset(cfg).reader.image_cache
    assert changed.path != cache.path
    cfg.trainable_config.resize_shape = (20, 40)
    assert make_dataset(cfg).reader.image_cache.path != changed.path


def test_uncached_variants(cache_config: SimpleNamespace) -> None:
    """未启用等比缩放时保留原始读取方式。"""
    cache_config.trainable_config.resize_mode = "stretch"
    assert make_dataset(cache_config).reader.image_cache is None
    with pytest.raises(ValueError, match="num_workers"):
        ImageCacheConfig(num_workers=0)


def test_single_frame_and_augmentation(cache_config: SimpleNamespace) -> None:
    """单帧调用方修改图像时不污染缓存，加载阶段增强也应在命中后执行。"""
    cfg = cache_config
    cfg.trainable_config.observation_delta_indices = None
    ds = make_dataset(cfg)
    key = ds.meta.image_keys[0]
    original = ds[0][key]
    assert original.shape == (3, 18, 32)
    ds[0][key].fill_(5)
    assert torch.equal(ds[0][key], original)
    ds.image_transforms.augmentation = lambda image: image + 1
    assert torch.equal(ds[0][key], original + 1)


def test_cache_opt_in_and_disk_space(cache_config: SimpleNamespace, tmp_path: Path) -> None:
    """默认读取不依赖缓存目录，显式启用后才检查可用空间。"""
    root = tmp_path / "empty_disk"
    cache_config.dataset.image_cache = ImageCacheConfig(root=str(root))
    with patch("lerobot.datasets.image_cache.shutil.disk_usage", return_value=SimpleNamespace(free=0)):
        ds = make_dataset(cache_config)
        assert ds.reader.image_cache is None
        assert ds[0][ds.meta.image_keys[0]].shape == (2, 3, 18, 32)
        assert not root.exists()
        cache_config.dataset.image_cache.enable = True
        with pytest.raises(OSError, match="dataset.image_cache.enable=false"):
            make_dataset(cache_config)


def test_cache_hit_and_resize_fallback(cache_config: SimpleNamespace) -> None:
    """命中时直接读取缓存，运行时改变尺寸后必须从原图重新缩放。"""
    ds = make_dataset(cache_config)
    cache = ds.reader.image_cache
    key = ds.meta.image_keys[0]
    # 只在临时缓存写入可辨认的像素，避免原图解码结果相同掩盖缓存被绕过的问题。
    cache.open(write=True)[0].fill_(0.25)
    with patch("datasets.Image.decode_example", side_effect=AssertionError("缓存命中时重复解码")):
        images = ds[0][key]
        torch.testing.assert_close(images, torch.full_like(images, 0.25))

    # 首帧历史窗口由同一帧补齐，换回原始分辨率后与未缓存读取逐像素比较。
    ds.set_image_transforms(LetterboxImageTransform((36, 64)))
    cache_config.dataset.image_cache.enable = False
    cache_config.trainable_config.resize_shape = (36, 64)
    reference = make_dataset(cache_config)
    torch.testing.assert_close(ds[0][key], reference[0][key], atol=0, rtol=0)
