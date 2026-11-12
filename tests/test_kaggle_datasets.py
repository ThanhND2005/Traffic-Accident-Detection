import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.kaggle_datasets import (prepare_accident_video, prepare_vehicle_yolo,
                                     prepare_incident_yolo, restore_config, unique_file,
                                     _read_incident_frame)
from src.training.data import read_manifest, VideoDataset
from src.training.yolo_data import audit_yolo_dataset


def make_video(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (32, 32))
    assert writer.isOpened()
    for i in range(60):
        writer.write(np.full((32, 32, 3), i * 3, dtype=np.uint8))
    writer.release()


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / 'input'
    accident = root / 'datasets/picekl/accident'
    normal = root / 'motorcycle-accident-video-dataset'
    rows = []
    for i in range(10):
        path = f'real_videos/source{i}_00.mp4'
        make_video(accident / path)
        rows.append(dict(path=path, accident_time=3.5, split_in_distribution='test' if i >= 8 else 'train',
                         x1=.1, y1=.2, x2=.6, y2=.7))
    # Conflicting original source must never be silently moved into training.
    make_video(accident / 'real_videos/source9_01.mp4')
    rows.append({**rows[-1], 'path': 'real_videos/source9_01.mp4', 'split_in_distribution': 'train'})
    pd.DataFrame(rows).to_csv(accident / 'metadata-real.csv', index=False)
    normals = []
    for i in range(12):
        name = f'driving_{i:03}.mp4'
        make_video(normal / 'train/train' / name)
        normals.append(dict(filename=name, case='driving', duration=6))
    # Accident rows lacking timestamps must not become negative examples.
    normals.append(dict(filename='accident_000.mp4', case='accident', duration=6))
    pd.DataFrame(normals).to_csv(normal / 'train.csv', index=False)
    return root


def test_video_adapter_point_labels_splits_and_repeatability(inputs, tmp_path):
    manifest, events = prepare_accident_video(tmp_path / 'prepared', input_root=inputs)
    before = manifest.read_bytes()
    rows = read_manifest(manifest)
    VideoDataset(rows)
    assert rows.groupby('split').label.nunique().eq(2).all()
    assert rows.groupby('source_id').split.nunique().eq(1).all()
    assert not rows.source_id.str.contains('source9').any()
    assert (rows[rows.label == 1].event_end_sec - rows[rows.label == 1].event_start_sec).round(5).eq(.1).all()
    items = json.loads(events.read_text())
    calibration_sources = set(rows[rows.split == 'calibration'].source_id)
    assert {i['source_id'] for i in items if i['split'] == 'val'} == calibration_sources
    assert not calibration_sources & set(rows[rows.split == 'val'].source_id)
    assert not rows.video_path.str.contains('accident_000').any()
    prepare_accident_video(tmp_path / 'prepared', input_root=inputs)
    assert manifest.read_bytes() == before


def test_video_adapter_with_highway_traffic_dataset(inputs, tmp_path):
    # Remove motorcycle normal dataset and replace with highway traffic dataset
    root = inputs
    import shutil
    shutil.rmtree(root / 'motorcycle-accident-video-dataset')
    highway_dir = root / 'highway-traffic-videos-dataset'
    (highway_dir / 'video').mkdir(parents=True, exist_ok=True)
    (highway_dir / 'README_TRAFFICDB').write_text('UCSD highway traffic dataset')
    for i in range(15):
        make_video(highway_dir / f'video/cctv_clip_{i:03d}.avi')
    manifest, events = prepare_accident_video(tmp_path / 'prepared_highway', input_root=root)
    rows = read_manifest(manifest)
    VideoDataset(rows)
    assert rows.groupby('split').label.nunique().eq(2).all()
    assert rows.groupby('source_id').split.nunique().eq(1).all()
    assert rows[rows.label == 0].source_id.str.startswith('highway/').all()
    report = json.loads((tmp_path / 'prepared_highway/dataset_report.json').read_text())
    assert report['normal_dataset_type'] == 'highway'
    assert any('Stationary CCTV' in w for w in report['warnings'])



def test_invalid_timestamp_stops_import(inputs, tmp_path):
    p = unique_file('metadata-real.csv', inputs)
    frame = pd.read_csv(p)
    frame.loc[0, 'accident_time'] = 100
    frame.to_csv(p, index=False)
    with pytest.raises(ValueError, match='Invalid accident_time'):
        prepare_accident_video(tmp_path / 'bad', input_root=inputs)


def test_incident_adapter_holds_calibration_out(inputs, tmp_path):
    output = tmp_path / 'incident'
    data = prepare_incident_yolo(output, input_root=inputs)
    groups = pd.read_csv(output / 'groups.csv')
    manifest, _ = prepare_accident_video(tmp_path / 'video', input_root=inputs)
    rows = read_manifest(manifest)
    assert not set(groups.source_id) & set(rows[rows.split == 'calibration'].source_id)
    label = next((output / 'labels').rglob('*.txt')).read_text().split()
    assert list(map(float, label)) == pytest.approx([0, .35, .45, .5, .5])
    assert yaml.safe_load(data.read_text())['names'] == ['collision']


def test_incident_timestamp_at_video_end_uses_last_frame(tmp_path):
    video = tmp_path / 'end.mp4'
    make_video(video)
    frame, info = _read_incident_frame(video, 6.0)
    assert info['end_timestamp_adjusted']
    assert info['frame_index'] == 59
    assert frame.mean() == pytest.approx(177, abs=6)
    with pytest.raises(ValueError, match='Invalid accident_time'):
        _read_incident_frame(video, 6.1)


def test_incident_seek_failure_decodes_sequentially(tmp_path, monkeypatch):
    video = tmp_path / 'seek.mp4'
    make_video(video)
    original = cv2.VideoCapture
    captures = []

    class BrokenSeek:
        def __init__(self, path):
            self.cap = original(path)
            self.failed_seek = False
            self.released = False
            captures.append(self)

        def __getattr__(self, name):
            return getattr(self.cap, name)

        def set(self, prop, value):
            self.failed_seek = True
            return True

        def read(self):
            return (False, None) if self.failed_seek else self.cap.read()

        def release(self):
            self.released = True
            self.cap.release()

    monkeypatch.setattr(cv2, 'VideoCapture', BrokenSeek)
    frame, info = _read_incident_frame(video, 3.5)
    assert info['method'] == 'sequential'
    assert info['frame_index'] == 35
    assert frame.mean() == pytest.approx(105, abs=6)
    assert len(captures) == 2 and all(c.released for c in captures)


def test_incident_skip_is_reported_and_removes_previous_sample(inputs, tmp_path):
    output = tmp_path / 'incident'
    prepare_incident_yolo(output, input_root=inputs)
    groups = pd.read_csv(output / 'groups.csv')
    sample = groups[groups.split == 'train'].iloc[0]
    stem = Path(sample.image_path).stem
    video = unique_file(stem + '.mp4', inputs)
    video.write_bytes(b'broken video')
    with pytest.raises(ValueError, match='Cannot decode incident frame'):
        prepare_incident_yolo(output, input_root=inputs)
    prepare_incident_yolo(output, input_root=inputs, skip_unreadable=True)
    report = json.loads((output / 'dataset_report.json').read_text())
    assert len(report['skipped_unreadable']) == 1
    assert report['skipped_unreadable'][0]['path'] == f'real_videos/{stem}.mp4'
    assert not (output / sample.image_path).exists()
    assert not (output / 'labels/train' / (stem + '.txt')).exists()
    assert len(pd.read_csv(output / 'groups.csv')) == len(groups) - 1


def test_vehicle_adapter_preserves_ids_and_excludes_duplicate_validation_images(tmp_path):
    source = tmp_path / 'raw'
    source.mkdir()
    (source / 'classes.txt').write_text('car\nthreewheel\nbus\ntruck\nmotorbike\nvan\n')
    for n, split in enumerate(['train', 'valid']):
        (source / split / 'images').mkdir(parents=True)
        (source / split / 'labels').mkdir()
        cv2.imwrite(str(source / split / 'images/a.jpg'), np.full((32, 32, 3), n * 100, np.uint8))
        (source / split / 'labels/a.txt').write_text(''.join(f'{i} .5 .5 .2 .2\n' for i in range(6)))
    cv2.imwrite(str(source / 'valid/images/b.jpg'), np.full((32, 32, 3), 180, np.uint8))
    (source / 'valid/labels/b.txt').write_text(''.join(f'{i} .5 .5 .2 .2\n' for i in range(6)))
    output = tmp_path / 'prepared'
    data = prepare_vehicle_yolo(output, dataset_root=source)
    _, report = audit_yolo_dataset(data, tmp_path / 'normalized.yaml', output / 'groups.csv', output)
    assert report['names'][4] == 'motorbike'
    assert 'test' not in report['images']
    (source / 'valid/images/a.jpg').write_bytes((source / 'train/images/a.jpg').read_bytes())
    # Windows may have copied instead of symlinked during the first preparation.
    prepared_duplicate = output / 'images/val/a.jpg'
    if not prepared_duplicate.is_symlink():
        prepared_duplicate.write_bytes((source / 'valid/images/a.jpg').read_bytes())
    data = prepare_vehicle_yolo(output, dataset_root=source)
    _, report = audit_yolo_dataset(data, tmp_path / 'deduplicated.yaml', data.parent / 'groups.csv', data.parent)
    adapter_report = json.loads((output / 'dataset_report.json').read_text())
    assert adapter_report['excluded_validation_duplicates'] == ['valid/images/a.jpg']
    assert report['images'] == {'train': 1, 'val': 1}
    assert not (output / 'images/val/a.jpg').exists()
    assert not (output / 'labels/val/a.txt').exists()
    assert (source / 'valid/images/a.jpg').exists()


def test_restore_config_selects_duplicate_checkpoints_deterministically(tmp_path):
    source = tmp_path / 'config.yaml'
    source.write_text(yaml.safe_dump(dict(detector={'weights': 'yolo11s.pt'}, tracker={}, classifiers={
        'visual_x3d': {'enabled': True, 'weights': '/old/outputs/x3d_kaggle_v1/best.pt'}})))
    with pytest.raises(ValueError, match='candidates'):
        restore_config(source, tmp_path / 'result.yaml', tmp_path, tmp_path / 'input')
    for run in ['run2', 'run1']:
        p = tmp_path / 'input' / run / 'x3d_kaggle_v1/best.pt'
        p.parent.mkdir(parents=True)
        p.write_bytes(b'checkpoint')
    restored = restore_config(source, tmp_path / 'result.yaml', tmp_path, tmp_path / 'input')
    cfg = yaml.safe_load(restored.read_text())
    assert Path(cfg['classifiers']['visual_x3d']['weights']) == tmp_path / 'input/run1/x3d_kaggle_v1/best.pt'
    restored = restore_config(source, tmp_path / 'result.yaml', tmp_path, tmp_path / 'input/run1')
    cfg = yaml.safe_load(restored.read_text())
    assert Path(cfg['classifiers']['visual_x3d']['weights']).as_posix().endswith('run1/x3d_kaggle_v1/best.pt')
