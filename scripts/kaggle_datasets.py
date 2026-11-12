"""Adapters for inspected public Kaggle datasets. Never write into mounted input."""
from pathlib import Path
import hashlib
import json
import re
import shutil

import cv2
import numpy as np
import pandas as pd
import yaml

DATASETS = {
    'accident': 'picekl/accident',
    'normal': 'aryashah2k/highway-traffic-videos-dataset',
    'vehicles': 'nadinpethiyagoda/vehicle-dataset-for-yolo',
}


def unique_file(pattern, root='/kaggle/input'):
    paths = sorted(Path(root).rglob(pattern))
    if len(paths) != 1:
        raise ValueError(f'Expected one {pattern} under {root}; found {paths}. Set the path explicitly.')
    return paths[0]


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    try:
        fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not np.isfinite([fps, frames]).all() or fps <= 0 or frames < 1:
            raise ValueError(f'Cannot decode video: {path}')
        return frames / fps, fps
    finally:
        cap.release()


def partition_sources(sources, names, fractions, seed=42):
    """Deterministic disjoint partitions, at least one group per partition."""
    sources = sorted(set(sources))
    if len(sources) < len(names):
        raise ValueError('Too few independent sources to create all partitions')
    rng = np.random.default_rng(seed)
    rng.shuffle(sources)
    counts = [max(1, int(len(sources) * f)) for f in fractions[:-1]]
    counts.append(len(sources) - sum(counts))
    if counts[-1] < 1:
        raise ValueError('Too few sources for requested split fractions')
    mapping, start = {}, 0
    for name, count in zip(names, counts):
        mapping.update({s: name for s in sources[start:start + count]})
        start += count
    return mapping


def prepare_accident_video(output, accident_root=None, normal_root=None,
                           input_root='/kaggle/input', seed=42):
    """ACCIDENT point labels + reviewed-by-publisher driving labels; no invented event end.

    A one-frame interval encodes a point annotation for the existing runtime schema.
    It is NOT an annotation of incident duration. Original test is never used for fitting.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    meta = (Path(accident_root) / 'metadata-real.csv' if accident_root else
            unique_file('metadata-real.csv', input_root))
    accident_root = meta.parent
    normal_type = 'highway'
    if normal_root is None:
        highway_markers = list(Path(input_root).rglob('README_TRAFFICDB')) + list(Path(input_root).rglob('ImageMaster*'))
        if highway_markers:
            normal_root = highway_markers[0].parent
            normal_type = 'highway'
        else:
            highway_dirs = [p for p in Path(input_root).glob('*highway*') if p.is_dir()]
            if not highway_dirs and Path(input_root).is_dir():
                highway_dirs = [p for p in Path(input_root).rglob('*highway*') if p.is_dir()]
            if highway_dirs:
                normal_root = highway_dirs[0]
                normal_type = 'highway'
            else:
                avi_files = [p for p in Path(input_root).rglob('*.avi') if 'accident' not in str(p).lower()]
                if avi_files:
                    parent = avi_files[0].parent
                    normal_root = parent.parent if parent.name.lower() in ('video', 'videos') else parent
                    normal_type = 'highway'
                else:
                    candidates = []
                    for p in Path(input_root).rglob('train.csv'):
                        try:
                            header = pd.read_csv(p, nrows=0)
                            if {'filename', 'case', 'duration'} <= set(header):
                                candidates.append(p)
                        except Exception:
                            pass
                    if len(candidates) == 1:
                        normal_root = candidates[0].parent
                        normal_type = 'mexwell'
                    else:
                        raise ValueError(f'Add Input {DATASETS["normal"]} (or set normal_root). Candidates: {candidates}')
    else:
        normal_root = Path(normal_root)
        if (normal_root / 'train.csv').is_file():
            normal_type = 'mexwell'
        else:
            normal_type = 'highway'
    table = pd.read_csv(meta)
    required = {'path', 'accident_time', 'split_in_distribution'}
    if not required <= set(table):
        raise ValueError(f'ACCIDENT metadata schema changed: expected {required}')
    if table.path.duplicated().any() or not set(table.split_in_distribution) <= {'train', 'test'}:
        raise ValueError('Unexpected duplicate paths/official split values; review dataset version')
    table['source'] = table.path.map(lambda p: 'accident/' + re.sub(r'_\d+$', '', Path(p).stem))
    conflicts = table.groupby('source').split_in_distribution.nunique()
    excluded = sorted(conflicts[conflicts > 1].index)
    # Preserve official memberships; exclude conflicting groups instead of moving test into train.
    table = table[~table.source.isin(excluded)].copy()
    pool = table.loc[table.split_in_distribution == 'train', 'source']
    mapping = partition_sources(pool, ['train', 'val', 'calibration'], [.7, .15, .15], seed)
    rows, events = [], []
    for r in table.itertuples():
        video = (accident_root / r.path).resolve()
        if not video.is_relative_to(accident_root.resolve()):
            raise ValueError(f'Path outside dataset: {r.path}')
        duration, fps = video_info(video)
        onset = float(r.accident_time)
        if not np.isfinite(onset) or not 0 <= onset < duration:
            raise ValueError(f'Invalid accident_time: {video}, {onset}, duration={duration}')
        finish = min(duration, onset + 1 / fps)
        split = 'test' if r.split_in_distribution == 'test' else mapping[r.source]
        rows.append(dict(clip_id='accident/' + video.stem, video_path=str(video),
                         source_id=r.source, split=split, label=1, start_sec=0., end_sec=duration,
                         event_start_sec=onset, event_end_sec=finish, vehicle_type='unknown',
                         dataset=DATASETS['accident'], annotation_kind='point_one_frame'))
        if split in {'calibration', 'test'}:
            events.append(dict(video_file=str(video), source_id=r.source,
                               split='val' if split == 'calibration' else 'test',
                               events=[dict(start_sec=onset, end_sec=finish, vehicle_types=[])],
                               annotation_kind='point_one_frame'))
    if normal_type == 'highway':
        # Locate all .avi and .mp4 videos inside normal_root
        video_files = sorted(list(normal_root.rglob('*.avi')) + list(normal_root.rglob('*.mp4')))
        video_files = [v for v in video_files if 'accident' not in str(v).lower()]
        if not video_files:
            raise ValueError(f'No normal video files (.avi/.mp4) found in normal dataset at {normal_root}')
        valid_normal = []
        for v in video_files:
            try:
                duration, fps = video_info(v)
                if duration >= 1.0 and fps > 0:
                    valid_normal.append((v, duration, fps))
            except Exception as e:
                print(f'Warning: Skipping unreadable normal video {v}: {e}')
        if not valid_normal:
            raise ValueError(f'Cannot decode any normal videos from {normal_root}')
        sources = ['highway/' + v.stem for v, _, _ in valid_normal]
        normal_map = partition_sources(sources, ['train', 'val', 'calibration', 'test'], [.6, .15, .1, .15], seed)
        for video, duration, _ in valid_normal:
            source = 'highway/' + video.stem
            split = normal_map[source]
            rows.append(dict(clip_id=source, video_path=str(video.resolve()), source_id=source,
                             split=split, label=0, start_sec=0., end_sec=duration,
                             event_start_sec=np.nan, event_end_sec=np.nan, vehicle_type='unknown',
                             dataset=DATASETS['normal'], annotation_kind='cctv_highway_normal'))
            if split in {'calibration', 'test'}:
                events.append(dict(video_file=str(video.resolve()), source_id=source,
                                   split='val' if split == 'calibration' else 'test', events=[]))
    else:
        normal = pd.read_csv(normal_root / 'train.csv')
        if not {'filename', 'case', 'duration'} <= set(normal) or not set(normal['case']) <= {'driving', 'accident'}:
            raise ValueError('Unexpected motorcycle CSV schema/classes')
        normal = normal[normal['case'] == 'driving'].copy()
        if normal.filename.duplicated().any():
            raise ValueError('Duplicate normal filenames')
        normal['source'] = 'driving/' + normal.filename.map(lambda p: Path(p).stem)
        normal_map = partition_sources(normal.source, ['train', 'val', 'calibration', 'test'], [.6, .15, .1, .15], seed)
        for r in normal.itertuples():
            # Verified Kaggle version has train/train/*.mp4; allow one nesting level to differ.
            video = unique_file(r.filename, normal_root).resolve()
            duration, _ = video_info(video)
            split = normal_map[r.source]
            rows.append(dict(clip_id=r.source, video_path=str(video), source_id=r.source,
                             split=split, label=0, start_sec=0., end_sec=duration,
                             event_start_sec=np.nan, event_end_sec=np.nan, vehicle_type='unknown',
                             dataset=DATASETS['normal'], annotation_kind='publisher_video_label'))
            if split in {'calibration', 'test'}:
                events.append(dict(video_file=str(video), source_id=r.source,
                                   split='val' if split == 'calibration' else 'test', events=[]))
    manifest = output / 'video_manifest.csv'
    pd.DataFrame(rows).to_csv(manifest, index=False)
    event_manifest = output / 'event_manifest.json'
    event_manifest.write_text(json.dumps(events, indent=2), encoding='utf-8')
    normal_warnings = [
        'Normal videos: Stationary CCTV traffic surveillance (in-domain negatives).'
    ] if normal_type == 'highway' else [
        'CCTV positives versus mostly dashcam negatives: domain shortcut risk.',
        'Normal clips are short; FAR/hour is exploratory, not deployment validation.'
    ]
    report = dict(datasets=DATASETS, seed=seed, excluded_cross_split_sources=excluded,
                  metadata_sha256=hashlib.sha256(meta.read_bytes()).hexdigest(),
                  normal_dataset_type=normal_type,
                  counts=pd.DataFrame(rows).groupby(['split', 'label']).size().to_string(),
                  warnings=normal_warnings + [
                      'Point timestamps are encoded as one frame, not incident duration.',
                      'Source groups inferred from filenames; reuploads require manual review.',
                      'Vehicle types are unknown; no motorcycle-specific recall claim.',
                  ])
    (output / 'dataset_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    from src.training.data import read_manifest
    read_manifest(manifest)
    print(report['counts'])
    for warning in report['warnings']:
        print('WARNING:', warning)
    return manifest, event_manifest


def prepare_vehicle_yolo(output, dataset_root=None, input_root='/kaggle/input'):
    """Keep supplied splits and IDs, excluding exact train duplicates from validation."""
    output = Path(output)
    if dataset_root is None:
        candidates = [p for p in Path(input_root).rglob('classes.txt')
                      if (p.parent / 'train/images').is_dir()]
        if len(candidates) != 1:
            raise ValueError(f'Add Input {DATASETS["vehicles"]}; or set dataset_root: {candidates}')
        dataset_root = candidates[0].parent
    root = Path(dataset_root)
    names = [s.strip().lower() for s in (root / 'classes.txt').read_text().splitlines() if s.strip()]
    if names != ['car', 'threewheel', 'bus', 'truck', 'motorbike', 'van']:
        raise ValueError(f'Unexpected class order: {names}; do not guess/remap IDs')
    valid = [root / s for s in ('valid', 'val') if (root / s / 'images').is_dir()]
    if len(valid) != 1:
        raise ValueError('Expected exactly one supplied valid/val images directory')
    groups, train_hashes, excluded = [], set(), []
    for split, folder in [('train', root / 'train'), ('val', valid[0])]:
        for image in sorted((folder / 'images').iterdir()):
            if image.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}:
                continue
            label = folder / 'labels' / (image.stem + '.txt')
            if not label.is_file():
                raise FileNotFoundError(label)
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if split == 'val' and digest in train_hashes:
                # Re-running the adapter must also remove links made by an older run.
                for source, kind in [(image, 'images'), (label, 'labels')]:
                    target = output / kind / split / source.name
                    if target.is_symlink():
                        if target.resolve() != source.resolve():
                            raise ValueError(f'Stale dataset link: {target}')
                        target.unlink()
                    elif target.exists():
                        if not target.is_file() or target.read_bytes() != source.read_bytes():
                            raise ValueError(f'Unexpected prepared file: {target}')
                        target.unlink()
                excluded.append(image.relative_to(root).as_posix())
                continue
            if split == 'train':
                train_hashes.add(digest)
            for source, kind in [(image, 'images'), (label, 'labels')]:
                target = output / kind / split / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.is_symlink():
                    if target.resolve() != source.resolve():
                        raise ValueError(f'Stale dataset link: {target}')
                elif not target.exists():
                    try:
                        target.symlink_to(source.resolve())
                    except OSError:
                        shutil.copy2(source, target)
                elif not target.is_file() or target.read_bytes() != source.read_bytes():
                    raise ValueError(f'Unexpected prepared file: {target}')
            groups.append(dict(image_path=f'images/{split}/{image.name}',
                               source_id='image-sha256/' + digest,
                               split=split))
    if not groups:
        raise ValueError('No vehicle images')
    pd.DataFrame(groups).to_csv(output / 'groups.csv', index=False)
    data = output / 'data.yaml'
    data.write_text(yaml.safe_dump(dict(train='images/train', val='images/val', names=names)), encoding='utf-8')
    report = dict(dataset=DATASETS['vehicles'], grouping='exact-image-hash-only',
                  warning='Publisher supplies no recording IDs. Exact duplicates are audited; source independence is unverified.',
                  excluded_validation_duplicates=excluded,
                  excluded_validation_duplicate_count=len(excluded),
                  test_split=False)
    (output / 'dataset_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('WARNING:', report['warning'])
    if excluded:
        print(f'Excluded {len(excluded)} validation images identical to training images; see dataset_report.json')
    return data


def _read_incident_frame(video, accident_time):
    """Read the annotated frame; only an exact EOF timestamp maps to the last frame."""
    timestamp = float(accident_time)
    if not np.isfinite(timestamp) or timestamp < 0:
        raise ValueError(f'Invalid accident_time: {video}, {timestamp}')
    if not video.is_file():
        raise FileNotFoundError(video)
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not np.isfinite([fps, count]).all() or fps <= 0 or count < 1:
            raise ValueError(f'Cannot decode incident frame: {video}; invalid decoder metadata')
        count = int(count)
        duration = count / fps
        if timestamp > duration + 1e-6:
            raise ValueError(f'Invalid accident_time: {video}, {timestamp}, duration={duration}')
        at_end = abs(timestamp - duration) <= 1e-6
        target = min(int(np.floor(timestamp * fps + 1e-6)), count - 1)
        method = 'frame_seek' if at_end else 'timestamp_seek'
        positioned = cap.set(cv2.CAP_PROP_POS_FRAMES if at_end else cv2.CAP_PROP_POS_MSEC,
                             target if at_end else timestamp * 1000)
        if positioned:
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                return frame, dict(method=method, end_timestamp_adjusted=at_end,
                                   frame_index=target, fps=fps)
    finally:
        cap.release()
    # Reopen instead of seeking to zero: a broken seek index must not affect fallback.
    cap = cv2.VideoCapture(str(video))
    try:
        for index in range(target + 1):
            ok, frame = cap.read()
            if not ok or frame is None or not frame.size:
                raise ValueError(f'Cannot decode incident frame: {video}; '
                                 f'accident_time={timestamp}, target_frame={target}, '
                                 f'sequential decode stopped at frame {index}')
        return frame, dict(method='sequential', end_timestamp_adjusted=at_end,
                           frame_index=target, fps=fps)
    finally:
        cap.release()


def prepare_incident_yolo(output, accident_root=None, input_root='/kaggle/input',
                          skip_unreadable=False):
    """One annotated collision frame per ACCIDENT clip; no frame propagation."""
    output = Path(output)
    meta = Path(accident_root) / 'metadata-real.csv' if accident_root else unique_file('metadata-real.csv', input_root)
    table = pd.read_csv(meta)
    table['source'] = table.path.map(lambda p: 'accident/' + re.sub(r'_\d+$', '', Path(p).stem))
    conflicts = table.groupby('source').split_in_distribution.nunique()
    table = table[~table.source.isin(conflicts[conflicts > 1].index)]
    mapping = partition_sources(table.loc[table.split_in_distribution == 'train', 'source'],
                                ['train', 'val', 'calibration'], [.7, .15, .15])
    groups, skipped, recovered = [], [], []
    for r in table.itertuples():
        split = 'test' if r.split_in_distribution == 'test' else mapping[r.source]
        if split == 'calibration':
            continue  # Keep these sources unseen by all trained branches.
        x1, y1, x2, y2 = map(float, (r.x1, r.y1, r.x2, r.y2))
        if not np.isfinite([x1, y1, x2, y2]).all() or not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError(f'Invalid normalized incident bbox: {r.path}')
        video = meta.parent / r.path
        image = output / 'images' / split / (video.stem + '.jpg')
        label = output / 'labels' / split / (video.stem + '.txt')
        try:
            frame, decode = _read_incident_frame(video, r.accident_time)
        except ValueError as exc:
            if not skip_unreadable or not str(exc).startswith('Cannot decode incident frame:'):
                raise
            # Remove this sample from a previous preparation, too.
            image.unlink(missing_ok=True)
            label.unlink(missing_ok=True)
            skipped.append(dict(path=r.path, split=split, reason=str(exc)))
            print(f'WARNING: {exc}; skipped')
            continue
        if decode['end_timestamp_adjusted'] or decode['method'] == 'sequential':
            recovered.append(dict(path=r.path, split=split, accident_time=float(r.accident_time), **decode))
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(image), frame):
            raise OSError(f'Could not write {image}')
        label.write_text(f'0 {(x1+x2)/2} {(y1+y2)/2} {x2-x1} {y2-y1}\n')
        groups.append(dict(image_path=image.relative_to(output).as_posix(), source_id=r.source, split=split))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(groups, columns=['image_path', 'source_id', 'split']).to_csv(output / 'groups.csv', index=False)
    counts = {split: sum(g['split'] == split for g in groups) for split in ('train', 'val', 'test')}
    (output / 'dataset_report.json').write_text(json.dumps(dict(
        dataset=DATASETS['accident'], annotation='collision bbox at accident_time only',
        counts=counts, recovered_frames=recovered, skipped_unreadable=skipped,
        warning='No fallen_bike or normal background labels. Add hard negatives before deployment.'), indent=2))
    if any(n == 0 for n in counts.values()):
        raise ValueError(f'Empty incident split after preparation: {counts}; see {output / "dataset_report.json"}')
    data = output / 'data.yaml'
    data.write_text(yaml.safe_dump(dict(train='images/train', val='images/val', test='images/test', names=['collision'])))
    print(f'Incident frames: {counts}; recovered={len(recovered)}, skipped={len(skipped)}; '
          f'see {output / "dataset_report.json"}')
    return data


def restore_config(source, output, work_dir, input_root='/kaggle/input'):
    """Relocate enabled weights by run-directory suffix; choose the first sorted match."""
    cfg = yaml.safe_load(Path(source).read_text())
    branches = [cfg['detector']]
    branches += [b for b in cfg.get('classifiers', {}).values() if b.get('enabled') and b.get('weights')]
    branches += [cfg[k] for k in ('incident_detector', 'fusion') if cfg.get(k, {}).get('enabled') and cfg[k].get('weights')]
    for branch in branches:
        old = Path(branch['weights'])
        if old.is_file() or (len(old.parts) == 1 and old.name.startswith('yolo')):
            continue
        suffix = '/'.join(old.parts[-3:] if old.parent.name == 'weights' else old.parts[-2:])
        matches = [p for p in Path(input_root).rglob(old.name) if p.as_posix().endswith('/' + suffix)]
        if not matches:
            raise ValueError(f'Add correct checkpoint output or edit YAML: {old}; candidates={matches}')
        branch['weights'] = str(sorted(matches)[0])
    cfg['tracker']['config_path'] = str(Path(work_dir) / 'configs/bytetrack_custom.yaml')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    return output
