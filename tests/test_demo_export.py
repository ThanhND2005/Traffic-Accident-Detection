"""Exercise the actual MP4 writer, H.264 encoder and notebook display path."""
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from demo.app import convert_to_browser_h264
from src.pipeline import AccidentDetectionPipeline


def make_video(path, frames=12):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (96, 64))
    assert writer.isOpened()
    try:
        for i in range(frames):
            frame = np.full((64, 96, 3), i * 10, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def decoded_frames(path):
    cap = cv2.VideoCapture(str(path))
    count = 0
    try:
        while True:
            ok, _ = cap.read()
            if not ok:
                return count
            count += 1
    finally:
        cap.release()


def test_process_export_and_notebook_display(tmp_path, monkeypatch):
    source = make_video(tmp_path / 'source.mp4')
    # Real pipeline video I/O; substitute inference so this test needs no GPU/weights.
    pipeline = AccidentDetectionPipeline.__new__(AccidentDetectionPipeline)
    pipeline.reset = lambda fps: setattr(pipeline, 'fps', fps)
    pipeline.process_frame = lambda frame, index: (frame, None)
    pipeline.post_processor = SimpleNamespace(get_summary=lambda: [])
    progress = []
    events = pipeline.process_video(source, tmp_path / 'annotated.mp4',
                                    callback=lambda i, total, alert: progress.append(i))
    assert events == []
    assert len(progress) == 12
    (tmp_path / 'events.json').write_text(json.dumps(events))

    import IPython.display
    displayed = []
    monkeypatch.setattr(IPython.display, 'display', displayed.append)
    monkeypatch.chdir(tmp_path)
    notebook = json.loads((Path(__file__).resolve().parents[1] / 'notebooks/08_demo.ipynb').read_text(encoding='utf-8'))
    export = next(''.join(c['source']) for c in notebook['cells'] if 'ENCODE_TIMEOUT' in ''.join(c['source']))
    exec(compile(export, '08_demo_export', 'exec'), {'OUT': tmp_path})
    target = tmp_path / 'annotated_h264.mp4'
    assert decoded_frames(target) == 12
    assert decoded_frames(tmp_path / 'annotated.mp4') == 12
    video = next(item for item in displayed if isinstance(item, IPython.display.Video))
    assert 'data:video/mp4;base64,' in video._repr_html_()
    assert len([item for item in displayed if isinstance(item, IPython.display.FileLink)]) == 2
    assert not list(tmp_path.glob('*.tmp.mp4'))


def test_export_missing_or_empty_video(tmp_path):
    source = tmp_path / 'missing.mp4'
    with pytest.raises(FileNotFoundError):
        convert_to_browser_h264(source)
    source.touch()
    with pytest.raises(FileNotFoundError):
        convert_to_browser_h264(source)


def test_failed_encoding_preserves_source_and_previous_export(tmp_path):
    source = tmp_path / 'broken.mp4'
    source.write_bytes(b'not a video')
    target = tmp_path / 'broken_h264.mp4'
    target.write_bytes(b'previous export')
    with pytest.raises(RuntimeError, match='H.264 conversion failed'):
        convert_to_browser_h264(source)
    assert source.read_bytes() == b'not a video'
    assert target.read_bytes() == b'previous export'
    assert not list(tmp_path.glob('*.tmp.mp4'))


def test_timeout_can_retry_without_inference(tmp_path, monkeypatch):
    source = make_video(tmp_path / 'annotated.mp4')

    def timeout(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b'partial output')
        raise subprocess.TimeoutExpired(cmd, kwargs['timeout'])

    monkeypatch.setattr('demo.app.subprocess.run', timeout)
    with pytest.raises(RuntimeError, match='timeout=None'):
        convert_to_browser_h264(source, timeout=1)
    assert decoded_frames(source) == 12
    assert not list(tmp_path.glob('*.tmp.mp4'))


def test_gradio_notebook_allows_results_outside_working_directory(tmp_path, monkeypatch):
    import demo.app as demo
    from gradio import processing_utils
    from gradio.context import LocalContext
    from gradio.exceptions import InvalidPathError

    project = tmp_path / 'accident_project'
    results = tmp_path / 'accident_demo'
    system_temp = tmp_path / 'system_temp'
    for directory in (project, results, system_temp):
        directory.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(demo, 'WORK_ROOT', results)
    monkeypatch.setattr(processing_utils.tempfile, 'gettempdir', lambda: str(system_temp))
    launches = []
    closed = []

    class App:
        def queue(self, **kwargs):
            return self

        def launch(self, **kwargs):
            launches.append(kwargs)

        def close(self):
            closed.append(True)

    monkeypatch.setattr(demo, 'build_app', lambda config: App())
    notebook = json.loads((Path(__file__).resolve().parents[1] / 'notebooks/08_demo.ipynb').read_text(encoding='utf-8'))
    cell = next(''.join(c['source']) for c in notebook['cells'] if 'RUN_APP =' in ''.join(c['source']))
    cell = cell.replace('RUN_APP = False', 'RUN_APP = True')
    exec(compile(cell, '08_demo_gradio', 'exec'), {'RUNTIME_CONFIG': 'fixture.yaml', 'app': App()})
    assert closed == [True]
    assert launches[0]['allowed_paths'] == [str(results.resolve())]

    blocks = SimpleNamespace(has_launched=True, allowed_paths=[], blocked_paths=[])
    token = LocalContext.blocks.set(blocks)
    try:
        run = results / 'run-123'
        run.mkdir()
        video = run / 'annotated_h264.mp4'
        video.touch()
        # Reproduce the reported error before applying launch's allowlist.
        with pytest.raises(InvalidPathError):
            processing_utils._check_allowed(video, check_in_upload_folder=False)
        blocks.allowed_paths = launches[0]['allowed_paths']
        for name in ('annotated_h264.mp4', 'events.json', 'events.csv', 'alert.wav'):
            output = run / name
            output.touch()
            processing_utils._check_allowed(output, check_in_upload_folder=False)
        unrelated = tmp_path / 'unrelated.txt'
        unrelated.touch()
        with pytest.raises(InvalidPathError):
            processing_utils._check_allowed(unrelated, check_in_upload_folder=False)
    finally:
        LocalContext.blocks.reset(token)
