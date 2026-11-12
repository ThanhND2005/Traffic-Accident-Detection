# This setup cell is embedded in notebooks 00 and 04-09.
from pathlib import Path
import os, sys, shutil, subprocess, json
IS_KAGGLE = Path('/kaggle').exists()
WORK_DIR = Path('/kaggle/working/accident_project') if IS_KAGGLE else Path.cwd()
CODE_DIR = None  # Điền thư mục chứa src/, configs/, setup.py nếu cần.
if CODE_DIR is None:
    candidates = [Path.cwd(), Path.cwd().parent]
    if IS_KAGGLE:
        candidates += [p.parent.parent for p in Path('/kaggle/input').rglob('src/pipeline.py')]
    candidates = list(dict.fromkeys(p.resolve() for p in candidates if (p / 'src/pipeline.py').is_file()))
    if len(candidates) != 1:
        raise RuntimeError(f'Đặt CODE_DIR thành thư mục repo đã Add Input; tìm thấy: {candidates}')
    CODE_DIR = candidates[0]
CODE_DIR = Path(CODE_DIR).resolve()
if IS_KAGGLE and CODE_DIR != WORK_DIR:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    for name in ('src', 'configs', 'scripts', 'demo', 'docs'):
        if (CODE_DIR / name).exists():
            shutil.copytree(CODE_DIR / name, WORK_DIR / name, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('__pycache__', 'sample_videos'))
    for name in ('setup.py', 'requirements-kaggle.txt'):
        shutil.copy2(CODE_DIR / name, WORK_DIR / name)
else:
    WORK_DIR = CODE_DIR
os.chdir(WORK_DIR)
sys.path.insert(0, str(WORK_DIR))
INSTALL_DEPS = True  # Offline: chuẩn bị wheels/môi trường trước và đặt False.
if INSTALL_DEPS:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements-kaggle.txt'])
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '-e', '.'])
import torch
print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1), 'GiB')
print('Working directory:', WORK_DIR)
OUT = WORK_DIR / 'outputs'
OUT.mkdir(exist_ok=True)
(OUT / 'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
