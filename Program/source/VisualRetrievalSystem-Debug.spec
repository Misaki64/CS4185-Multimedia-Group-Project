# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import copy_metadata

datas = [('features_CV.py', '.'), ('features_CNN.py', '.'), ('Demo/image.orig', 'Demo/image.orig'), ('Demo/image.query', 'Demo/image.query'), ('assets/models/resnet18-f37072fd.pth', 'assets/models'), ('assets/cache/cache_cnn.npy', 'assets/cache')]
datas += copy_metadata('opencv-python')
datas += copy_metadata('numpy')
datas += copy_metadata('Pillow')
datas += copy_metadata('torch')
datas += copy_metadata('torchvision')


a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=['PIL._tkinter_finder', 'features_CV', 'features_CNN'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='VisualRetrievalSystem-Debug',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='VisualRetrievalSystem-Debug',
)
