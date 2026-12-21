from pathlib import Path
for p in (Path('/content'), Path('/content/kain_training'), Path('/content/kain_training/checkpoints'), Path('/content/kain_training/colab_output.zip')):
    print(p, 'exists=', p.exists(), 'dir=', p.is_dir(), 'size=', p.stat().st_size if p.is_file() else '')
    if p.is_dir(): print('  ', [(x.name, x.stat().st_size if x.is_file() else 'dir') for x in p.iterdir()][:20])
