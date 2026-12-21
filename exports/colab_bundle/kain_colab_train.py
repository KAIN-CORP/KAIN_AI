"""Run this script on Google Colab (GPU) with your exported curated_dataset.jsonl."""
import json
from pathlib import Path
from core import AutonomousBrain

brain = AutonomousBrain.from_checkpoint('kain_checkpoint.pt')
for line in Path('curated_dataset.jsonl').read_text(encoding='utf-8').splitlines():
    if line.strip():
        row = json.loads(line)
        brain.feed_text(row['text'], epochs=2, domain=row.get('topic', 'colab'))
brain.save_checkpoint('kain_checkpoint_colab.pt')
print('Colab GPU training complete!')
