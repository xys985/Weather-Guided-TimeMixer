import sys
from pathlib import Path
import torch

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))

names = [
    'TimeMixerPlus_48_168_quantile_s2020',
    'TimeMixerPlus_base48_clean_48_168_quantile_s2020',
]

for name in names:
    path = PROJECT / 'output' / name / 'model' / 'model_lnn.pt'
    print(f'=== {name} ===')
    if not path.exists():
        print('checkpoint missing')
        continue
    model = torch.load(path, map_location='cpu')
    print('use_weather_calib =', getattr(model, 'use_weather_calib', None))
    print('wrc_level =', getattr(model, 'wrc_level', None))
    print('wrc_shape =', getattr(model, 'wrc_shape', None))
    wrc = getattr(model, 'wrc', None)
    if wrc is None:
        print('wrc = None')
    else:
        for key, value in wrc.named_parameters():
            print(f'wrc.{key} =', value.detach().cpu().numpy())
