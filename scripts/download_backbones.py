"""Download the ImageNet-pretrained backbones considered for the quality-first rebuild
into the Hugging Face cache (%USERPROFILE%\\.cache\\huggingface), and print their size.

  convnext_tiny.fb_in22k_ft_in1k_384    28 M params, trained at 384 px (ImageNet-22k)
  convnext_small.fb_in22k_ft_in1k_384   50 M params, trained at 384 px
  tf_efficientnetv2_s.in21k_ft_in1k     21 M params, trained at 300/384 px
  tf_efficientnetv2_m.in21k_ft_in1k     54 M params, trained at 384/480 px

Usage (from the project folder):
  .venv\\Scripts\\python.exe -I scripts\\download_backbones.py
"""

import timm

NAMES = ["convnext_tiny.fb_in22k_ft_in1k_384", "convnext_small.fb_in22k_ft_in1k_384",
         "tf_efficientnetv2_s.in21k_ft_in1k", "tf_efficientnetv2_m.in21k_ft_in1k"]

for name in NAMES:
    m = timm.create_model(name, pretrained=True)
    cfg = m.pretrained_cfg
    n = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"{name:40s} {n:6.1f} M params  input {cfg['input_size']}  "
          f"test {cfg.get('test_input_size')}  FP32 file ~{n * 4:.0f} MB", flush=True)
