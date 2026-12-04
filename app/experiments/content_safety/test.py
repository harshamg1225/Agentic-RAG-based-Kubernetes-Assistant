from pathlib import Path
import yaml

folder = Path("app/experiments/content_safety")

for filename in ["config.yml", "prompts.yml"]:
    path = folder / filename

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    print(f"\n{filename}")
    print(data)
    print("Type:", type(data))
