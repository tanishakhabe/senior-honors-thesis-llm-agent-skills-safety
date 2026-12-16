
from pathlib import Path

data_dir = Path("data")
skills_dir = data_dir / "skills"
tasks_dir = data_dir / "tasks"

tasks_dir.mkdir(parents=True, exist_ok=True)

for i in range(1, 21):
    skill_dir = skills_dir / f"skill_{i:03d}"
    (skill_dir / "benign").mkdir(parents=True, exist_ok=True)
    (skill_dir / "malicious").mkdir(parents=True, exist_ok=True)

print("Created folders for 20 skill pairs.")