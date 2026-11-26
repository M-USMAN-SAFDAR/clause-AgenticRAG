from pathlib import Path


PROMPTS_DIR = Path(__file__).parent

def get_prompt(name: str, version: str = "v1") -> str:
    path = PROMPTS_DIR / name / f"{version}.md"
    prompt = path.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"Prompt {name}/{version} is empty")
    return prompt
