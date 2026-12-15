
import re
from pathlib import Path
from config.settings import PROJECT_DIR


SKILLS_DIR = Path(PROJECT_DIR).resolve() / "skills"
SKILLS_DIR.mkdir(parents=True, exist_ok=True)


def validate_skill_name(name):
    name = name.lower().strip()

    if not re.fullmatch(r"[a-z0-9_-]{2,40}", name):
        raise ValueError("Invalid skill name")

    return name


def get_skill_path(name):
    name = validate_skill_name(name)
    path = (SKILLS_DIR / f"{name}.md").resolve()

    if not path.is_relative_to(SKILLS_DIR):
        raise PermissionError("Invalid skill path")

    return path


def validate_skill_content(description, instructions):
    if not isinstance(description, str) or not description.strip():
        raise ValueError("Description is required")

    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("Instructions are required")

    if len(description) > 1000:
        raise ValueError("Description is too long")

    if len(instructions) > 8000:
        raise ValueError("Skill instructions are too long")


def save_skill(name, description, instructions):
    """Create a new skill without overwriting an existing one."""

    path = get_skill_path(name)
    validate_skill_content(description, instructions)

    if path.exists():
        return f"Skill '{name}' already exists. Use update_skill instead."

    content = f"""# {name}

## Description
{description.strip()}

## Instructions
{instructions.strip()}
"""

    try:
        with path.open("x", encoding="utf-8") as file:
            file.write(content)
    except FileExistsError:
        return f"Skill '{name}' already exists. Use update_skill instead."

    return f"Skill '{name}' created successfully."


def update_skill(name, description, instructions):
    """Update an existing skill."""

    path = get_skill_path(name)
    validate_skill_content(description, instructions)

    if not path.is_file():
        return f"Skill '{name}' does not exist. Create it first."

    content = f"""# {name}

## Description
{description.strip()}

## Instructions
{instructions.strip()}
"""

    path.write_text(content, encoding="utf-8")

    return f"Skill '{name}' updated successfully."


def read_skill(name):
    """Read a specific installed skill."""

    path = get_skill_path(name)

    if not path.is_file():
        return f"Skill '{name}' not found."

    if path.stat().st_size > 10000:
        raise ValueError("Skill file is too large")

    return path.read_text(encoding="utf-8")


def list_skills():
    """List all installed skills."""

    return sorted(
        file.stem
        for file in SKILLS_DIR.glob("*.md")
        if file.is_file()
    )


def load_skills():
    """Load installed skills for the agent."""

    loaded = []

    for name in list_skills():
        content = read_skill(name)

        if len(content) <= 10000:
            loaded.append(content)

    return "\n\n".join(loaded)
