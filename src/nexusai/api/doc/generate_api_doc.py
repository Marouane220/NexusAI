import json
from pathlib import Path

from pydantic import SecretStr

from nexusai.config import Settings
from nexusai.main import create_app

OUTPUT = Path(__file__).parent / "openapi.json"


def main() -> None:
    app = create_app(
        Settings(
            _env_file=None, environment="test", openai_api_key=SecretStr("not-used")
        )
    )
    OUTPUT.write_text(json.dumps(app.openapi(), indent=2) + "\n")
    print("Done ✅")


if __name__ == "__main__":
    main()
