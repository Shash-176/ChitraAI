"""Entry point. Production: ``gunicorn app:app``. Local: ``python app.py``."""

import logging
import os

from dotenv import load_dotenv

load_dotenv()  # reads .env when present; real environment variables win

from chitra import create_app  # noqa: E402

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG") == "1")
