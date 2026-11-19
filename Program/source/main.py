"""Desktop entry point for the visual retrieval application."""

from ui import RetrievalUI
from ui_adapter import RetrievalSession


def main() -> None:
    app = RetrievalUI(session=RetrievalSession())
    app.mainloop()


if __name__ == "__main__":
    main()
