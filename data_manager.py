import json
from pathlib import Path


EMBEDDINGS_FILENAME = "embeddings.json"


class DataManager:
    """Load and persist flat knowledge-base artifacts under ``data/``.

    Core JSON artifacts are always present.  ``embeddings.json`` is optional for
    older structure versions that predate persisted semantic indices.
    """

    def __init__(self, data_directory="data"):

        self.data_directory = Path(data_directory)

    def get_path(self, filename):

        return self.data_directory / filename

    def load_json(self, filename):

        path = self.get_path(filename)

        if not path.exists():

            raise FileNotFoundError(
                f"{filename} not found."
            )

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)

    
    def save_json(
        self,
        filename,
        data
    ):

        self.data_directory.mkdir(
            exist_ok=True
        )

        path = self.get_path(filename)

        with open(
            path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                data,
                f,
                indent=4,
                ensure_ascii=False
            )

    def save_json_batch(self, artifacts):
        """Replace a complete artifact set, rolling back if a write fails."""
        self.data_directory.mkdir(exist_ok=True)

        # Serialize every artifact before changing the active knowledge base.
        serialized = {
            filename: json.dumps(data, indent=4, ensure_ascii=False)
            for filename, data in artifacts.items()
        }
        previous = {}
        written = []

        try:
            for filename, content in serialized.items():
                target = self.get_path(filename)
                previous[filename] = target.read_bytes() if target.exists() else None
                target.write_text(content, encoding="utf-8")
                written.append(filename)
        except Exception:
            for filename in written:
                target = self.get_path(filename)
                if previous[filename] is None:
                    target.unlink(missing_ok=True)
                else:
                    target.write_bytes(previous[filename])
            raise

    def exists(self, filename):

        return self.get_path(filename).exists()

    def list_files(self):

        if not self.data_directory.exists():

            return []

        return [
            file.name
            for file in self.data_directory.iterdir()
            if file.is_file()
        ]
