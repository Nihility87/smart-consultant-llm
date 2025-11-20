import json
from dataclasses import dataclass


@dataclass
class FileMetadata:
    """Metadata class for file information stored as JSON."""
    FileDisplayName: str
    DownloadLink: str
    Workspace: str
    MinioId: str | None = None

    def to_json(self) -> str:
        """Convert the metadata to JSON string, excluding MinioId if None."""
        data = {
            "FileDisplayName": self.FileDisplayName,
            "DownloadLink": self.DownloadLink,
            "Workspace": self.Workspace,
        }
        # Only include MinioId if it's not None
        if self.MinioId is not None:
            data["MinioId"] = self.MinioId
        return json.dumps(data, ensure_ascii=False)

    @classmethod
    def from_json(cls, json_str: str) -> "FileMetadata":
        """Create FileMetadata instance from JSON string."""
        data = json.loads(json_str)
        return cls(
            FileDisplayName=data.get("FileDisplayName", ""),
            DownloadLink=data.get("DownloadLink", ""),
            Workspace=data.get("Workspace", ""),
            MinioId=data.get("MinioId"),
        )

