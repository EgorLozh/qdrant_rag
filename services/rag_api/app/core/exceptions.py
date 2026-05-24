class DomainError(Exception):
    """Base domain error."""


class CollectionNotFoundError(DomainError):
    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"Collection '{name}' not found")


class CollectionAlreadyExistsError(DomainError):
    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"Collection '{name}' already exists")


class InvalidCollectionNameError(DomainError):
    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"Invalid collection name: '{name}'")


class JobNotFoundError(DomainError):
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        super().__init__(f"Job '{job_id}' not found")


class UnsupportedFileTypeError(DomainError):
    def __init__(self, filename: str) -> None:
        self.filename = filename
        super().__init__(f"Unsupported file type: '{filename}'")
