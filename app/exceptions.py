"""Custom domain exceptions for clear error handling and HTTP status mapping."""


class TutorError(Exception):
    """Base exception for AI Tutor errors."""


class InvalidFileError(TutorError):
    """Raised when an uploaded file fails extension, signature, or size checks."""


class FileTooLargeError(TutorError):
    """Raised when an uploaded file exceeds MAX_UPLOAD_MB."""


class ExtractionError(TutorError):
    """Raised when PDF text extraction fails or the PDF is scanned/empty."""


class TopicNotFoundError(TutorError):
    """Raised when a requested topicId does not exist or is invalid."""


class StoreCorruptionError(TutorError):
    """Raised when persisted topic files are missing or corrupted."""


class ModelUnavailableError(TutorError):
    """Raised when Ollama or a required model is unreachable or errors out."""
