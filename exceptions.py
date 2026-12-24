"""Custom domain exceptions for clean error reporting in UI and tests."""


class ComplianceSystemError(Exception):
    """Base exception for all application errors."""


class InvalidPDFError(ComplianceSystemError):
    """Raised when an uploaded PDF is corrupted, encrypted, empty, or unsupported."""


class EmptyDocumentError(InvalidPDFError):
    """Raised when a PDF parses successfully but yields no extractable text."""


class MissingDocumentsError(ComplianceSystemError):
    """Raised when an assessment or search is attempted without indexed policies."""


class APIKeyError(ComplianceSystemError):
    """Raised when the Gemini API key is missing or rejected."""


class GeminiAPIError(ComplianceSystemError):
    """Raised when a Gemini API call fails (quota, network, model error, etc.)."""
