class LLMError(Exception):
    """Base for every failure when calling a model."""

    retryable = False


class LLMTimeoutError(LLMError):
    """The provider took too long to answer."""

    retryable = True


class LLMRateLimitedError(LLMError):
    """We sent too many requests; the provider asks us to slow down."""

    retryable = True


class LLMUnavailableError(LLMError):
    """The provider is down or can't be reached."""

    retryable = True


class LLMBadContentError(LLMError):
    """The provider refused the content of the request."""

    retryable = False


class LLMInvalidResponseError(LLMError):
    """The provider answered, but not in the format we expect."""

    retryable = False


class LLMAuthError(LLMError):
    """Our API key is missing, wrong or not allowed to use the model."""

    retryable = False


class LLMOutOfCreditError(LLMError):
    """Our account has no credit left; waiting won't help."""

    retryable = False
