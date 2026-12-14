"""Tables and API shapes. Importing this package registers every table."""

from datetime import datetime, timezone


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


from models.chunk import Chunk  # noqa: E402,F401
from models.entry import Entry  # noqa: E402,F401
from models.feedback import Feedback  # noqa: E402,F401
