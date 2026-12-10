"""Error types. Every message is fixed text: check ids and counts of failed checks only,
never participant values, keys, labels or local paths."""
import metadata_inventory as _mi
import semantic_transforms as _st
from preflight import IntegrityError


class P2Error(RuntimeError):
    """Base class; message is safe to print."""


class ReaderError(P2Error):
    pass


class CohortError(P2Error):
    pass


class QCStop(P2Error):
    """An ERROR-severity quality check failed; the run stops and its outputs are invalid."""


class SplitError(P2Error):
    pass


class IsolationError(P2Error):
    pass


class AllowlistError(P2Error):
    pass


class DisabledStageError(P2Error):
    """Stage that the base command line does not run."""


class OutputExistsError(P2Error):
    pass


SAFE_MESSAGE_TYPES = (P2Error, IntegrityError, _st.QualityControlError, _st.SpecError, _mi.InventoryError)
