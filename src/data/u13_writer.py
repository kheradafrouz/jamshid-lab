"""Write token streams using Jamshid's U13 bit-packed format.

Format
------
- Format ID: jamshid-u13-bitpacked-v1
- Token width: 13 bits
- Byte order: little-endian
- Bit order: least-significant-bit first (LSB-first)
- Vocabulary size: 8192

Each token ID is stored as an unsigned 13-bit integer.

The writer is streaming: it does not keep the complete token
sequence in memory.

Example
-------
    from pathlib import Path

    from src.data.u13_writer import U13Writer

    output = Path("train.u13")

    with U13Writer(output, vocab_size=8192) as writer:
        writer.write_tokens([12, 45, 100, 2048])
        writer.write_document([17, 29, 300], eos_id=8191)

    print(writer.token_count)
    print(writer.sha256)
"""

from __future__ import annotations

import hashlib
import os

from pathlib import Path
from typing import Iterable, Optional, Union


# ---------------------------------------------------------------------
# Format constants
# ---------------------------------------------------------------------

FORMAT_ID = "jamshid-u13-bitpacked-v1"

BIT_WIDTH = 13
BYTE_WIDTH = 8

MAX_TOKEN_ID = (1 << BIT_WIDTH) - 1
BIT_MASK = MAX_TOKEN_ID

DEFAULT_VOCAB_SIZE = 8192

# Buffer size used for writing encoded bytes.
DEFAULT_BUFFER_SIZE = 1024 * 1024


# ---------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------

class U13WriterError(Exception):
    """Base exception for U13 writer errors."""


class U13TokenError(U13WriterError):
    """Raised when an invalid token ID is provided."""


class U13WriterClosedError(U13WriterError):
    """Raised when attempting to write to a closed writer."""


class U13Writer:
    """Streaming writer for Jamshid U13 bit-packed token files.

    Parameters
    ----------
    path:
        Destination file path.

    vocab_size:
        Tokenizer vocabulary size. Must not exceed 8192.

    buffer_size:
        Internal byte buffer size.

    overwrite:
        Whether an existing destination file may be replaced.

    atomic:
        If True, write to a temporary file and atomically replace
        the destination after successful finalization.

    Notes
    -----
    The writer stores tokens continuously. Document boundaries are
    represented by EOS tokens, which should be appended by calling
    write_document().
    """

    def __init__(
        self,
        path: Union[str, Path],
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        buffer_size: int = DEFAULT_BUFFER_SIZE,
        overwrite: bool = True,
        atomic: bool = True,
    ) -> None:

        self.path = Path(path)

        if not isinstance(vocab_size, int):
            raise TypeError("vocab_size must be an integer.")

        if not 1 <= vocab_size <= (1 << BIT_WIDTH):
            raise ValueError(
                f"vocab_size must be between 1 and "
                f"{1 << BIT_WIDTH}."
            )

        if not isinstance(buffer_size, int) or buffer_size <= 0:
            raise ValueError("buffer_size must be a positive integer.")

        self.vocab_size = vocab_size
        self.buffer_size = buffer_size
        self.overwrite = overwrite
        self.atomic = atomic

        self.path.parent.mkdir(parents=True, exist_ok=True)

        if self.path.exists() and not overwrite:
            raise FileExistsError(
                f"Destination already exists: {self.path}"
            )

        # Atomic writes use a temporary file in the same directory.
        self._temporary_path = (
            self.path.with_name(self.path.name + ".tmp")
            if atomic
            else self.path
        )

        if self._temporary_path.exists():
            if not overwrite:
                raise FileExistsError(
                    f"Temporary destination already exists: "
                    f"{self._temporary_path}"
                )

            self._temporary_path.unlink()

        self._file = None

        self._closed = False
        self._finalized = False
        self._failed = False

        # Bit-packing state.
        self._bit_buffer = 0
        self._bit_count = 0

        # Buffered output.
        self._output_buffer = bytearray()

        # Statistics.
        self.token_count = 0
        self.document_count = 0
        self.byte_count = 0

        # Incremental SHA-256.
        self._hasher = hashlib.sha256()

        self._open()

    # -----------------------------------------------------------------
    # Properties
    # -----------------------------------------------------------------

    @property
    def sha256(self) -> str:
        """Return the SHA-256 digest after finalization."""

        if not self._finalized:
            raise U13WriterError(
                "SHA-256 is available only after finalize()."
            )

        return self._hasher.hexdigest()

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_finalized(self) -> bool:
        return self._finalized

    @property
    def pending_bits(self) -> int:
        """Number of unflushed bits currently held in memory."""

        return self._bit_count

    @property
    def expected_byte_count(self) -> int:
        """Expected file size for the current number of tokens."""

        return (self.token_count * BIT_WIDTH + 7) // 8

    # -----------------------------------------------------------------
    # File handling
    # -----------------------------------------------------------------

    def _open(self) -> None:

        try:
            self._file = open(self._temporary_path, "wb")

        except OSError as exc:
            raise U13WriterError(
                f"Could not open output file: {self._temporary_path}"
            ) from exc

    def _ensure_writable(self) -> None:

        if self._closed or self._finalized:
            raise U13WriterClosedError(
                "Cannot write to a finalized or closed U13 writer."
            )

        if self._failed:
            raise U13WriterError(
                "Writer is in a failed state."
            )

    # -----------------------------------------------------------------
    # Output buffering
    # -----------------------------------------------------------------

    def _emit_byte(self, value: int) -> None:

        self._output_buffer.append(value & 0xFF)

        if len(self._output_buffer) >= self.buffer_size:
            self._flush_output_buffer()

    def _flush_output_buffer(self) -> None:

        if not self._output_buffer:
            return

        data = self._output_buffer

        try:
            self._file.write(data)

        except OSError as exc:
            self._failed = True

            raise U13WriterError(
                "Failed while writing U13 output."
            ) from exc

        self._hasher.update(data)

        self.byte_count += len(data)

        self._output_buffer = bytearray()

    # -----------------------------------------------------------------
    # Token validation
    # -----------------------------------------------------------------

    def _validate_token(self, token_id: int) -> int:

        if not isinstance(token_id, int):
            raise U13TokenError(
                f"Token ID must be an integer, got "
                f"{type(token_id).__name__}."
            )

        if not 0 <= token_id < self.vocab_size:
            raise U13TokenError(
                f"Invalid token ID: {token_id}. "
                f"Expected 0 <= token_id < {self.vocab_size}."
            )

        if token_id > BIT_MASK:
            raise U13TokenError(
                f"Token ID exceeds the {BIT_WIDTH}-bit limit."
            )

        return token_id

    # -----------------------------------------------------------------
    # Core bit-packing
    # -----------------------------------------------------------------

    def write_token(self, token_id: int) -> None:
        """Write one token ID."""

        self._ensure_writable()

        token_id = self._validate_token(token_id)

        # Append token bits to the current bit buffer.
        #
        # The first token occupies the least-significant bits.
        self._bit_buffer |= token_id << self._bit_count

        self._bit_count += BIT_WIDTH

        # Emit complete bytes.
        while self._bit_count >= BYTE_WIDTH:

            byte_value = self._bit_buffer & 0xFF

            self._emit_byte(byte_value)

            self._bit_buffer >>= BYTE_WIDTH
            self._bit_count -= BYTE_WIDTH

        self.token_count += 1

    def write_tokens(self, token_ids: Iterable[int]) -> int:
        """Write an iterable of token IDs.

        Returns
        -------
        int
            Number of successfully written tokens.
        """

        self._ensure_writable()

        written = 0

        for token_id in token_ids:

            self.write_token(token_id)

            written += 1

        return written

    # -----------------------------------------------------------------
    # Document handling
    # -----------------------------------------------------------------

    def write_document(
        self,
        token_ids: Iterable[int],
        eos_id: Optional[int] = None,
    ) -> int:
        """Write one document and optionally append EOS.

        Parameters
        ----------
        token_ids:
            Tokens belonging to the document.

        eos_id:
            EOS token ID. If provided, exactly one EOS token is
            appended after the document.

        Returns
        -------
        int
            Number of tokens written, including EOS if appended.

        Notes
        -----
        This method does not inspect whether the document already
        contains EOS. The caller must provide document content
        without a trailing EOS when eos_id is specified.
        """

        self._ensure_writable()

        written = self.write_tokens(token_ids)

        if eos_id is not None:

            self.write_token(eos_id)

            written += 1

        self.document_count += 1

        return written

    # -----------------------------------------------------------------
    # Finalization
    # -----------------------------------------------------------------

    def finalize(self) -> dict:
        """Finalize the stream and commit the output file.

        The remaining bits are written into the final byte.
        Unused high bits are zero-padded.

        Returns
        -------
        dict
            Metadata about the generated file.
        """

        if self._finalized:
            return self.metadata()

        self._ensure_writable()

        try:

            # Flush remaining bits into one final byte.
            if self._bit_count > 0:

                self._emit_byte(self._bit_buffer & 0xFF)

                self._bit_buffer = 0
                self._bit_count = 0

            self._flush_output_buffer()

            self._file.flush()
            os.fsync(self._file.fileno())

            self._file.close()

            self._closed = True

            # Commit temporary file atomically.
            if self.atomic:

                if not self.overwrite and self.path.exists():
                    raise FileExistsError(
                        f"Destination already exists: {self.path}"
                    )

                os.replace(
                    self._temporary_path,
                    self.path,
                )

            self._finalized = True

            if self.byte_count != self.expected_byte_count:
                raise U13WriterError(
                    "Output size verification failed: "
                    f"expected {self.expected_byte_count} bytes, "
                    f"got {self.byte_count} bytes."
                )

            return self.metadata()

        except Exception:

            self._failed = True

            self._cleanup()

            raise

    def metadata(self) -> dict:
        """Return writer metadata."""

        if not self._finalized:
            raise U13WriterError(
                "Metadata is available only after finalize()."
            )

        return {
            "format": FORMAT_ID,
            "bit_width": BIT_WIDTH,
            "byte_order": "little",
            "bit_order": "lsb_first",
            "vocab_size": self.vocab_size,
            "token_count": self.token_count,
            "document_count": self.document_count,
            "byte_count": self.byte_count,
            "sha256": self.sha256,
            "file": str(self.path),
        }

    # -----------------------------------------------------------------
    # Cleanup
    # -----------------------------------------------------------------

    def _cleanup(self) -> None:

        if self._file is not None and not self._file.closed:

            try:
                self._file.close()

            except OSError:
                pass

        if self.atomic and self._temporary_path.exists():

            try:
                self._temporary_path.unlink()

            except OSError:
                pass

        self._closed = True

    def abort(self) -> None:
        """Abort writing and remove the temporary output."""

        if self._finalized:
            raise U13WriterError(
                "Cannot abort a finalized writer."
            )

        self._cleanup()

    # -----------------------------------------------------------------
    # Context manager
    # -----------------------------------------------------------------

    def __enter__(self) -> "U13Writer":
        self._ensure_writable()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:

        if exc_type is None:

            self.finalize()

        else:

            self.abort()

        return False

    # -----------------------------------------------------------------
    # Representation
    # -----------------------------------------------------------------

    def __repr__(self) -> str:

        return (
            f"U13Writer("
            f"path={str(self.path)!r}, "
            f"vocab_size={self.vocab_size}, "
            f"token_count={self.token_count}, "
            f"closed={self._closed})"
        )
