//! Library error types and cooperative cancellation helpers.

use thiserror::Error;

use crate::models::ExtractionResult;

/// Errors returned by the PDF-to-CSV extraction library and runtime helpers.
#[derive(Debug, Error)]
pub enum PdfToCsvError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("offline mode blocked network access: {0}")]
    OfflineBlocked(String),

    #[error("download failed: {0}")]
    Download(String),

    #[error("checksum mismatch: {0}")]
    ChecksumMismatch(String),

    #[error("security check failed: {0}")]
    Security(String),

    #[error("PDF error: {0}")]
    Pdf(String),

    #[error("image error: {0}")]
    Image(String),

    #[error("runtime error: {0}")]
    Runtime(String),

    #[error("OCR error: {0}")]
    Ocr(String),

    #[error("extraction cancelled: {0}")]
    Cancelled(String),

    #[error("{message}")]
    Verification {
        message: String,
        result: Box<ExtractionResult>,
        warnings: Vec<String>,
    },
}

impl PdfToCsvError {
    /// Construct a cooperative cancellation error with an optional human-readable reason.
    pub fn cancelled(message: impl Into<String>) -> Self {
        Self::Cancelled(message.into())
    }

    /// Construct a verification failure carrying the partial extraction result and warnings.
    pub fn verification(
        message: impl Into<String>,
        result: ExtractionResult,
        warnings: Vec<String>,
    ) -> Self {
        Self::Verification {
            message: message.into(),
            result: Box::new(result),
            warnings,
        }
    }
}

/// Crate-wide result alias using [`PdfToCsvError`].
pub type Result<T> = std::result::Result<T, PdfToCsvError>;

/// Optional cooperative cancellation hook checked across pages, layout, ROIs, probes, and OCR batches.
///
/// Returning `Err(PdfToCsvError::Cancelled(_))` (or any error) aborts extraction cleanly mid-page.
pub type CancelCheck<'a> = &'a (dyn Fn() -> Result<()> + Send + Sync);

#[inline]
pub(crate) fn check_cancelled(cancel_check: Option<CancelCheck<'_>>) -> Result<()> {
    if let Some(cb) = cancel_check {
        cb()?;
    }
    Ok(())
}
