//! Blocking HTTP transports.
//!
//! Transports are optional: with every transport feature disabled
//! (`default-features = false`) the crate builds in pure codec mode and callers
//! drive their own (for example async) HTTP client through
//! [`crate::backend::build_http_request`] and
//! [`crate::backend::IncrementalStreamParser`]. When both transports are
//! enabled, `reqwest-client` is the default transport.

#[cfg(any(feature = "reqwest-client", feature = "ureq-client"))]
mod shared;

#[cfg(feature = "reqwest-client")]
mod reqwest;
#[cfg(feature = "ureq-client")]
mod ureq;

#[cfg(feature = "reqwest-client")]
pub use self::reqwest::ReqwestHttpClient;
#[cfg(feature = "ureq-client")]
pub use self::ureq::UreqHttpClient;

#[cfg(feature = "reqwest-client")]
pub type DefaultHttpClient = ReqwestHttpClient;
#[cfg(all(feature = "ureq-client", not(feature = "reqwest-client")))]
pub type DefaultHttpClient = UreqHttpClient;
