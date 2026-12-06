//! A command's exit status: the constructors of `std::process::ExitCode`
//! with the value readable, since the dispatcher (gufo-cli) hands statuses
//! back as integers.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExitCode(u8);

impl ExitCode {
    pub const SUCCESS: Self = Self(0);
    pub const FAILURE: Self = Self(1);

    /// The status the dispatcher returns.
    pub fn code(self) -> i32 {
        i32::from(self.0)
    }
}

impl From<u8> for ExitCode {
    fn from(code: u8) -> Self {
        Self(code)
    }
}
